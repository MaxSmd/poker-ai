//! Leaf values: the rest of the hand behind each depth-limit leaf, walked
//! range against range under the continuation strategies.

use std::sync::atomic::Ordering::Relaxed;

use rayon::prelude::*;

use poker_core::action::Action;
use poker_core::state::{GameState, NO_CARD};

use super::continuation::{bias, ContinuationPolicy, CONTINUATIONS};
use super::tree::Kind;
use super::{cards, Search, Vector};
use crate::abstraction::features::PreparedShowdown;
use crate::resolving::belief_state::NUM_COMBOS;
use crate::util::rng::xorshift_next_unit;

/// Board completions an all-in leaf averages per iteration: a rotating
/// window over all of them (1176 on the flop, 48 on the turn).  32 cut the
/// runout's noise ~6× against the iteration's single runout; more cost more
/// than the rest of a turn iteration (~0.5 ms per leaf at 128, ~80 all-in
/// leaves per flop traversal).
const ALLIN_COMPLETIONS: usize = 32;

/// Levels at the top of each leaf's walk that branch in parallel.
const PAR_LEVELS: u8 = 2;

/// One iteration's sampled runout and everything derived from it.
pub(super) struct Chance {
    /// The complete board.
    board: [u8; 5],
    /// Cards dealt by this runout (beyond the root board).
    dealt: u64,
    showdown: PreparedShowdown,
    /// The combos grouped by card bucket for 4 and 5 visible cards (`None`
    /// when the root street already shows them).
    classes: [Option<Classes>; 2],
    /// `1 / P(runout avoids four given cards)`.
    scale: f64,
    /// The iteration, which advances the all-in leaves' completion window.
    round: u64,
}

/// The combos of one board prefix grouped by card bucket.  Hands in a
/// bucket share every blueprint row, so a walk node looks each bucket up
/// once; grouping once per runout replaced a hash map per walk node that
/// cost a tenth of a flop iteration.
struct Classes {
    /// Class of every combo.
    of: Vec<u16>,
    /// Bucket of every class, ascending: a node looks its rows up in class
    /// order, which walks the blueprint's block for the node forwards
    /// instead of jumping around it in hand order.
    bucket: Vec<u64>,
}

impl Classes {
    fn new(buckets: &[u64]) -> Self {
        let mut bucket = buckets.to_vec();
        bucket.sort_unstable();
        bucket.dedup();
        let of = buckets
            .iter()
            .map(|b| bucket.binary_search(b).unwrap() as u16)
            .collect();
        Self { of, bucket }
    }
}

/// A value or reach per continuation strategy (the first `k` lanes used).
type Lane = [f64; CONTINUATIONS];

/// The opponent's reach in a rest-of-hand walk, over the hands that can
/// still be there (compact: the 1326-wide vectors this replaced spent a
/// quarter of a flop iteration allocating and zeroing).
struct OppReach {
    hands: Vec<u16>,
    /// Reach on each of the opponent's continuations, parallel to `hands`.
    reach: Vec<Lane>,
    /// Their sum.
    total: Vec<f64>,
    /// The sum at the leaf (the pruning threshold's scale).
    entry: Vec<f64>,
}

impl OppReach {
    fn with_capacity(n: usize) -> Self {
        Self {
            hands: Vec::with_capacity(n),
            reach: Vec::with_capacity(n),
            total: Vec::with_capacity(n),
            entry: Vec::with_capacity(n),
        }
    }

    fn push(&mut self, h: u16, lane: Lane, total: f64, entry: f64) {
        self.hands.push(h);
        self.reach.push(lane);
        self.total.push(total);
        self.entry.push(entry);
    }
}

impl<P: ContinuationPolicy> Search<'_, P> {
    /// Deal this iteration's runout.
    pub(super) fn deal(&mut self) -> Chance {
        self.round += 1;
        let mut used = 0u64;
        for &c in self.board5.iter().filter(|&&c| c != NO_CARD) {
            used |= 1 << c;
        }
        let n_off = 52 - used.count_ones() as u64;
        let mut board = self.board5;
        let mut dealt = 0u64;
        for slot in board.iter_mut().filter(|c| **c == NO_CARD) {
            loop {
                let c = (xorshift_next_unit(&mut self.rng) * 52.0) as u8;
                if c < 52 && (used | dealt) & (1 << c) == 0 {
                    dealt |= 1 << c;
                    *slot = c;
                    break;
                }
            }
        }
        let k = dealt.count_ones() as u64;
        let scale = choose(n_off, k) / choose(n_off - 4, k);
        let visible_now = self.board5.iter().filter(|&&c| c != NO_CARD).count();
        let classes = [
            (visible_now < 4).then(|| Classes::new(&self.game.bucket_vector(&board[..4]))),
            Some(Classes::new(&self.game.bucket_vector(&board[..5]))),
        ];
        Chance {
            board,
            dealt,
            showdown: PreparedShowdown::new(board),
            classes,
            scale,
            round: self.round,
        }
    }

    /// Seat `p`'s per-hand values at leaf `id`, one vector per continuation
    /// it could choose ([`walk_k`](Search::walk_k) of them), against the
    /// opponent's reach split by the opponent's current continuation choice —
    /// on this iteration's runout.
    pub(super) fn leaf_values(&self, id: usize, p: usize, reach: &[Vector; 2], chance: &Chance) -> Vec<Vector> {
        let Kind::Leaf { gs, history, sr, choice } = &self.nodes[id].kind else {
            unreachable!()
        };
        let o = 1 - p;
        // Rows of `sigma` are `stride` wide however many lanes are walked.
        let (k, stride) = (self.walk_k, self.k());
        if gs.is_terminal() && gs.folded == 0 {
            // All-in called: the showdown over many completions, not the
            // iteration's one (already normalized per hand pair).
            let half_pot = gs.pot as f64 / 2.0 / self.big_blind;
            let opp: &[f64; NUM_COMBOS] = reach[o].as_slice().try_into().unwrap();
            let mut v = [0.0; NUM_COMBOS];
            self.runout.evaluate_sampled(opp, half_pot, &mut v, chance.round, ALLIN_COMPLETIONS);
            for (h, x) in v.iter_mut().enumerate() {
                if self.ranges[p][h] <= 0.0 {
                    *x = 0.0;
                }
            }
            return vec![v.to_vec(); k];
        }
        // The runout kills hands that hold one of its cards.
        let alive = |h: usize| {
            let [a, b] = cards(h);
            chance.dealt & ((1 << a) | (1 << b)) == 0
        };
        let mut opp = OppReach::with_capacity(NUM_COMBOS);
        for (h, &r) in reach[o].iter().enumerate() {
            if r <= 0.0 || !alive(h) {
                continue;
            }
            let sigma = self.current(choice[o] + h * stride, stride);
            let mut lane = [0.0; CONTINUATIONS];
            for c in 0..k {
                lane[c] = r * sigma[c];
            }
            opp.push(h as u16, lane, r, r);
        }
        let mine: Vec<u16> = (0..NUM_COMBOS)
            .filter(|&h| self.ranges[p][h] > 0.0 && alive(h))
            .map(|h| h as u16)
            .collect();
        let mut out = vec![vec![0.0; NUM_COMBOS]; k];
        if !opp.hands.is_empty() {
            let mut gs = gs.clone();
            gs.board = chance.board;
            let mut hist = history.clone();
            let own = vec![1.0; mine.len()];
            let vals = self.walk(&mut gs, &mut hist, *sr, p, &opp, &mine, &own, chance, PAR_LEVELS);
            for (&h, lane) in mine.iter().zip(&vals) {
                for c in 0..k {
                    out[c][h as usize] = lane[c] * chance.scale;
                }
            }
        }
        out
    }

    /// The exact rest of the hand from `gs` with both seats on their
    /// continuation strategies: seat `p`'s value for each of `mine` on each
    /// of its continuations, against the opponent reach `opp` split by the
    /// opponent's continuations.  Linear in the opponent reach, so the
    /// opponent's continuations ride down together and only add up at the
    /// terminals.
    ///
    /// `own[i]` bounds `mine[i]`'s probability of having played to here since
    /// the leaf (its likeliest continuation's).  Below our own action only
    /// the hands that still get there with probability above
    /// [`VectorSearchConfig::prune`] go on, and below the opponent's only
    /// those keeping more than that share of their leaf reach; at `prune` 0
    /// that drops only hands weighted by zero, which is exact.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        gs: &mut GameState,
        history: &mut Vec<u8>,
        sr: u8,
        p: usize,
        opp: &OppReach,
        mine: &[u16],
        own: &[f64],
        chance: &Chance,
        par: u8,
    ) -> Vec<Lane> {
        if gs.is_terminal() {
            self.walked[1].fetch_add(1, Relaxed);
            return self.terminal(gs, p, opp, mine, chance);
        }
        self.walked[0].fetch_add(1, Relaxed);
        let k = self.walk_k;
        let pl = gs.current_player();
        let acts = self.game.capped_actions(gs, sr);
        let width = acts.len();
        let hands: &[u16] = if pl == p { mine } else { &opp.hands };
        let (rows, probs) = self.continuation_rows(pl, gs.board_cards_count(), history, &acts, hands, chance);
        // Continuation c's probability of action a for the i-th hand.
        let prob = |c: usize, i: usize, a: usize| probs[(rows[i] as usize * k + c) * width + a];

        // One action's subtree: below our own action, the hands that play it
        // and their positions in `mine`; below the opponent's, its reach
        // narrowed to the action.  `None`: nobody gets there.
        let branch = |a: usize, gs: &mut GameState, history: &mut Vec<u8>| -> Option<(Vec<u32>, Vec<Lane>)> {
            let (os, ob) = (gs.street, gs.current_bet);
            let mut descend = |opp: &OppReach, mine: &[u16], own: &[f64]| {
                gs.apply_action(acts[a]);
                let csr = self.game.raises_after(sr, os, ob, gs);
                history.push(a as u8);
                let kid = self.walk(gs, history, csr, p, opp, mine, own, chance, par.saturating_sub(1));
                history.pop();
                gs.undo_action();
                kid
            };
            if pl == p {
                let (mut pos, mut sub, mut sub_own) = (Vec::new(), Vec::new(), Vec::new());
                for (i, &h) in mine.iter().enumerate() {
                    let m = own[i] * (0..k).map(|c| prob(c, i, a)).fold(0.0, f64::max);
                    if m > self.cfg.prune {
                        pos.push(i as u32);
                        sub.push(h);
                        sub_own.push(m);
                    }
                }
                if sub.is_empty() {
                    return None;
                }
                Some((pos, descend(opp, &sub, &sub_own)))
            } else {
                let mut next = OppReach::with_capacity(opp.hands.len());
                for (i, (&h, lane)) in opp.hands.iter().zip(&opp.reach).enumerate() {
                    let mut l = [0.0; CONTINUATIONS];
                    let mut t = 0.0;
                    for c in 0..k {
                        l[c] = lane[c] * prob(c, i, a);
                        t += l[c];
                    }
                    if t > self.cfg.prune * opp.entry[i] {
                        next.push(h, l, t, opp.entry[i]);
                    }
                }
                if next.hands.is_empty() {
                    return None;
                }
                Some((Vec::new(), descend(&next, mine, own)))
            }
        };
        // The top levels of a leaf's walk fan out in parallel: one deep leaf
        // (check-check into a full-stack turn) holds a large share of all
        // nodes and would otherwise bound the search's wall time.
        let kids: Vec<Option<(Vec<u32>, Vec<Lane>)>> = if par > 0 {
            (0..width)
                .into_par_iter()
                .map(|a| branch(a, &mut gs.clone(), &mut history.clone()))
                .collect()
        } else {
            (0..width).map(|a| branch(a, gs, history)).collect()
        };
        let mut out = vec![[0.0; CONTINUATIONS]; mine.len()];
        for (a, kid) in kids.into_iter().enumerate() {
            let Some((pos, vals)) = kid else { continue };
            if pl == p {
                for (&i, v) in pos.iter().zip(&vals) {
                    let i = i as usize;
                    for c in 0..k {
                        out[i][c] += prob(c, i, a) * v[c];
                    }
                }
            } else {
                for (o, v) in out.iter_mut().zip(&vals) {
                    for c in 0..k {
                        o[c] += v[c];
                    }
                }
            }
        }
        out
    }

    /// A walk's terminal: the fold payoff or the showdown on the runout,
    /// against the opponent's total reach (blockers removed), the same on
    /// every continuation.
    fn terminal(&self, gs: &GameState, p: usize, opp: &OppReach, mine: &[u16], chance: &Chance) -> Vec<Lane> {
        let mut dense = [0.0; NUM_COMBOS];
        for (&h, &t) in opp.hands.iter().zip(&opp.total) {
            dense[h as usize] = t;
        }
        let mut v = [0.0; NUM_COMBOS];
        if gs.folded != 0 {
            let payoff = gs.terminal_payoffs()[p] as f64 / self.big_blind;
            let mut card = [0.0; 52];
            let mut total = 0.0;
            for (&o, &r) in opp.hands.iter().zip(&opp.total) {
                let [a, b] = cards(o as usize);
                card[a as usize] += r;
                card[b as usize] += r;
                total += r;
            }
            for &h in mine {
                let h = h as usize;
                let [a, b] = cards(h);
                v[h] = payoff * (total - card[a as usize] - card[b as usize] + dense[h]);
            }
        } else {
            let half_pot = gs.pot as f64 / 2.0 / self.big_blind;
            chance.showdown.accumulate(&dense, half_pot, &mut v);
        }
        mine.iter().map(|&h| [v[h as usize]; CONTINUATIONS]).collect()
    }

    /// Every continuation's distribution at `history` for `hands` of
    /// `player`: per hand its row index, and the rows, laid out
    /// `(row·k + c)·width + action`.  Continuation `c` is the blueprint with
    /// the actions it favours scaled by `bias` and renormalized (as
    /// [`bias`]); hands in one card bucket share a row.
    fn continuation_rows(
        &self,
        player: usize,
        visible: usize,
        history: &[u8],
        acts: &[Action],
        hands: &[u16],
        chance: &Chance,
    ) -> (Vec<u16>, Vec<f64>) {
        let width = acts.len();
        let k = self.walk_k;
        let mut factor = vec![1.0; k * width];
        for c in 1..k {
            let f = &mut factor[c * width..(c + 1) * width];
            bias(f, acts, c as u8, self.cfg.bias);
            // `bias` normalizes; undo that to get the raw factors.
            let min = f.iter().cloned().fold(f64::INFINITY, f64::min);
            for x in f.iter_mut() {
                *x /= min;
            }
        }
        let mut probs: Vec<f64> = Vec::new();
        let mut row = vec![0.0; width];
        let mut push = |key: u64| {
            self.policy.probs_into(key, acts, &mut row);
            for c in 0..k {
                let f = &factor[c * width..(c + 1) * width];
                let norm: f64 = row.iter().zip(f).map(|(p, f)| p * f).sum();
                let inv = if c > 0 && norm > 0.0 { 1.0 / norm } else { 1.0 };
                probs.extend(row.iter().zip(f).map(|(p, f)| p * f * inv));
            }
        };
        let mut rows = Vec::with_capacity(hands.len());
        let classes = match visible {
            4 => chance.classes[0].as_ref(),
            5 => chance.classes[1].as_ref(),
            _ => None,
        };
        match classes {
            Some(cl) => {
                // A dense key is the node's block start plus the bucket.
                let dense_base = self
                    .game
                    .uses_dense_keys()
                    .then(|| self.game.key_from_bucket(player, visible, 0, history))
                    .filter(|&b| b != crate::games::blueprint::NO_INFO_SET);
                // Mark the classes present, then look them up in bucket order.
                const ABSENT: u16 = u16::MAX;
                let mut slot = vec![ABSENT; cl.bucket.len()];
                for &h in hands {
                    slot[cl.of[h as usize] as usize] = 0;
                }
                let mut n = 0u16;
                for (s, &b) in slot.iter_mut().zip(&cl.bucket) {
                    if *s == ABSENT {
                        continue;
                    }
                    *s = n;
                    n += 1;
                    push(match dense_base {
                        Some(base) => base + b,
                        None => self.game.key_from_bucket(player, visible, b, history),
                    });
                }
                rows.extend(hands.iter().map(|&h| slot[cl.of[h as usize] as usize]));
            }
            None => {
                for (i, &h) in hands.iter().enumerate() {
                    push(self.game.key_for(player, cards(h as usize), &chance.board[..visible], history));
                    rows.push(i as u16);
                }
            }
        }
        self.walked[2].fetch_add((probs.len() / (k * width)) as u64, Relaxed);
        (rows, probs)
    }
}

/// Fold terminal: `payoff` (bb, for the seat being valued) times the
/// opponent reach compatible with each hand (blockers removed).
pub(super) fn fold_values(payoff: f64, opp: &[f64]) -> Vector {
    let mut card = [0.0; 52];
    let mut total = 0.0;
    for (o, &r) in opp.iter().enumerate() {
        if r > 0.0 {
            let [a, b] = cards(o);
            card[a as usize] += r;
            card[b as usize] += r;
            total += r;
        }
    }
    (0..NUM_COMBOS)
        .map(|h| {
            let [a, b] = cards(h);
            payoff * (total - card[a as usize] - card[b as usize] + opp[h])
        })
        .collect()
}

/// `C(n, k)` for the small `k` of a runout.
pub(super) fn choose(n: u64, k: u64) -> f64 {
    (0..k).map(|i| (n - i) as f64 / (i + 1) as f64).product()
}
