//! Pluribus-style depth-limited search, **vectorized over both ranges**.
//!
//! The sampled search in [`depth_limited`](super::depth_limited) deals one
//! hand pair per iteration and keeps a strategy per hand, so with a few
//! thousand iterations each of the ~1000 hands in a range is trained on one or
//! two noisy rollouts.  Its range-wide strategies came out near-random (both
//! players shoving 5–10% on every flop where the blueprint never does) and our
//! actual hand optimized against that noise: the big blind led the flop 52%
//! against Slumbot's 15% and the search lost −52 ± 31 bb/100.
//!
//! This is the form Pluribus uses for subgames it can afford to traverse
//! (Brown & Sandholm, *Science* 2019: "an optimized vector-based form of
//! Linear CFR that samples only chance events"):
//!
//! * the public tree of the **current betting round** is walked once per
//!   iteration with a length-1326 vector per node, so **every hand of both
//!   ranges is updated every iteration**;
//! * the only sampling is the **board runout**: each iteration deals one
//!   turn/river completion, shared by every leaf;
//! * at each depth-limit leaf **both players choose among K continuation
//!   strategies** for the rest of the hand — the blueprint and the blueprint
//!   biased toward folding, calling and raising — and the value of each
//!   choice is the exact expectation of both following the blueprint on the
//!   sampled runout, computed range-against-range (a vectorized walk of the
//!   blueprint's remaining tree, not a single rollout).
//!
//! The solver is Linear CFR (Pluribus's choice; any [`Discount`] can be
//! set) with alternating updates.  Not CFR⁺: its regret floor is fragile
//! under sampled chance, and in the oracle test it converged far slower.
//!
//! **Card removal and the sampled runout.**  A runout that uses one of a
//! pair's four hole cards cannot happen with that pair, so each iteration's
//! leaf values only count pairs that avoid it.  The chance that a uniform
//! runout of `k` cards avoids four given cards is the same for every pair,
//! `C(N−4, k) / C(N, k)` with `N` the cards off the board, so dividing the
//! leaf values by it makes every iteration an unbiased estimate of the exact
//! runout average — the same per-pair convention as `board_runout_cfvs`.
//!
//! Correctness is gated like the sampled search: with one check-down
//! continuation the leaves are worth exactly the explicit oracle's check-down
//! leaf, so the strategy must be near-unexploitable in that oracle.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use poker_core::action::Action;
use poker_core::state::{GameState, NO_CARD};

use crate::abstraction::features::PreparedShowdown;
use crate::games::blueprint::BlueprintHoldem;
use crate::resolving::belief_state::{combo_cards, combo_index, NUM_COMBOS};
use crate::resolving::depth_limited::{
    bias, ContinuationPolicy, SearchResult, SearchRoot, CONTINUATIONS,
};
use crate::resolving::vector_cfr::subgame_info_key;
use crate::solver::dcfr::Discount;
use crate::util::rng::xorshift_next_unit;

type Vector = Vec<f64>;

/// Search tunables.
#[derive(Clone, Debug)]
pub struct VectorSearchConfig {
    /// Iterations to run, at most.
    pub iterations: u64,
    /// Stop once this much time has passed (and `min_iterations` ran).
    pub time_limit: Option<Duration>,
    pub min_iterations: u64,
    /// Continuation strategies per player at a leaf: [`CONTINUATIONS`] (the
    /// blueprint, fold-, call- and raise-biased), or `1` for the blueprint
    /// alone.
    pub continuations: usize,
    /// Factor applied to the favoured actions of a biased continuation
    /// (Pluribus: 5).
    pub bias: f64,
    /// Regret and averaging discounts.  [`Discount::LINEAR`] is Pluribus's
    /// Linear CFR.  CFR⁺'s regret floor is not used: it is fragile under
    /// the sampled runouts (in the oracle test it converged several times
    /// slower).
    pub discount: Discount,
    /// Rollouts per leaf per iteration; `0` walks the rest of the hand
    /// exactly (affordable below a turn root, not a deep flop).
    pub rollouts: usize,
    pub seed: u64,
    /// Fill [`SearchResult::report`].
    pub debug: bool,
}

impl Default for VectorSearchConfig {
    fn default() -> Self {
        Self {
            iterations: u64::MAX,
            time_limit: Some(Duration::from_secs(3)),
            min_iterations: 50,
            continuations: CONTINUATIONS,
            bias: 5.0,
            discount: Discount::LINEAR,
            rollouts: 8,
            seed: 1,
            debug: false,
        }
    }
}

enum Kind {
    /// `at` locates this node's per-hand regrets/strategy sums
    /// (`at + hand·width + action`); `path` is the action indices from the root.
    Decision {
        player: usize,
        width: usize,
        children: Vec<usize>,
        actions: Vec<Action>,
        history: Vec<u8>,
        at: usize,
    },
    /// Whole-hand net payoff per seat, in big blinds.
    Fold { payoff: [f64; 2] },
    /// The round closed (or an all-in was called): the rest of the hand is
    /// the continuation game.  `choice[p]` locates seat `p`'s per-hand
    /// continuation regrets (`choice[p] + hand·K + c`).
    Leaf {
        gs: GameState,
        history: Vec<u8>,
        sr: u8,
        choice: [usize; 2],
    },
}

struct Node {
    kind: Kind,
    path: Vec<u8>,
}

/// One iteration's sampled runout and everything derived from it.
struct Chance {
    /// The complete board.
    board: [u8; 5],
    /// Cards dealt by this runout (beyond the root board).
    dealt: u64,
    showdown: PreparedShowdown,
    /// Card buckets of every combo for 4 and 5 visible cards (`None` when
    /// the root street already shows them).
    buckets: [Option<Vec<u64>>; 2],
    /// `1 / P(runout avoids four given cards)`.
    scale: f64,
    /// Seeds this iteration's rollouts.
    seed: u64,
}

/// The vectorized search over one root.
struct Search<'a, P: ContinuationPolicy> {
    game: &'a BlueprintHoldem,
    policy: &'a P,
    cfg: VectorSearchConfig,
    nodes: Vec<Node>,
    regrets: Vec<f64>,
    /// The current strategy (regret matching), refreshed at the start of
    /// each traversal; same layout as `regrets`.
    sigma: Vec<f64>,
    /// Every regret-matching row: `(start, width)`.
    rows: Vec<(usize, usize)>,
    strat: Vec<f64>,
    ranges: [Vector; 2],
    board5: [u8; 5],
    big_blind: f64,
    rng: u64,
    hero: usize,
    /// Rollouts per leaf (`0`: exact walks).
    rollouts: usize,
}

/// Run the search and return the searcher's root strategy.
pub fn vector_search<P: ContinuationPolicy>(
    root: &SearchRoot<'_>,
    policy: &P,
    cfg: &VectorSearchConfig,
) -> SearchResult {
    assert!(
        root.root.board.contains(&NO_CARD),
        "vector_search is for flop and turn roots; the river has the exact resolver"
    );
    let mut s = Search::new(root, policy, cfg);
    let start = Instant::now();
    let mut t = 0u64;
    while t < s.cfg.iterations {
        if t >= s.cfg.min_iterations && s.cfg.time_limit.is_some_and(|lim| start.elapsed() >= lim) {
            break;
        }
        t += 1;
        let chance = s.deal();
        let d = &s.cfg.discount;
        let w = Weights {
            positive: d.positive_factor(t - 1),
            negative: d.negative_factor(t - 1),
            strategy: d.strategy_weight(t),
        };
        for p in 0..2 {
            s.iterate(p, &w, &chance);
        }
    }
    s.result(root.hero_hole, t, start.elapsed())
}

impl<'a, P: ContinuationPolicy> Search<'a, P> {
    fn new(root: &SearchRoot<'a>, policy: &'a P, cfg: &VectorSearchConfig) -> Self {
        let mut s = Search {
            game: root.game,
            policy,
            cfg: cfg.clone(),
            nodes: Vec::new(),
            regrets: Vec::new(),
            sigma: Vec::new(),
            rows: Vec::new(),
            strat: Vec::new(),
            ranges: [root.ranges[0].probs.clone(), root.ranges[1].probs.clone()],
            board5: root.root.board,
            big_blind: root.game.big_blind_chips() as f64,
            rng: cfg.seed | 1,
            hero: root.root.current_player(),
            // Below a turn leaf only the river is left: walking it exactly costs
            // less than a handful of rollouts.
            rollouts: if root.root.street <= 1 {
                cfg.rollouts
            } else {
                0
            },
        };
        let mut size = 0;
        s.build(
            root.root.clone(),
            root.street_raises,
            root.history.clone(),
            Vec::new(),
            root.root.street,
            &mut size,
        );
        s.regrets = vec![0.0; size];
        s.sigma = vec![0.0; size];
        s.strat = vec![0.0; size];
        for node in &s.nodes {
            let (starts, width) = match &node.kind {
                Kind::Decision { at, width, .. } => (vec![*at], *width),
                Kind::Leaf { choice, .. } => (choice.to_vec(), s.k()),
                Kind::Fold { .. } => continue,
            };
            for at in starts {
                s.rows
                    .extend((0..NUM_COMBOS).map(|h| (at + h * width, width)));
            }
        }
        s
    }

    fn k(&self) -> usize {
        self.cfg.continuations.clamp(1, CONTINUATIONS)
    }

    /// Build the rest of the root round.  `size` is the regret-table length
    /// so far.
    fn build(
        &mut self,
        gs: GameState,
        sr: u8,
        history: Vec<u8>,
        path: Vec<u8>,
        street: u8,
        size: &mut usize,
    ) -> usize {
        let id = self.nodes.len();
        if gs.is_terminal() && gs.folded != 0 {
            let p = gs.terminal_payoffs();
            let payoff = [p[0] as f64 / self.big_blind, p[1] as f64 / self.big_blind];
            self.nodes.push(Node {
                kind: Kind::Fold { payoff },
                path,
            });
            return id;
        }
        if gs.is_terminal() || gs.street != street {
            let k = self.k();
            let choice = [*size, *size + NUM_COMBOS * k];
            *size += 2 * NUM_COMBOS * k;
            self.nodes.push(Node {
                kind: Kind::Leaf {
                    gs,
                    history,
                    sr,
                    choice,
                },
                path,
            });
            return id;
        }
        let acts = self.game.capped_actions(&gs, sr);
        let width = acts.len();
        let at = *size;
        *size += NUM_COMBOS * width;
        self.nodes.push(Node {
            kind: Kind::Decision {
                player: gs.current_player(),
                width,
                children: Vec::new(),
                actions: acts.to_vec(),
                history: history.clone(),
                at,
            },
            path: path.clone(),
        });
        let mut children = Vec::with_capacity(width);
        for (i, &a) in acts.iter().enumerate() {
            let mut child = gs.clone();
            let (os, ob) = (child.street, child.current_bet);
            child.apply_action(a);
            let csr = self.game.raises_after(sr, os, ob, &child);
            let mut h = history.clone();
            h.push(i as u8);
            let mut pa = path.clone();
            pa.push(i as u8);
            children.push(self.build(child, csr, h, pa, street, size));
        }
        if let Kind::Decision { children: c, .. } = &mut self.nodes[id].kind {
            *c = children;
        }
        id
    }

    /// Deal this iteration's runout.
    fn deal(&mut self) -> Chance {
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
        let buckets = [
            (visible_now < 4).then(|| self.game.bucket_vector(&board[..4])),
            Some(self.game.bucket_vector(&board[..5])),
        ];
        let seed = crate::util::rng::xorshift_next_u64(&mut self.rng);
        Chance {
            board,
            dealt,
            showdown: PreparedShowdown::new(board),
            buckets,
            scale,
            seed,
        }
    }

    /// Regret matching on every row into `sigma`.
    fn refresh_sigma(&mut self) {
        let (regrets, sigma) = (&self.regrets, &mut self.sigma);
        for &(at, width) in &self.rows {
            let r = &regrets[at..at + width];
            let pos: f64 = r.iter().map(|&x| x.max(0.0)).sum();
            let out = &mut sigma[at..at + width];
            if pos > 0.0 {
                for (o, &x) in out.iter_mut().zip(r) {
                    *o = x.max(0.0) / pos;
                }
            } else {
                out.fill(1.0 / width as f64);
            }
        }
    }

    /// The current strategy at `at` for one hand.
    fn current(&self, at: usize, width: usize) -> &[f64] {
        &self.sigma[at..at + width]
    }

    /// One alternating discounted-CFR update for traverser `p`: reaches top-down,
    /// leaf values (in parallel — the expensive part), then values and
    /// regret updates bottom-up.
    #[allow(clippy::needless_range_loop)] // indexes several per-hand arrays together
    fn iterate(&mut self, p: usize, w: &Weights, chance: &Chance) {
        let o = 1 - p;
        let n = self.nodes.len();
        self.refresh_sigma();
        let mut reach_p: Vec<Option<Vector>> = vec![None; n];
        let mut reach_o: Vec<Option<Vector>> = vec![None; n];
        reach_p[0] = Some(self.ranges[p].clone());
        reach_o[0] = Some(self.ranges[o].clone());
        // Nodes are built in pre-order, so a parent always precedes its children.
        for id in 0..n {
            let Kind::Decision {
                player,
                width,
                children,
                at,
                ..
            } = &self.nodes[id].kind
            else {
                continue;
            };
            let (rp, ro) = (reach_p[id].clone().unwrap(), reach_o[id].clone().unwrap());
            for (a, &c) in children.iter().enumerate() {
                let (mut cp, mut co) = (rp.clone(), ro.clone());
                let mover = if *player == p { &mut cp } else { &mut co };
                for (h, r) in mover.iter_mut().enumerate() {
                    if *r > 0.0 {
                        *r *= self.sigma[at + h * width + a];
                    }
                }
                reach_p[c] = Some(cp);
                reach_o[c] = Some(co);
            }
        }

        // Leaf values for p, one vector per continuation p might choose.
        let leaves: Vec<usize> = (0..n)
            .filter(|&i| matches!(self.nodes[i].kind, Kind::Leaf { .. }))
            .collect();
        // Exact: one walk per leaf.  Sampled: `rollouts` per leaf, averaged,
        // each on its own random stream.
        let m = self.rollouts.max(1);
        let sampled = self.rollouts > 0;
        let iteration_seed = chance.seed;
        let tasks: Vec<(usize, Option<u64>)> = leaves
            .iter()
            .flat_map(|&id| {
                (0..m).map(move |r| {
                    let seed =
                        sampled.then(|| mix(iteration_seed, (id * m + r) as u64 * 2 + p as u64));
                    (id, seed)
                })
            })
            .collect();
        let results: Vec<Vec<Vector>> = tasks
            .par_iter()
            .map(|&(id, seed)| self.leaf_values(id, p, reach_o[id].as_ref().unwrap(), chance, seed))
            .collect();
        let mut by_leaf: HashMap<usize, Vec<Vector>> = HashMap::new();
        for ((id, _), vals) in tasks.into_iter().zip(results) {
            let slot = by_leaf
                .entry(id)
                .or_insert_with(|| vec![vec![0.0; NUM_COMBOS]; vals.len()]);
            for (acc, v) in slot.iter_mut().zip(&vals) {
                for (x, y) in acc.iter_mut().zip(v) {
                    *x += y / m as f64;
                }
            }
        }

        // Bottom-up: values, regrets, strategy sums.
        let mut value: Vec<Option<Vector>> = vec![None; n];
        for id in (0..n).rev() {
            let v = match &self.nodes[id].kind {
                Kind::Fold { payoff } => fold_values(payoff[p], reach_o[id].as_ref().unwrap()),
                Kind::Leaf { choice, .. } => {
                    let vals = by_leaf.remove(&id).unwrap();
                    let k = vals.len();
                    let at = choice[p];
                    // Counterfactual values: every hand in the range, whether
                    // or not it plays into this leaf now — an action whose
                    // probability fell to zero must still be valued.
                    let mut v = vec![0.0; NUM_COMBOS];
                    for h in 0..NUM_COMBOS {
                        if self.ranges[p][h] <= 0.0 {
                            continue;
                        }
                        if k == 1 {
                            v[h] = vals[0][h];
                            continue;
                        }
                        let sigma = &self.sigma[at + h * k..at + (h + 1) * k];
                        v[h] = (0..k).map(|c| sigma[c] * vals[c][h]).sum();
                        for c in 0..k {
                            let r = &mut self.regrets[at + h * k + c];
                            *r = w.decay(*r) + vals[c][h] - v[h];
                        }
                    }
                    v
                }
                Kind::Decision {
                    player,
                    width,
                    children,
                    at,
                    ..
                } => {
                    let (width, at) = (*width, *at);
                    let kids: Vec<Vector> =
                        children.iter().map(|&c| value[c].take().unwrap()).collect();
                    if *player == p {
                        let rp = reach_p[id].as_ref().unwrap();
                        let mut v = vec![0.0; NUM_COMBOS];
                        for h in 0..NUM_COMBOS {
                            if self.ranges[p][h] <= 0.0 {
                                continue;
                            }
                            let sigma = &self.sigma[at + h * width..at + (h + 1) * width];
                            v[h] = (0..width).map(|a| sigma[a] * kids[a][h]).sum();
                            for a in 0..width {
                                let i = at + h * width + a;
                                self.regrets[i] = w.decay(self.regrets[i]) + kids[a][h] - v[h];
                                self.strat[i] += w.strategy * rp[h] * sigma[a];
                            }
                        }
                        v
                    } else {
                        let mut v = vec![0.0; NUM_COMBOS];
                        for kid in &kids {
                            for (x, y) in v.iter_mut().zip(kid) {
                                *x += y;
                            }
                        }
                        v
                    }
                }
            };
            value[id] = Some(v);
        }
    }

    /// Seat `p`'s per-hand value at leaf `id` for each continuation it could
    /// choose, against the opponent's reach split by the opponent's current
    /// continuation choice — on this iteration's runout.  With `rng` the rest
    /// of the hand is one sampled rollout (see [`continue_hand`](Self::continue_hand)),
    /// otherwise its exact expectation.
    fn leaf_values(
        &self,
        id: usize,
        p: usize,
        reach_o: &[f64],
        chance: &Chance,
        rng: Option<u64>,
    ) -> Vec<Vector> {
        let Kind::Leaf {
            gs,
            history,
            sr,
            choice,
        } = &self.nodes[id].kind
        else {
            unreachable!()
        };
        let o = 1 - p;
        let k = self.k();
        // The runout kills hands that hold one of its cards.
        let alive = |h: usize| {
            let [a, b] = cards(h);
            chance.dealt & ((1 << a) | (1 << b)) == 0
        };
        let mut opp: Vec<Vector> = vec![vec![0.0; NUM_COMBOS]; k];
        for h in 0..NUM_COMBOS {
            if reach_o[h] <= 0.0 || !alive(h) {
                continue;
            }
            if k == 1 {
                opp[0][h] = reach_o[h];
            } else {
                let sigma = self.current(choice[o] + h * k, k);
                for c in 0..k {
                    opp[c][h] = reach_o[h] * sigma[c];
                }
            }
        }
        let mine: Vec<bool> = (0..NUM_COMBOS)
            .map(|h| self.ranges[p][h] > 0.0 && alive(h))
            .collect();
        let mut gs = gs.clone();
        gs.board = chance.board;
        let mut hist = history.clone();
        let mut rng = rng.map(|r| r | 1);
        let mut out = self.continue_hand(
            &mut gs,
            &mut hist,
            *sr,
            p,
            &opp,
            &mine,
            chance,
            rng.as_mut(),
        );
        for v in &mut out {
            for (h, x) in v.iter_mut().enumerate() {
                *x = if mine[h] { *x * chance.scale } else { 0.0 };
            }
        }
        out
    }

    /// The rest of the hand from `gs` with both seats on their continuation
    /// strategies: seat `p`'s value per hand for each of its `k` choices,
    /// summed over the opponent's choices (`opp[c]` = opponent reach on
    /// choice `c`).  Linear in the opponent reach, so the opponent's choices
    /// ride down together and only add up at the terminals.
    ///
    /// Exact (`rng = None`) it walks every action — tens of thousands of
    /// nodes below a deep flop leaf.  With `rng` it follows **one public
    /// action path**, drawing each action from `q`, the action mix averaged
    /// over the acting range, and weights every hand by `π(a|h) / q(a)`: an
    /// unbiased estimate of the exact value for **every hand pair at once**
    /// (the walk is linear in each seat's action probabilities), unlike a
    /// rollout of one dealt hand pair.  `q` keeps a uniform floor so no
    /// action some hand plays is left out.
    #[allow(clippy::needless_range_loop)] // indexes several per-hand arrays together
    #[allow(clippy::too_many_arguments)]
    fn continue_hand(
        &self,
        gs: &mut GameState,
        history: &mut Vec<u8>,
        sr: u8,
        p: usize,
        opp: &[Vector],
        mine: &[bool],
        chance: &Chance,
        mut rng: Option<&mut u64>,
    ) -> Vec<Vector> {
        let k = self.k();
        if gs.is_terminal() {
            let total: Vector = (0..NUM_COMBOS)
                .map(|h| opp.iter().map(|r| r[h]).sum())
                .collect();
            let v = if gs.folded != 0 {
                let payoff = gs.terminal_payoffs()[p] as f64 / self.big_blind;
                fold_values(payoff, &total)
            } else {
                let half_pot = gs.pot as f64 / 2.0 / self.big_blind;
                let mut v = [0.0; NUM_COMBOS];
                let reach: &[f64; NUM_COMBOS] = total.as_slice().try_into().unwrap();
                chance.showdown.accumulate(reach, half_pot, &mut v);
                v.to_vec()
            };
            return vec![v; k];
        }
        if opp.iter().all(|r| r.iter().all(|&x| x <= 0.0)) {
            return vec![vec![0.0; NUM_COMBOS]; k];
        }
        let pl = gs.current_player();
        let acts = self.game.capped_actions(gs, sr);
        let width = acts.len();
        let visible = gs.board_cards_count();
        let active: Vec<bool> = if pl == p {
            mine.to_vec()
        } else {
            (0..NUM_COMBOS)
                .map(|h| opp.iter().any(|r| r[h] > 0.0))
                .collect()
        };
        let rows = self.continuation_rows(pl, visible, history, &acts, &active, chance);

        // Exact: every action at weight 1; sampled: one, at weight 1/q(a).
        let branches: Vec<(usize, f64)> = match rng.as_deref_mut() {
            None => (0..width).map(|a| (a, 1.0)).collect(),
            Some(state) => {
                let mut q = vec![0.0; width];
                for c in 0..k {
                    for h in (0..NUM_COMBOS).filter(|&h| active[h]) {
                        let w = if pl == p {
                            1.0
                        } else {
                            opp.get(c).map_or(0.0, |r| r[h])
                        };
                        for a in 0..width {
                            q[a] += w * rows[c][h * width + a];
                        }
                    }
                }
                let total: f64 = q.iter().sum();
                for x in &mut q {
                    *x = (1.0 - ROLLOUT_FLOOR) * *x / total.max(f64::MIN_POSITIVE)
                        + ROLLOUT_FLOOR / width as f64;
                }
                let u = xorshift_next_unit(state);
                let mut a = 0;
                let mut acc = q[0];
                while u >= acc && a + 1 < width {
                    a += 1;
                    acc += q[a];
                }
                vec![(a, 1.0 / q[a])]
            }
        };

        let mut out: Vec<Vector> = vec![vec![0.0; NUM_COMBOS]; k];
        for (a, weight) in branches {
            let mut child = gs.clone();
            let (os, ob) = (child.street, child.current_bet);
            child.apply_action(acts[a]);
            let csr = self.game.raises_after(sr, os, ob, &child);
            history.push(a as u8);
            if pl == p {
                let kid = self.continue_hand(
                    &mut child,
                    history,
                    csr,
                    p,
                    opp,
                    mine,
                    chance,
                    rng.as_deref_mut(),
                );
                for c in 0..k {
                    for h in (0..NUM_COMBOS).filter(|&h| active[h]) {
                        out[c][h] += weight * rows[c][h * width + a] * kid[c][h];
                    }
                }
            } else {
                let next: Vec<Vector> = (0..opp.len())
                    .map(|c| {
                        (0..NUM_COMBOS)
                            .map(|h| opp[c][h] * weight * rows[c][h * width + a])
                            .collect()
                    })
                    .collect();
                let kid = self.continue_hand(
                    &mut child,
                    history,
                    csr,
                    p,
                    &next,
                    mine,
                    chance,
                    rng.as_deref_mut(),
                );
                for c in 0..k {
                    for (x, y) in out[c].iter_mut().zip(&kid[c]) {
                        *x += y;
                    }
                }
            }
            history.pop();
        }
        out
    }

    /// Each continuation's distribution for every `active` hand of `player`
    /// at `history`: the blueprint row, biased for continuations 1..k.
    /// `[c][hand·width + action]`.
    fn continuation_rows(
        &self,
        player: usize,
        visible: usize,
        history: &[u8],
        acts: &[Action],
        active: &[bool],
        chance: &Chance,
    ) -> Vec<Vector> {
        let width = acts.len();
        let base = self.blueprint_rows(player, visible, history, acts, active, chance);
        let mut rows = vec![base];
        for c in 1..self.k() {
            let mut r = rows[0].clone();
            for h in (0..NUM_COMBOS).filter(|&h| active[h]) {
                bias(
                    &mut r[h * width..(h + 1) * width],
                    acts,
                    c as u8,
                    self.cfg.bias,
                );
            }
            rows.push(r);
        }
        rows
    }

    /// The blueprint's distribution at `history` for every `active` hand of
    /// `player`, flattened `hand·width + action`.
    fn blueprint_rows(
        &self,
        player: usize,
        visible: usize,
        history: &[u8],
        acts: &[Action],
        active: &[bool],
        chance: &Chance,
    ) -> Vector {
        let width = acts.len();
        let mut out = vec![0.0; NUM_COMBOS * width];
        let buckets = match visible {
            4 => chance.buckets[0].as_ref(),
            5 => chance.buckets[1].as_ref(),
            _ => None,
        };
        // A dense key is the node's block start plus the bucket.
        let dense_base = self
            .game
            .uses_dense_keys()
            .then(|| self.game.key_from_bucket(player, visible, 0, history));
        for h in 0..NUM_COMBOS {
            if !active[h] {
                continue;
            }
            let key = match (buckets, dense_base) {
                (Some(b), Some(base)) if base != crate::games::blueprint::NO_INFO_SET => {
                    base + b[h]
                }
                (Some(b), _) => self.game.key_from_bucket(player, visible, b[h], history),
                (None, _) => {
                    self.game
                        .key_for(player, combo_cards(h), &chance.board[..visible], history)
                }
            };
            self.policy
                .probs_into(key, acts, &mut out[h * width..(h + 1) * width]);
        }
        out
    }

    fn result(&self, hero_hole: [u8; 2], iterations: u64, elapsed: Duration) -> SearchResult {
        let avg = |at: usize, width: usize| -> Option<Vector> {
            let s = &self.strat[at..at + width];
            let total: f64 = s.iter().sum();
            (total > 0.0).then(|| s.iter().map(|x| x / total).collect())
        };
        let mut strategy = HashMap::new();
        for node in &self.nodes {
            let Kind::Decision {
                player, width, at, ..
            } = &node.kind
            else {
                continue;
            };
            for h in 0..NUM_COMBOS {
                if let Some(s) = avg(at + h * width, *width) {
                    strategy.insert(
                        subgame_info_key(*player, combo_cards(h), &self.board5, &node.path),
                        s,
                    );
                }
            }
        }
        let Kind::Decision { width, at, .. } = &self.nodes[0].kind else {
            panic!("search root is not a decision");
        };
        let root_strategies: Vec<Option<Vector>> = (0..NUM_COMBOS)
            .map(|h| avg(at + h * width, *width))
            .collect();
        let mine = combo_index(hero_hole[0], hero_hole[1]);
        let hero = root_strategies[mine]
            .clone()
            .unwrap_or_else(|| vec![1.0 / *width as f64; *width]);
        let report = self
            .cfg
            .debug
            .then(|| self.report(&hero, iterations, elapsed));
        SearchResult {
            hero,
            root_strategies,
            strategy,
            report,
        }
    }

    /// Range-averaged strategy of `player` at decision node `id`, from the
    /// search and from the blueprint (on the root board).
    fn range_mix(&self, id: usize) -> (Vector, Vector) {
        let Kind::Decision {
            player,
            width,
            at,
            actions,
            history,
            ..
        } = &self.nodes[id].kind
        else {
            unreachable!()
        };
        let visible: Vec<u8> = self
            .board5
            .iter()
            .copied()
            .filter(|&c| c != NO_CARD)
            .collect();
        let (mut s, mut b, mut total) = (vec![0.0; *width], vec![0.0; *width], 0.0);
        let mut row = vec![0.0; *width];
        for (h, &r) in self.ranges[*player].iter().enumerate() {
            let st = &self.strat[at + h * width..at + (h + 1) * width];
            let sum: f64 = st.iter().sum();
            if r <= 0.0 || sum <= 0.0 {
                continue;
            }
            let key = self
                .game
                .key_for(*player, combo_cards(h), &visible, history);
            self.policy.probs_into(key, actions, &mut row);
            for a in 0..*width {
                s[a] += r * st[a] / sum;
                b[a] += r * row[a];
            }
            total += r;
        }
        let norm = |v: Vector| {
            v.into_iter()
                .map(|x| x / total.max(f64::MIN_POSITIVE))
                .collect()
        };
        (norm(s), norm(b))
    }

    /// The debug account: iterations, our hand's mix, our whole range's mix
    /// and the opponent's replies to each of our root actions — search next
    /// to blueprint.
    fn report(&self, hero: &[f64], iterations: u64, elapsed: Duration) -> String {
        use std::fmt::Write;
        let fmt = |v: &[f64]| {
            v.iter()
                .map(|x| format!("{x:5.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let Kind::Decision {
            children, actions, ..
        } = &self.nodes[0].kind
        else {
            unreachable!()
        };
        let labels = |acts: &[Action]| {
            acts.iter()
                .map(|a| format!("{a:?}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut out = String::new();
        let leaves = self
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, Kind::Leaf { .. }))
            .count();
        let rollouts = if self.rollouts == 0 {
            "exact".to_string()
        } else {
            format!("{} rollouts", self.rollouts)
        };
        let _ = writeln!(
            out,
            "vector search: {iterations} iterations in {} ms, {leaves} leaves × {rollouts}, root [{}]",
            elapsed.as_millis(),
            labels(actions)
        );
        let _ = writeln!(out, "  our hand:    search [{}]", fmt(hero));
        let (s, b) = self.range_mix(0);
        let _ = writeln!(
            out,
            "  our range:   search [{}]  blueprint [{}]",
            fmt(&s),
            fmt(&b)
        );
        for (a, &c) in children.iter().enumerate() {
            let Kind::Decision {
                player,
                actions: replies,
                ..
            } = &self.nodes[c].kind
            else {
                continue;
            };
            if *player == self.hero {
                continue;
            }
            let (s, b) = self.range_mix(c);
            let _ = writeln!(
                out,
                "  after our {:?}, opponent [{}]:",
                actions[a],
                labels(replies)
            );
            let _ = writeln!(out, "    search [{}]  blueprint [{}]", fmt(&s), fmt(&b));
        }
        out
    }
}

/// One iteration's discounting: accumulated positive and negative regrets
/// are scaled before the new regret is added; the strategy sum gains the
/// current strategy at weight `strategy`.  (Scaling the old sum rather than
/// the new term is the same up to a common factor for the strategy, which
/// normalization removes.)
struct Weights {
    positive: f64,
    negative: f64,
    strategy: f64,
}

impl Weights {
    fn decay(&self, r: f64) -> f64 {
        r * if r > 0.0 {
            self.positive
        } else {
            self.negative
        }
    }
}

/// Fold terminal: `payoff` (bb, for the seat being valued) times the
/// opponent reach compatible with each hand (blockers removed).
fn fold_values(payoff: f64, opp: &[f64]) -> Vector {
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

/// Share of a rollout's action draw spread uniformly over the menu, so an
/// action few hands of the acting range play is still sampled now and then
/// (and its importance weight stays bounded).
const ROLLOUT_FLOOR: f64 = 0.1;

/// A per-task seed from the iteration's seed (splitmix64 finalizer).
fn mix(seed: u64, task: u64) -> u64 {
    let mut z = seed ^ task.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// [`combo_cards`] by table: the hot loops call it per hand per node, and
/// `combo_cards` searches.
fn cards(h: usize) -> [u8; 2] {
    static TABLE: std::sync::OnceLock<Vec<[u8; 2]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| (0..NUM_COMBOS).map(combo_cards).collect())[h]
}

/// `C(n, k)` for the small `k` of a runout.
fn choose(n: u64, k: u64) -> f64 {
    (0..k).map(|i| (n - i) as f64 / (i + 1) as f64).product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolving::belief_state::BeliefState;
    use crate::validation::resolving::leaf_eval::CheckdownLeafEval;
    use crate::validation::resolving::subgame::Subgame;
    use crate::validation::solver::best_response::exploitability;
    use poker_core::make_card;
    use poker_core::state::MAX_PLAYERS;

    /// Always check, else call: the continuation of a check-down.
    struct Passive;
    impl ContinuationPolicy for Passive {
        fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
            let i = actions
                .iter()
                .position(|a| matches!(a, Action::Check))
                .or_else(|| actions.iter().position(|a| matches!(a, Action::Call)))
                .unwrap_or(0);
            let mut p = vec![0.0; actions.len()];
            p[i] = 1.0;
            p
        }
    }

    struct Uniform;
    impl ContinuationPolicy for Uniform {
        fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
            vec![1.0 / actions.len() as f64; actions.len()]
        }
    }

    fn public_root(board: [u8; 5], stack: u32, street: u8) -> GameState {
        let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
        holes[0] = [make_card(0, 1), make_card(1, 1)];
        holes[1] = [make_card(0, 2), make_card(1, 2)];
        let mut gs = GameState::new(2, 2, 1, [stack; MAX_PLAYERS], holes, board, 0);
        while gs.street < street && !gs.is_terminal() {
            let acts = poker_core::legal_actions(&gs);
            gs.apply_action(if acts.contains(&Action::Check) {
                Action::Check
            } else {
                Action::Call
            });
        }
        gs
    }

    fn turn_board() -> [u8; 5] {
        [
            make_card(12, 0),
            make_card(11, 1),
            make_card(7, 2),
            make_card(2, 3),
            NO_CARD,
        ]
    }

    #[test]
    fn choose_counts_runouts() {
        assert_eq!(choose(48, 1), 48.0);
        assert_eq!(choose(49, 2), 1176.0);
        assert_eq!(choose(45, 2), 990.0);
    }

    #[test]
    fn fold_values_remove_blockers() {
        let mut opp = vec![0.0; NUM_COMBOS];
        let (a, b, c) = (make_card(12, 0), make_card(12, 1), make_card(3, 2));
        opp[combo_index(a, b)] = 1.0; // shares card a with hero (a, c)
        opp[combo_index(make_card(5, 0), make_card(5, 1))] = 2.0;
        let v = fold_values(1.5, &opp);
        assert!((v[combo_index(a, c)] - 1.5 * 2.0).abs() < 1e-12);
        assert!((v[combo_index(make_card(9, 0), make_card(9, 1))] - 1.5 * 3.0).abs() < 1e-12);
    }

    /// The correctness gate: with a check-down continuation each leaf is
    /// worth the oracle's check-down leaf, so both solve the same turn game,
    /// and the search's strategy must be near-unexploitable there — with
    /// every hand of both ranges in play, not a two-hand duel.
    #[test]
    fn vector_search_with_a_checkdown_continuation_matches_the_oracle() {
        let board = turn_board();
        let root = public_root(board, 20, 2);
        let me = root.current_player();
        let hands0 = [
            [make_card(12, 1), make_card(12, 2)],
            [make_card(6, 0), make_card(5, 0)],
            [make_card(10, 2), make_card(9, 2)],
        ];
        let hands1 = [
            [make_card(8, 0), make_card(8, 1)],
            [make_card(10, 0), make_card(9, 1)],
            [make_card(11, 3), make_card(4, 3)],
        ];
        let beliefs = [
            BeliefState::from_hands(&hands0),
            BeliefState::from_hands(&hands1),
        ];
        let game = BlueprintHoldem::new(20, 2, 1, 0).with_raise_cap(10);
        let hero_hole = beliefs[me].iter_nonzero().next().unwrap().0;
        let input = SearchRoot {
            game: &game,
            root: root.clone(),
            street_raises: 0,
            history: Vec::new(),
            ranges: beliefs.clone(),
            hero_hole,
        };
        let cfg = VectorSearchConfig {
            iterations: 4_000,
            time_limit: None,
            continuations: 1,
            ..Default::default()
        };
        let res = vector_search(&input, &Passive, &cfg);

        let leaf = CheckdownLeafEval::new();
        let oracle = Subgame::new(root, &beliefs, &leaf);
        let expl = exploitability(&oracle, &res.strategy);
        println!("vector search, check-down continuation: {expl:.4} bb exploitable in the oracle");
        assert!(
            expl < 0.05,
            "vector search should be near-optimal in the oracle game, got {expl}"
        );
        assert!((res.hero.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }

    /// A deep flop with full ranges and K = 4: valid distributions for every
    /// hand, and no hand is left untrained — the property the sampled search
    /// lacked.  The report renders.
    #[test]
    fn four_continuation_flop_search_trains_every_hand() {
        let board = [
            make_card(12, 0),
            make_card(11, 1),
            make_card(7, 2),
            NO_CARD,
            NO_CARD,
        ];
        let root = public_root(board, 40, 1);
        let game = BlueprintHoldem::new(40, 2, 1, 0).with_raise_cap(1);
        let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
        for r in &mut ranges {
            r.remove_board(&board[..3]);
        }
        let hero_hole = [make_card(10, 3), make_card(10, 2)];
        let input = SearchRoot {
            game: &game,
            root,
            street_raises: 0,
            history: Vec::new(),
            ranges: ranges.clone(),
            hero_hole,
        };
        let cfg = VectorSearchConfig {
            iterations: 3,
            time_limit: None,
            min_iterations: 0,
            debug: true,
            ..Default::default()
        };
        let res = vector_search(&input, &Uniform, &cfg);
        let in_range = ranges[input.root.current_player()]
            .probs
            .iter()
            .filter(|&&r| r > 0.0)
            .count();
        let trained = res.root_strategies.iter().flatten().count();
        assert_eq!(
            trained, in_range,
            "every hand in range is trained every iteration"
        );
        for s in res.root_strategies.iter().flatten() {
            assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        }
        let report = res.report.expect("asked for a report");
        assert!(
            report.contains("our range:") && report.contains("after our"),
            "{report}"
        );
    }

    /// A sampled rollout is an unbiased estimate of the exact rest-of-hand
    /// walk for every hand at once: averaged over many rollouts it matches
    /// the exact leaf values, with K = 4 biased continuations in play.
    #[test]
    fn rollouts_average_to_the_exact_leaf_values() {
        let board = [
            make_card(12, 0),
            make_card(11, 1),
            make_card(7, 2),
            NO_CARD,
            NO_CARD,
        ];
        let root = public_root(board, 20, 1);
        let game = BlueprintHoldem::new(20, 2, 1, 0).with_raise_cap(1);
        let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
        for r in &mut ranges {
            r.remove_board(&board[..3]);
        }
        let hero_hole = [make_card(10, 3), make_card(10, 2)];
        let input = SearchRoot {
            game: &game,
            root,
            street_raises: 0,
            history: Vec::new(),
            ranges,
            hero_hole,
        };
        let cfg = VectorSearchConfig {
            rollouts: 1,
            ..Default::default()
        };
        let mut s = Search::new(&input, &Uniform, &cfg);
        // Uneven continuation choices, so the opponent's reach split matters.
        for (i, r) in s.regrets.iter_mut().enumerate() {
            *r = (i % 7) as f64 - 2.0;
        }
        s.refresh_sigma();
        let chance = s.deal();
        // The check-check leaf: the whole turn and river below it.
        let leaf = s
            .nodes
            .iter()
            .position(|n| matches!(n.kind, Kind::Leaf { .. }))
            .unwrap();
        let p = 0;
        let reach_o = s.ranges[1].clone();
        let exact = s.leaf_values(leaf, p, &reach_o, &chance, None);
        let n = 20_000;
        let mut mean = vec![vec![0.0; NUM_COMBOS]; exact.len()];
        for seed in 0..n {
            let v = s.leaf_values(leaf, p, &reach_o, &chance, Some(mix(7, seed)));
            for (m, x) in mean.iter_mut().zip(&v) {
                for (a, b) in m.iter_mut().zip(x) {
                    *a += b / n as f64;
                }
            }
        }
        for c in 0..exact.len() {
            let err: f64 = exact[c]
                .iter()
                .zip(&mean[c])
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let size: f64 = exact[c].iter().map(|a| a * a).sum::<f64>().sqrt();
            println!("continuation {c}: relative error {:.4}", err / size);
            assert!(
                err / size < 0.03,
                "continuation {c}: rollouts average {:.4} away from the exact walk",
                err / size
            );
        }
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use crate::games::blueprint::RaiseCaps;
    use crate::resolving::belief_state::BeliefState;
    use poker_core::make_card;
    use poker_core::state::MAX_PLAYERS;

    struct Uniform;
    impl ContinuationPolicy for Uniform {
        fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
            vec![1.0 / actions.len() as f64; actions.len()]
        }
    }

    /// Iteration cost on a 200bb single-raised pot, flop and turn:
    /// `cargo test --release -p poker-ai --lib vector_search_speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn vector_search_speed() {
        let board = [
            make_card(12, 0),
            make_card(7, 1),
            make_card(2, 2),
            make_card(9, 3),
            NO_CARD,
        ];
        let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
        holes[0] = [make_card(0, 1), make_card(1, 1)];
        holes[1] = [make_card(0, 2), make_card(1, 2)];
        let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
        for (street, k, rollouts) in [(1u8, 4usize, 8usize), (1, 4, 2), (1, 4, 1), (2, 4, 0)] {
            let mut root = GameState::new(2, 2, 1, [400; MAX_PLAYERS], holes, board, 0);
            root.apply_action(Action::Raise(4)); // 2bb open, called
            root.apply_action(Action::Call);
            while root.street < street {
                root.apply_action(Action::Check);
            }
            let visible = root.board_cards_count();
            let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
            for r in &mut ranges {
                r.remove_board(&board[..visible]);
            }
            let input = SearchRoot {
                game: &game,
                root,
                street_raises: 0,
                history: Vec::new(),
                ranges,
                hero_hole: [make_card(10, 3), make_card(10, 2)],
            };
            let cfg = VectorSearchConfig {
                iterations: 6,
                time_limit: None,
                min_iterations: 0,
                continuations: k,
                rollouts,
                debug: true,
                ..Default::default()
            };
            let res = vector_search(&input, &Uniform, &cfg);
            println!(
                "street {street} K={k}: {}",
                res.report.unwrap().lines().next().unwrap()
            );
        }
    }
}
