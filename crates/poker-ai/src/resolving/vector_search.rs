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
//!   blueprint's remaining tree, not a rollout).  Sampled rollouts were
//!   tried and dropped: their noise is independent per leaf, so it does not
//!   cancel in the regrets the way the shared runout's does, and regret
//!   matching spreads it over the four bet sizes — at 57 iterations a flop
//!   range that converges to 96% check played 50% check with two rollouts
//!   per leaf, 96% with exact walks.
//! * the search starts at the blueprint (warm start): with the few
//!   iterations a 3 s budget affords on a deep flop, a cold start is still
//!   near uniform.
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
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use poker_core::action::Action;
use poker_core::state::{GameState, NO_CARD};

use crate::abstraction::features::{PreparedRunout, PreparedShowdown};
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
    /// Warm start: the search begins at the blueprint, counted as this many
    /// prior iterations of evidence (Brown & Sandholm's strategy-based warm
    /// starting).  Cold, the strategies need hundreds of iterations to leave
    /// uniform — which on the flop means betting 80% with four bet sizes —
    /// and a 3 s search gets ~60.  `0` starts uniform.
    pub warm: u64,
    /// Rest-of-hand walk pruning: a hand leaves the walk below a node once
    /// its probability of getting there (since the leaf, under its likeliest
    /// continuation) is at most this.  Each pruned line was worth at most
    /// `prune` times its payoff to the hand.  `0` prunes only exact zeros,
    /// which is exact.
    pub prune: f64,
    /// Safe search (Brown & Sandholm's safe subgame solving, the re-solving
    /// gadget): each opponent hand may decline the searched game and take
    /// its value under the blueprint instead, so the search gains only
    /// where it can do so without giving any opponent hand more than the
    /// blueprint did.  Unsafe, the search optimized against a blueprint-like
    /// opponent: +44 bb/100 against the blueprint itself, −32 ± 21 against
    /// Slumbot.
    pub safe: bool,
    pub seed: u64,
    /// Fill [`SearchResult::report`].
    pub debug: bool,
}

impl Default for VectorSearchConfig {
    fn default() -> Self {
        Self {
            iterations: u64::MAX,
            time_limit: Some(Duration::from_secs(3)),
            min_iterations: 5,
            continuations: CONTINUATIONS,
            bias: 5.0,
            discount: Discount::LINEAR,
            warm: 20,
            prune: 1e-3,
            safe: true,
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
    /// Every completion of the root board, for leaves where an all-in was
    /// called: no decisions remain there, so their value is the showdown
    /// averaged over the runout — computed over many completions instead of
    /// the iteration's one.  On the flop a single sampled runout makes the
    /// 400bb all-in lines the noisiest regrets in the tree, and regret
    /// matching turned that noise into shoves (searched flops: 5% all-in for
    /// us, 5-7% for the opponent after our bets, blueprint ~0%).
    runout: PreparedRunout,
    /// Iterations started, for [`Chance::round`].
    round: u64,
    /// Rest-of-hand walk work, for the debug report: decision nodes,
    /// terminals and blueprint rows looked up.
    walked: [AtomicU64; 3],
    /// The blueprint as a strategy over this tree: every decision row at the
    /// blueprint and every leaf on the unbiased continuation.  Valued each
    /// iteration for the safe search's per-hand reference.
    bp_sigma: Vec<f64>,
    /// Safe search: per opponent hand, the gadget's regrets for taking its
    /// blueprint value (`[0]`) or playing the searched game (`[1]`).
    gadget: Vec<[f64; 2]>,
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
        // The warm start stands for iterations 1..=warm.
        let clock = t + s.cfg.warm;
        let d = &s.cfg.discount;
        let w = Weights {
            positive: d.positive_factor(clock - 1),
            negative: d.negative_factor(clock - 1),
            strategy: d.strategy_weight(clock),
        };
        for p in 0..2 {
            s.refresh_sigma();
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
            runout: PreparedRunout::new(root.root.board),
            round: 0,
            walked: Default::default(),
            bp_sigma: Vec::new(),
            gadget: Vec::new(),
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
        s.warm_start(root.root.pot as f64 / s.big_blind);
        s.init_safety(root.root.pot as f64 / s.big_blind);
        s
    }

    /// The safe search's blueprint strategy and gadget.  The gadget starts on
    /// playing the searched game, at the size of the warm start's regrets,
    /// so the opponent first takes its blueprint value only where the search
    /// has driven a hand below it.
    fn init_safety(&mut self, pot_bb: f64) {
        if !self.cfg.safe {
            return;
        }
        let k = self.k();
        let visible: Vec<u8> = self.board5.iter().copied().filter(|&c| c != NO_CARD).collect();
        let mut bp = vec![0.0; self.regrets.len()];
        for node in &self.nodes {
            match &node.kind {
                Kind::Decision { player, width, actions, history, at, .. } => {
                    for h in 0..NUM_COMBOS {
                        let row = &mut bp[at + h * width..at + (h + 1) * width];
                        if self.ranges[*player][h] <= 0.0 {
                            row.fill(1.0 / *width as f64);
                            continue;
                        }
                        let key = self.game.key_for(*player, cards(h), &visible, history);
                        self.policy.probs_into(key, actions, row);
                    }
                }
                Kind::Leaf { choice, .. } => {
                    for &at in choice {
                        for h in 0..NUM_COMBOS {
                            bp[at + h * k] = 1.0;
                        }
                    }
                }
                Kind::Fold { .. } => {}
            }
        }
        self.bp_sigma = bp;
        let hero_mass: f64 = self.ranges[self.hero].iter().sum();
        let follow = pot_bb * hero_mass * self.cfg.warm as f64 / 2.0;
        self.gadget = vec![[0.0, follow]; NUM_COMBOS];
    }

    /// The gadget's current probability of each opponent hand playing the
    /// searched game.
    fn follow(&self) -> Vector {
        self.gadget
            .iter()
            .map(|&[t, f]| {
                let (t, f) = (t.max(0.0), f.max(0.0));
                if t + f > 0.0 {
                    f / (t + f)
                } else {
                    0.5
                }
            })
            .collect()
    }

    /// Seed every root-round decision at the blueprint as `warm` prior
    /// iterations: regrets proportional to the blueprint's probabilities, at
    /// the size `warm` iterations of Linear CFR would have accumulated
    /// (≈ `warm/2` times one iteration's regret, whose scale is the pot times
    /// the opponent's reach mass at the node), and the strategy sum at the
    /// blueprint weighted by our blueprint reach and those iterations' weights.
    fn warm_start(&mut self, pot_bb: f64) {
        let t0 = self.cfg.warm;
        if t0 == 0 {
            return;
        }
        let visible: Vec<u8> = self.board5.iter().copied().filter(|&c| c != NO_CARD).collect();
        let prior_weight: f64 = (1..=t0).map(|s| self.cfg.discount.strategy_weight(s)).sum();
        let n = self.nodes.len();
        let mut reach: Vec<Option<[Vector; 2]>> = vec![None; n];
        reach[0] = Some(self.ranges.clone());
        let mut row = Vec::new();
        for id in 0..n {
            let Kind::Decision { player, width, children, actions, history, at } = &self.nodes[id].kind else {
                continue;
            };
            let (pl, width, at) = (*player, *width, *at);
            let r = reach[id].take().unwrap();
            let opp_mass: f64 = r[1 - pl].iter().sum();
            let scale = pot_bb * opp_mass * t0 as f64 / 2.0;
            let mut kids: Vec<[Vector; 2]> = vec![r.clone(); width];
            row.resize(width, 0.0);
            for h in 0..NUM_COMBOS {
                if self.ranges[pl][h] <= 0.0 {
                    continue;
                }
                let key = self.game.key_for(pl, cards(h), &visible, history);
                self.policy.probs_into(key, actions, &mut row);
                for (a, &p) in row.iter().enumerate() {
                    self.regrets[at + h * width + a] = scale * p;
                    self.strat[at + h * width + a] = prior_weight * r[pl][h] * p;
                    kids[a][pl][h] *= p;
                }
            }
            for (&c, kid) in children.iter().zip(kids) {
                reach[c] = Some(kid);
            }
        }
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

    /// One alternating discounted-CFR update for traverser `p` (on the
    /// current `sigma`).  Safe, the opponent's root reach is thinned by the
    /// gadget, and the opponent's update also values the blueprint on the
    /// same runout and updates the gadget: per hand, the blueprint's value
    /// against the searched game's.
    fn iterate(&mut self, p: usize, w: &Weights, chance: &Chance) {
        if !self.cfg.safe {
            self.traverse(p, Some(w), chance, None);
            return;
        }
        let opp = 1 - self.hero;
        let follow = self.follow();
        let reference = (p == opp).then(|| {
            std::mem::swap(&mut self.sigma, &mut self.bp_sigma);
            let v = self.traverse(p, None, chance, None);
            std::mem::swap(&mut self.sigma, &mut self.bp_sigma);
            v
        });
        let searched = self.traverse(p, Some(w), chance, Some(&follow));
        if let Some(blueprint) = reference {
            for h in 0..NUM_COMBOS {
                if self.ranges[opp][h] <= 0.0 {
                    continue;
                }
                let (b, s, f) = (blueprint[h], searched[h], follow[h]);
                let ev = (1.0 - f) * b + f * s;
                let [t, fo] = &mut self.gadget[h];
                *t = w.decay(*t) + b - ev;
                *fo = w.decay(*fo) + s - ev;
            }
        }
    }

    /// One traversal for `p`: reaches top-down, leaf values (in parallel —
    /// the expensive part), then values bottom-up, with `p`'s regret and
    /// strategy updates when `w` is given.  `follow` thins the opponent's
    /// root reach (the safe search's gadget).  Returns `p`'s counterfactual
    /// values at the root.  (Simultaneous updates would need half the leaf
    /// walks, but converged far worse: at 57 iterations a flop range that
    /// alternating updates put at 96% check stayed at 79%.)
    #[allow(clippy::needless_range_loop)] // indexes several per-hand arrays together
    fn traverse(&mut self, p: usize, w: Option<&Weights>, chance: &Chance, follow: Option<&[f64]>) -> Vector {
        let n = self.nodes.len();
        let mut reach: Vec<Option<[Vector; 2]>> = vec![None; n];
        let mut root = self.ranges.clone();
        if let Some(f) = follow {
            for (r, &f) in root[1 - self.hero].iter_mut().zip(f) {
                *r *= f;
            }
        }
        reach[0] = Some(root);
        // Nodes are built in pre-order, so a parent always precedes its children.
        for id in 0..n {
            let Kind::Decision { player, width, children, at, .. } = &self.nodes[id].kind else {
                continue;
            };
            let r = reach[id].clone().unwrap();
            for (a, &c) in children.iter().enumerate() {
                let mut cr = r.clone();
                for (h, x) in cr[*player].iter_mut().enumerate() {
                    if *x > 0.0 {
                        *x *= self.sigma[at + h * width + a];
                    }
                }
                reach[c] = Some(cr);
            }
        }

        let leaves: Vec<usize> = (0..n)
            .filter(|&i| matches!(self.nodes[i].kind, Kind::Leaf { .. }))
            .collect();
        let results: Vec<[Vec<Vector>; 2]> = leaves
            .par_iter()
            .map(|&id| self.leaf_values(id, p, reach[id].as_ref().unwrap(), chance))
            .collect();
        let mut by_leaf: HashMap<usize, [Vec<Vector>; 2]> = leaves.into_iter().zip(results).collect();

        // Bottom-up: values, regrets, strategy sums.  Counterfactual values
        // cover every hand in a seat's range, whether or not it plays into
        // the node now — an action whose probability fell to zero must still
        // be valued.
        let mut value: Vec<Option<[Vector; 2]>> = vec![None; n];
        for id in (0..n).rev() {
            let r = reach[id].as_ref().unwrap();
            let v: [Vector; 2] = match &self.nodes[id].kind {
                Kind::Fold { payoff } => [fold_values(payoff[0], &r[1]), fold_values(payoff[1], &r[0])],
                Kind::Leaf { choice, .. } => {
                    let vals = by_leaf.remove(&id).unwrap();
                    let mut out = [vec![0.0; NUM_COMBOS], vec![0.0; NUM_COMBOS]];
                    for seat in [p] {
                        out[1 - p] = vals[1 - p][0].clone();
                        let k = vals[seat].len();
                        let at = choice[seat];
                        for h in 0..NUM_COMBOS {
                            if self.ranges[seat][h] <= 0.0 {
                                continue;
                            }
                            if k == 1 {
                                out[seat][h] = vals[seat][0][h];
                                continue;
                            }
                            let sigma = &self.sigma[at + h * k..at + (h + 1) * k];
                            let v: f64 = (0..k).map(|c| sigma[c] * vals[seat][c][h]).sum();
                            out[seat][h] = v;
                            let Some(w) = w else { continue };
                            for c in 0..k {
                                let i = at + h * k + c;
                                self.regrets[i] = w.decay(self.regrets[i]) + vals[seat][c][h] - v;
                            }
                        }
                    }
                    out
                }
                Kind::Decision { player, width, children, at, .. } => {
                    let (pl, width, at) = (*player, *width, *at);
                    let kids: Vec<[Vector; 2]> = children.iter().map(|&c| value[c].take().unwrap()).collect();
                    let mut out = [vec![0.0; NUM_COMBOS], vec![0.0; NUM_COMBOS]];
                    for kid in &kids {
                        for (x, y) in out[1 - pl].iter_mut().zip(&kid[1 - pl]) {
                            *x += y;
                        }
                    }
                    for h in 0..NUM_COMBOS {
                        if self.ranges[pl][h] <= 0.0 {
                            continue;
                        }
                        let sigma = &self.sigma[at + h * width..at + (h + 1) * width];
                        let v: f64 = (0..width).map(|a| sigma[a] * kids[a][pl][h]).sum();
                        out[pl][h] = v;
                        let Some(w) = w.filter(|_| pl == p) else { continue };
                        for a in 0..width {
                            let i = at + h * width + a;
                            self.regrets[i] = w.decay(self.regrets[i]) + kids[a][pl][h] - v;
                            self.strat[i] += w.strategy * r[pl][h] * sigma[a];
                        }
                    }
                    out
                }
            };
            value[id] = Some(v);
        }
        let [v0, v1] = value[0].take().unwrap();
        if p == 0 {
            v0
        } else {
            v1
        }
    }

    /// Seat `p`'s per-hand values at leaf `id`, one vector per continuation
    /// it could choose, against the opponent's reach split by the opponent's
    /// current continuation choice — on this iteration's runout.  (The other
    /// seat's entry is a zero placeholder: an alternating update only needs
    /// the traverser's values.)
    fn leaf_values(&self, id: usize, p: usize, reach: &[Vector; 2], chance: &Chance) -> [Vec<Vector>; 2] {
        let Kind::Leaf { gs, history, sr, choice } = &self.nodes[id].kind else {
            unreachable!()
        };
        let o = 1 - p;
        let k = self.k();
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
            let mut both = [vec![vec![0.0; NUM_COMBOS]], vec![vec![0.0; NUM_COMBOS]]];
            both[p] = vec![v.to_vec(); k];
            return both;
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
            let sigma = self.current(choice[o] + h * k, k);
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
        let mut both = [vec![vec![0.0; NUM_COMBOS]], vec![vec![0.0; NUM_COMBOS]]];
        both[p] = out;
        both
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
        let k = self.k();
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
        let k = self.k();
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
        let _ = writeln!(
            out,
            "vector search: {iterations} iterations in {} ms, {leaves} leaves, root [{}]",
            elapsed.as_millis(),
            labels(actions)
        );
        if self.cfg.safe {
            let opp = 1 - self.hero;
            let follow = self.follow();
            let mass: f64 = self.ranges[opp].iter().sum();
            let out_mass: f64 = self.ranges[opp].iter().zip(&follow).map(|(r, f)| r * (1.0 - f)).sum();
            let _ = writeln!(
                out,
                "  safe: {:.2} of the opponent's range takes its blueprint value",
                out_mass / mass.max(f64::MIN_POSITIVE)
            );
        }
        let per = |i: usize| self.walked[i].load(Relaxed) / iterations.max(1);
        let _ = writeln!(
            out,
            "  walk per iteration: {} nodes, {} terminals, {} blueprint rows",
            per(0),
            per(1),
            per(2)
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

/// Board completions an all-in leaf averages per iteration: a rotating
/// window over all of them (1176 on the flop, 48 on the turn).  32 cut the
/// runout's noise ~6× against the iteration's single runout; more cost more
/// than the rest of a turn iteration (~0.5 ms per leaf at 128, ~80 all-in
/// leaves per flop traversal).
const ALLIN_COMPLETIONS: usize = 32;

/// Levels at the top of each leaf's walk that branch in parallel.
const PAR_LEVELS: u8 = 2;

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
    use crate::validation::solver::best_response::{best_response_value, exploitability};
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
            safe: false,
            ..Default::default()
        };
        let res = vector_search(&input, &Passive, &cfg);

        let leaf = CheckdownLeafEval::new();
        let oracle = Subgame::new(root.clone(), &beliefs, &leaf);
        let expl = exploitability(&oracle, &res.strategy);
        println!("vector search, check-down continuation: {expl:.4} bb exploitable in the oracle");
        assert!(
            expl < 0.05,
            "vector search should be near-optimal in the oracle game, got {expl}"
        );
        assert!((res.hero.iter().sum::<f64>() - 1.0).abs() < 1e-9);

        // Safe: the opponent's best response gains nothing against the
        // searched strategy that it did not gain against the blueprint (here
        // a passive one, so exploitable), and the search still improves on
        // it.
        let opp = 1 - me;
        let blueprint = vector_search(
            &input,
            &Passive,
            &VectorSearchConfig { iterations: 0, min_iterations: 0, time_limit: None, continuations: 1, ..Default::default() },
        );
        let safe = vector_search(&input, &Passive, &VectorSearchConfig { safe: true, ..cfg });
        let br = |strategy: &HashMap<u64, Vec<f64>>| best_response_value(&oracle, opp, strategy);
        let (br_bp, br_safe, br_unsafe) = (br(&blueprint.strategy), br(&safe.strategy), br(&res.strategy));
        println!("opponent best response: vs blueprint {br_bp:.4}, vs safe search {br_safe:.4}, vs unsafe {br_unsafe:.4}");
        assert!(br_safe <= br_bp + 0.02, "safe search conceded {br_safe:.4} > blueprint's {br_bp:.4}");
        assert!(br_safe < br_bp - 0.05, "safe search should still improve on a passive blueprint");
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

    /// Leans one way per action, so the biased continuations differ.
    struct Skewed;
    impl ContinuationPolicy for Skewed {
        fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
            let raw: Vec<f64> = (0..actions.len()).map(|i| 1.0 + i as f64).collect();
            let total: f64 = raw.iter().sum();
            raw.into_iter().map(|x| x / total).collect()
        }
    }

    /// The leaf walk is zero-sum: seat 0's expected value against
    /// seat 1's reach plus seat 1's against seat 0's is exactly 0 — with
    /// K = 4 uneven continuation choices, blockers and the runout scale.
    #[test]
    fn leaf_values_of_both_seats_are_zero_sum() {
        let board = [make_card(12, 0), make_card(11, 1), make_card(7, 2), NO_CARD, NO_CARD];
        let root = public_root(board, 20, 1);
        let game = BlueprintHoldem::new(20, 2, 1, 0).with_raise_cap(1);
        let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
        for r in &mut ranges {
            r.remove_board(&board[..3]);
        }
        let hero_hole = [make_card(10, 3), make_card(10, 2)];
        let input = SearchRoot { game: &game, root, street_raises: 0, history: Vec::new(), ranges, hero_hole };
        let cfg = VectorSearchConfig { warm: 0, prune: 0.0, ..Default::default() };
        let mut s = Search::new(&input, &Skewed, &cfg);
        for (i, r) in s.regrets.iter_mut().enumerate() {
            *r = (i % 7) as f64 - 2.0;
        }
        s.refresh_sigma();
        let chance = s.deal();
        let k = s.k();
        for (id, node) in s.nodes.iter().enumerate() {
            let Kind::Leaf { choice, .. } = &node.kind else { continue };
            let reach = s.ranges.clone();
            let vals = [s.leaf_values(id, 0, &reach, &chance)[0].clone(), s.leaf_values(id, 1, &reach, &chance)[1].clone()];
            let mut total = 0.0;
            let mut size = 0.0;
            for seat in 0..2 {
                for h in 0..NUM_COMBOS {
                    let sigma = s.current(choice[seat] + h * k, k);
                    for c in 0..k {
                        let x = reach[seat][h] * sigma[c] * vals[seat][c][h];
                        total += x;
                        size += x.abs();
                    }
                }
            }
            assert!(size > 0.0, "leaf {id} has no value");
            assert!(total.abs() < 1e-9 * size.max(1.0), "leaf {id}: values sum to {total} (scale {size})");
        }
    }

    /// A stand-in blueprint as concentrated as a trained one: per key a
    /// pseudo-random distribution with a few dominant actions, quantized
    /// like `CompactPolicy` (so the smallest come out exactly zero).
    pub(super) struct Concentrated;
    impl ContinuationPolicy for Concentrated {
        fn probs(&self, key: u64, actions: &[Action]) -> Vec<f64> {
            let mut out = vec![0.0; actions.len()];
            self.probs_into(key, actions, &mut out);
            out
        }
        fn probs_into(&self, key: u64, _actions: &[Action], out: &mut [f64]) {
            let mut x = key ^ 0x9E37_79B9_7F4A_7C15;
            for o in out.iter_mut() {
                x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = x;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let u = (z >> 11) as f64 / (1u64 << 53) as f64;
                *o = u.powi(8);
            }
            let total: f64 = out.iter().sum();
            for o in out.iter_mut() {
                *o = (*o / total * 65535.0).round() / 65535.0;
            }
            if out.iter().all(|&o| o == 0.0) {
                out[0] = 1.0;
            }
        }
    }

    /// The default walk pruning stays close to the exact walk: on a deep
    /// flop under a concentrated blueprint, every leaf's reach-weighted
    /// values move by under 1% of their size.
    #[test]
    fn walk_pruning_is_close_to_exact() {
        use crate::games::blueprint::RaiseCaps;
        let board = [make_card(12, 0), make_card(7, 1), make_card(2, 2), NO_CARD, NO_CARD];
        let root = public_root(board, 400, 1);
        let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
        let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
        for r in &mut ranges {
            r.remove_board(&board[..3]);
        }
        let hero_hole = [make_card(10, 3), make_card(10, 2)];
        let input = SearchRoot { game: &game, root, street_raises: 0, history: Vec::new(), ranges, hero_hole };
        let exact = Search::new(&input, &Concentrated, &VectorSearchConfig { prune: 0.0, ..Default::default() });
        let pruned = Search::new(&input, &Concentrated, &VectorSearchConfig::default());
        let mut exact = exact;
        exact.refresh_sigma();
        let chance = exact.deal();
        let mut pruned = pruned;
        pruned.refresh_sigma();
        let (mut err, mut size, mut worst) = (0.0, 0.0, 0.0f64);
        for (id, node) in exact.nodes.iter().enumerate() {
            if !matches!(node.kind, Kind::Leaf { .. }) {
                continue;
            }
            let reach = exact.ranges.clone();
            for p in 0..2 {
                let a = &exact.leaf_values(id, p, &reach, &chance)[p];
                let b = &pruned.leaf_values(id, p, &reach, &chance)[p];
                let (mut e, mut z) = (0.0, 0.0);
                for (va, vb) in a.iter().zip(b) {
                    for h in 0..NUM_COMBOS {
                        e += reach[p][h] * (va[h] - vb[h]).abs();
                        z += reach[p][h] * va[h].abs();
                    }
                }
                err += e;
                size += z;
                if z > 0.0 {
                    worst = worst.max(e / z);
                }
            }
        }
        println!("pruning error: {:.5} overall, worst leaf {worst:.5}", err / size);
        assert!(err / size < 0.01, "pruned walk is off by {:.4} of the values", err / size);
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use crate::games::blueprint::RaiseCaps;
    use crate::resolving::belief_state::BeliefState;
    use poker_core::make_card;
    use poker_core::state::MAX_PLAYERS;

    /// Mostly check/call, the rest spread: a stand-in blueprint.
    struct MostlyPassive;
    impl ContinuationPolicy for MostlyPassive {
        fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
            let passive = actions.iter().position(|a| matches!(a, Action::Check | Action::Call));
            let n = actions.len() as f64;
            match passive {
                Some(i) if actions.len() > 1 => {
                    (0..actions.len()).map(|j| if j == i { 0.8 } else { 0.2 / (n - 1.0) }).collect()
                }
                _ => vec![1.0 / n; actions.len()],
            }
        }
    }

    /// How the range-wide root mix moves with iterations, cold and warm.
    #[test]
    #[ignore]
    fn vector_search_convergence_probe() {
        let board = [make_card(12, 0), make_card(7, 1), make_card(2, 2), NO_CARD, NO_CARD];
        let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
        holes[0] = [make_card(0, 1), make_card(1, 1)];
        holes[1] = [make_card(0, 2), make_card(1, 2)];
        let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
        let mut root = GameState::new(2, 2, 1, [400; MAX_PLAYERS], holes, board, 0);
        root.apply_action(Action::Raise(4));
        root.apply_action(Action::Call);
        let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
        for r in &mut ranges {
            r.remove_board(&board[..3]);
        }
        let runs = [(0u64, 20u64), (20, 5), (20, 20), (20, 57)];
        for (warm, iters) in runs {
            let input = SearchRoot {
                game: &game,
                root: root.clone(),
                street_raises: 0,
                history: Vec::new(),
                ranges: ranges.clone(),
                hero_hole: [make_card(10, 3), make_card(10, 2)],
            };
            let cfg = VectorSearchConfig {
                iterations: iters,
                time_limit: None,
                min_iterations: 0,
                debug: true,
                warm,
                ..Default::default()
            };
            let res = vector_search(&input, &MostlyPassive, &cfg);
            let rep = res.report.unwrap();
            println!("warm {warm:3} {iters:5}: {}", rep.lines().find(|l| l.contains("our range")).unwrap());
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
        for (street, k, prune) in [(1u8, 4usize, 0.0), (1, 4, 1e-3), (2, 4, 0.0), (2, 4, 1e-3)] {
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
                prune,
                debug: true,
                ..Default::default()
            };
            let res = vector_search(&input, &super::tests::Concentrated, &cfg);
            let rep = res.report.unwrap();
            let mut lines = rep.lines();
            println!("street {street} K={k} prune {prune}: {}", lines.next().unwrap());
            println!("  {}", lines.next().unwrap().trim());
        }
    }
}
