//! Pluribus-style depth-limited search, **vectorized over both ranges**.
//!
//! Its predecessor dealt one hand pair per iteration and kept a strategy per
//! hand, so with a few thousand iterations each of the ~1000 hands in a range
//! was trained on one or two noisy rollouts.  Its range-wide strategies came
//! out near-random (both players shoving 5–10% on every flop where the
//! blueprint never does) and our actual hand optimized against that noise:
//! the big blind led the flop 52% against Slumbot's 15% and the search lost
//! −52 ± 31 bb/100.  (Removed; `resolving/depth_limited.rs` in the history.)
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
//! Correctness is gated against the explicit-deal oracle: with one check-down
//! continuation the leaves are worth exactly the oracle's check-down leaf, so
//! the strategy must be near-unexploitable there.
//!
//! The code: `tree` builds the round and its warm start, `walk` values the
//! leaves, `safety` is the re-solving gadget, `report` the debug account;
//! this file holds the configuration and the CFR traversal.

mod continuation;
mod report;
mod safety;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod timing;
mod tree;
mod walk;

use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use poker_core::state::{GameState, NO_CARD};

use crate::abstraction::features::PreparedRunout;
use crate::games::blueprint::BlueprintHoldem;
use crate::resolving::belief_state::{combo_cards, combo_index, BeliefState, NUM_COMBOS};
use crate::resolving::vector_cfr::subgame_info_key;
use crate::solver::dcfr::Discount;

pub use continuation::{ContinuationPolicy, CONTINUATIONS};
use tree::{Kind, Node};
use walk::{fold_values, Chance};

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
    /// Safe search (after Brown & Sandholm's re-solving gadget): each
    /// opponent hand may decline the searched game and take its value under
    /// the blueprint instead.  That reference is the hand's *on-policy*
    /// blueprint value (both players on the blueprint), not the
    /// best-response value against it (the CBV Resolve uses), which would
    /// cost a best-response pass per iteration.  So the bound is on the
    /// opponent's range as a whole: the search cannot give the range more
    /// than the blueprint did, but against an exploitable blueprint
    /// (on-policy values below the CBVs) one hand can still gain beyond
    /// what the blueprint conceded while others lose.  Unsafe, the search
    /// optimized against a blueprint-like opponent: +44 bb/100 against the
    /// blueprint itself, −32 ± 21 against Slumbot.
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

/// The spot to search: an abstract-game state where the searcher acts.
pub struct SearchRoot<'a> {
    pub game: &'a BlueprintHoldem,
    /// Abstract state at the root.  Unrevealed board cards are `NO_CARD`;
    /// hole cards are ignored (the search covers both whole ranges).
    pub root: GameState,
    /// Raises already made on the root street (the blueprint's cap counter).
    pub street_raises: u8,
    /// Abstract action history from the start of the hand to the root — the
    /// prefix of every blueprint key the search looks up.
    pub history: Vec<u8>,
    /// Both ranges, engine-seat indexed, with board cards already removed.
    pub ranges: [BeliefState; 2],
    /// The searcher's actual hole cards.
    pub hero_hole: [u8; 2],
}

/// What a search returns.
pub struct SearchResult {
    /// The searcher's average strategy at the root for its actual hand.
    pub hero: Vec<f64>,
    /// The same for every hand the search trained (`None` = not in our range),
    /// indexed by combo — the likelihood for updating our own range.
    pub root_strategies: Vec<Option<Vec<f64>>>,
    /// Every trained decision strategy, keyed like the explicit `Subgame`
    /// oracle (`subgame_info_key` with the in-search action path).
    pub strategy: HashMap<u64, Vec<f64>>,
    /// With [`VectorSearchConfig::debug`]: a human-readable account of the root.
    pub report: Option<String>,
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
    /// The same for the safe search's reference walk (the blueprint valued
    /// on the opponent's updates), kept apart so `walked` compares with an
    /// unsafe search's while the reference's cost stays visible.
    ref_walked: [u64; 3],
    /// The blueprint as a strategy over this tree: every decision row at the
    /// blueprint and every leaf on the unbiased continuation.  Valued each
    /// iteration for the safe search's per-hand reference.
    bp_sigma: Vec<f64>,
    /// Safe search: per opponent hand, the gadget's regrets for taking its
    /// blueprint value (`[0]`) or playing the searched game (`[1]`).
    gadget: Vec<[f64; 2]>,
    /// Continuations the leaf walks carry: [`k`](Self::k), except while the
    /// safe search values its reference, which only ever continues with the
    /// blueprint itself (continuation 0).
    walk_k: usize,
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
        // The gadget's seed stands for at least one prior iteration (see
        // `init_safety`), so with `warm: 0` its first update does not decay
        // the seed to nothing.
        let gadget_clock = t + s.cfg.warm.max(1);
        let w = Weights {
            positive: d.positive_factor(clock - 1),
            negative: d.negative_factor(clock - 1),
            strategy: d.strategy_weight(clock),
            gadget: [d.positive_factor(gadget_clock - 1), d.negative_factor(gadget_clock - 1)],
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
            ref_walked: [0; 3],
            bp_sigma: Vec::new(),
            gadget: Vec::new(),
            walk_k: cfg.continuations.clamp(1, CONTINUATIONS),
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

    /// Continuation strategies per player at a leaf.
    fn k(&self) -> usize {
        self.cfg.continuations.clamp(1, CONTINUATIONS)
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
        let results: Vec<Vec<Vector>> = leaves
            .par_iter()
            .map(|&id| self.leaf_values(id, p, reach[id].as_ref().unwrap(), chance))
            .collect();
        let mut by_leaf: HashMap<usize, Vec<Vector>> = leaves.into_iter().zip(results).collect();

        // Bottom-up: `p`'s values, regrets, strategy sums.  Counterfactual
        // values cover every hand in `p`'s range, whether or not it plays
        // into the node now — an action whose probability fell to zero must
        // still be valued.
        let mut value: Vec<Option<Vector>> = vec![None; n];
        for id in (0..n).rev() {
            let r = reach[id].as_ref().unwrap();
            let v = match &self.nodes[id].kind {
                Kind::Fold { payoff } => fold_values(payoff[p], &r[1 - p]),
                Kind::Leaf { choice, .. } => {
                    let mut vals = by_leaf.remove(&id).unwrap();
                    let k = vals.len();
                    if k == 1 {
                        vals.pop().unwrap()
                    } else {
                        let mut out = vec![0.0; NUM_COMBOS];
                        for h in 0..NUM_COMBOS {
                            if self.ranges[p][h] <= 0.0 {
                                continue;
                            }
                            let at = choice[p] + h * k;
                            let sigma = &self.sigma[at..at + k];
                            let v: f64 = (0..k).map(|c| sigma[c] * vals[c][h]).sum();
                            out[h] = v;
                            let Some(w) = w else { continue };
                            for c in 0..k {
                                self.regrets[at + c] = w.decay(self.regrets[at + c]) + vals[c][h] - v;
                            }
                        }
                        out
                    }
                }
                Kind::Decision { player, width, children, at, .. } => {
                    let kids: Vec<Vector> = children.iter().map(|&c| value[c].take().unwrap()).collect();
                    let mut out = vec![0.0; NUM_COMBOS];
                    if *player != p {
                        for kid in &kids {
                            for (x, y) in out.iter_mut().zip(kid) {
                                *x += y;
                            }
                        }
                    } else {
                        for h in 0..NUM_COMBOS {
                            if self.ranges[p][h] <= 0.0 {
                                continue;
                            }
                            let at = at + h * width;
                            let sigma = &self.sigma[at..at + width];
                            let v: f64 = (0..*width).map(|a| sigma[a] * kids[a][h]).sum();
                            out[h] = v;
                            let Some(w) = w else { continue };
                            for a in 0..*width {
                                self.regrets[at + a] = w.decay(self.regrets[at + a]) + kids[a][h] - v;
                                self.strat[at + a] += w.strategy * r[p][h] * sigma[a];
                            }
                        }
                    }
                    out
                }
            };
            value[id] = Some(v);
        }
        value[0].take().unwrap()
    }

    /// The average strategies, and our hand's.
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
    /// `positive` and `negative` for the safe search's gadget, on its own
    /// clock.
    gadget: [f64; 2],
}

impl Weights {
    fn decay(&self, r: f64) -> f64 {
        r * if r > 0.0 {
            self.positive
        } else {
            self.negative
        }
    }

    fn decay_gadget(&self, r: f64) -> f64 {
        r * if r > 0.0 {
            self.gadget[0]
        } else {
            self.gadget[1]
        }
    }
}

/// [`combo_cards`] by table: the hot loops call it per hand per node, and
/// `combo_cards` searches.
fn cards(h: usize) -> [u8; 2] {
    static TABLE: std::sync::OnceLock<Vec<[u8; 2]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| (0..NUM_COMBOS).map(combo_cards).collect())[h]
}
