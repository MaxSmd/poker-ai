//! Vectorized range-vs-range subgame solving.
//!
//! The explicit-deal [`Subgame`](crate::validation::resolving::subgame::Subgame) enumerates
//! every `(h0, h1)` pair as a chance child — up to 1326×1326 ≈ 1.76 M
//! traversals.  The **public-tree** formulation here walks the shared betting
//! tree *once* and carries a length-[`NUM_COMBOS`] counterfactual-value vector
//! per node: hands are a vector dimension, not chance branches.  Card removal
//! between the two players is deferred to the terminals, where the showdown over
//! two ranges is the reach-weighted O(n log n) sweep
//! [`board_cfvs`](crate::abstraction::features::board_cfvs) rather than a
//! 1326×1326 pairwise loop.  The result is ~100–1000× the resolver throughput,
//! which is what makes full-range (not narrowed) resolves and deeper limits
//! affordable.
//!
//! The explicit-deal `Subgame` stays the **correctness oracle**: this solver
//! emits its average strategy under the *same* `info_key` (player + hand +
//! board + history), so
//! [`exploitability`](crate::validation::solver::best_response::exploitability) scores the
//! vectorized result inside the explicit game and the two must agree.
//!
//! **Scope.** This solves *complete-board* (river) subgames — the full
//! 1326×1326 range-vs-range case — with exact showdown and fold terminals, and
//! *turn* subgames with the river depth-cut: any node that reaches the undealt
//! river (the turn betting closing, or a turn all-in) is a leaf whose
//! check-down showdown is averaged over the 44 live river runouts
//! (`board_runout_cfvs`).  That average reproduces the explicit oracle's
//! `CheckdownLeafEval` value exactly, so the same exploitability cross-check
//! validates turn and flop resolves.  Depth-limit leaves with `K > 1`
//! continuations are supported via the continuation-choice node (see
//! `build.rs`).

mod build;
mod keys;
mod node;
mod solve;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Mutex;

use poker_core::action::Action;
use poker_core::state::{GameState, NO_CARD};

use crate::abstraction::features::{combo_cards, PreparedRunout, PreparedShowdown};
use crate::resolving::belief_state::{BeliefState, NUM_COMBOS};

use keys::MARKER_GADGET;
use node::{NodeKind, NodeStore};

pub use keys::subgame_info_key;
pub(crate) use node::valid_reach;

/// A solved vectorized subgame (mirrors [`Resolved`](crate::validation::resolving::subgame::Resolved)).
pub struct VectorResolved {
    /// Average strategy keyed by the explicit `Subgame::info_key` (hand + history)
    /// so it validates against the explicit-deal oracle.
    pub strategy: HashMap<u64, Vec<f64>>,
    /// Information sets emitted (hand × public decision node, nonzero reach).
    pub info_sets: usize,
    /// Public decision nodes (the betting tree size — *independent* of range
    /// breadth, the whole point of the vectorized form).
    pub public_nodes: usize,
}

/// How a vectorized resolve shapes its public tree and evaluates its leaves.
///
/// The [`Default`] is the unbounded, exact, single-continuation solve the
/// oracle gates check against; play-time resolving sets a cap and, on the
/// turn and flop, continuations and a runout sample.
#[derive(Clone, Debug)]
pub struct ResolveConfig {
    /// Maximum raises in the subgame (`u32::MAX` = the engine's unbounded
    /// re-raising).  Past the cap voluntary aggression (raise / voluntary
    /// all-in) is pruned — a forced all-in call always stays.  (The blueprint's
    /// own cap keeps the all-in; see `build::capped_legal` for why this one
    /// need not.)
    /// Deep-stacked resolving needs a finite cap: the unbounded re-raise chain
    /// makes the public tree explode.
    pub raise_cap: u32,
    /// Rest-of-hand pot scales for a **multi-valued depth-limit leaf** (finding
    /// #1): at each turn/flop depth cut the opponent picks among these
    /// continuations, so the resolve is robust to the opponent adapting past
    /// the leaf rather than overfitting one check-down.  The first entry should
    /// be `0.0` (the normal check-down); `[0.0]` alone builds no chooser nodes.
    pub continuations: Vec<f64>,
    /// **Full-river turn resolve** (turn roots only): a turn street close deals
    /// the river as an explicit `NodeKind::Chance` and solves the real river
    /// betting below it — exact to showdown, no leaf model on that boundary —
    /// instead of cutting with a check-down / continuation leaf.  ~48× the tree
    /// of a leaf-cut turn resolve; budget iterations accordingly.  All-in
    /// run-outs stay exact check-downs, and a flop root still cuts at the turn
    /// reveal with the `continuations` leaf.
    pub full_river: bool,
    /// Evaluate only this many of the depth-cut leaves' board completions per
    /// training iteration, instead of all of them (`0` = exact, the default).
    ///
    /// This is the lever that makes turn and flop re-solving affordable live.
    /// A flop leaf enumerates C(49,2)=1176 turn+river completions and a turn
    /// leaf 48, against ONE for a river leaf — which is the entire reason a
    /// flop resolve costs ~350× a river resolve per iteration despite building
    /// an identically sized tree. Sampling cuts that factor directly.
    ///
    /// It costs accuracy per iteration and **not** accuracy in the emitted
    /// strategy: total leaf work is `iters × sample`, so the averaged strategy
    /// integrates over far more completions than exist, while each individual
    /// iteration sees a noisier estimate. `PreparedRunout::evaluate_sampled`
    /// carries the full argument, including why the schedule is systematic
    /// rather than random (determinism, and even coverage).
    ///
    /// CFV extraction stays exact regardless — it runs once per resolve, where
    /// the exact sweep is affordable, and its output is the safety guarantee
    /// the next continual resolve is constrained by.
    pub runout_sample: usize,
    /// For a solve rooted at the opponent's decision
    /// ([`VectorCfr::after_opponent`]): the least probability with which each
    /// opponent hand is taken to have played the action it did play.  An
    /// action the solve would never have used otherwise leads to a node nobody
    /// reaches, where our strategy is whatever CFR left there.
    pub observed_floor: f64,
    /// With a gadget: the least probability with which each opponent hand is
    /// taken to play the subgame rather than bank its guarantee.  Where the
    /// guarantee is generous every hand banks it, nothing is left to train our
    /// strategy against, and it stays arbitrary — safe on paper, but giving
    /// away the whole guarantee.  The floor keeps it a good answer to the
    /// range as well.
    pub follow_floor: f64,
}

impl Default for ResolveConfig {
    fn default() -> Self {
        Self { raise_cap: u32::MAX, continuations: vec![0.0], full_river: false, runout_sample: 0, observed_floor: 0.0, follow_floor: 0.0 }
    }
}

impl ResolveConfig {
    /// The default with the subgame's aggression bounded at `raise_cap` raises.
    pub fn capped(raise_cap: u32) -> Self {
        Self { raise_cap, ..Self::default() }
    }
}


/// The vectorized public-tree solver.
pub struct VectorCfr {
    kinds: Vec<NodeKind>,
    /// Per-decision-node regret/strategy blocks.  Each is written by exactly
    /// ONE node, so the locks are permanently uncontended — they exist to let
    /// the traversal hand disjoint stores to concurrent subtree tasks without
    /// `unsafe` or index rebasing, not to arbitrate real contention.
    stores: Vec<Mutex<NodeStore>>,
    root: usize,
    reach0: [f64; NUM_COMBOS],
    reach1: [f64; NUM_COMBOS],
    board: [u8; 5],
    /// Pre-sorted river runouts for a turn resolve (`None` for a complete-board
    /// river resolve, which has no `RunoutShowdown` leaves).  Built once and
    /// shared across every iteration and every turn leaf.
    runout: Option<PreparedRunout>,
    /// Runout completions evaluated per training iteration at each depth-cut
    /// leaf, or `0` for the exact sweep (the default).  See
    /// [`ResolveConfig::runout_sample`].
    runout_sample: usize,
    /// Pre-sorted complete boards for `Showdown` leaves: one entry for a river
    /// resolve, one per live river card for a full-river turn resolve.  Built
    /// once at construction so no iteration ever re-sorts a board.
    prepared: Vec<PreparedShowdown>,
    /// Solve the river betting exactly inside a turn resolve (a `Chance` node
    /// per street close) instead of cutting at the reveal with a check-down /
    /// continuation leaf.  Only affects turn roots; a flop root still cuts at
    /// the turn reveal, and all-in run-outs stay exact check-downs either way.
    full_river: bool,
    /// `combo_cards(h)` for every `h` — the chance-mask hot path decodes each
    /// combo per branch per iteration, so it is precomputed once.
    cards: Vec<[u8; 2]>,
    big_blind: f64,
    /// Maximum raises in the subgame (`u32::MAX` = the engine's unbounded
    /// re-raising).  Deep-stacked resolving needs a finite cap for the same
    /// reason the blueprint does: geometric raise chains blow the tree up.
    raise_cap: u32,
    /// Rest-of-hand pot scales for the depth-limit continuation choice (finding
    /// #1); `[0.0]` (length 1) is the plain single check-down (no chooser node).
    /// `scales[0]` should be `0.0` (the normal continuation).  Mirrors
    /// [`MultiContinuationLeaf`](crate::validation::resolving::leaf_eval).
    scales: Vec<f64>,
    /// The fixed continuation chooser — the opponent of the resolve-root actor,
    /// whose post-leaf adaptation the resolve must be robust to (only used when
    /// `scales.len() > 1`).
    chooser: usize,
    /// Our decision: `inner_root` itself, or the child the opponent's observed
    /// action leads to ([`after_opponent`](Self::after_opponent)).
    decision: usize,
    /// The action path from the root to `decision`: empty, or that one action.
    decision_path: Vec<u8>,
    /// The menu at `decision`.
    decision_actions: Vec<Action>,
    /// The opponent's action at the root, when the root is its decision.
    observed: Option<Action>,
    observed_floor: f64,
    follow_floor: f64,
    /// The betting-tree root *before* any gadget wrap (`== root` without one);
    /// CFV extraction always evaluates from here.
    inner_root: usize,
    /// Carried opponent CFVs (bb, per opponent hand in `features::combo_index`
    /// order) when this is a gadget-constrained continual resolve.
    carried: Option<Box<[f64; NUM_COMBOS]>>,
    /// Recycled per-hand traversal buffers — see [`solve::Scratch`].  Held on
    /// the solver (not per `run` call) so the pool stays warm across iterations.
    scratch: solve::Scratch,
    t: u64,
}

impl VectorCfr {

    /// Build the public tree rooted at `root` (a river, turn *or* flop public
    /// state) over the two belief ranges, shaped by `cfg`.  Solved with CFR⁺
    /// (RM⁺ + linear averaging).
    pub fn new(root: &GameState, beliefs: &[BeliefState], cfg: &ResolveConfig) -> Self {
        Self::rooted(root, beliefs, cfg, None)
    }

    /// A solve for our decision **after** the opponent's action `observed`,
    /// rooted at the opponent's decision `root`.  `beliefs` are the ranges
    /// *before* that action.
    ///
    /// Rooted at our own decision instead, the solve needs the opponent's
    /// range after the action, and the only source for it is a model of how
    /// the opponent acts — the blueprint.  Where that model is off, the solve
    /// exploits a mistake the opponent does not make.  Here the solve works out
    /// for itself which hands take the action (Pluribus roots at the start of
    /// the betting round for the same reason).  `observed` joins the root menu
    /// at its exact size.
    pub fn after_opponent(root: &GameState, beliefs: &[BeliefState], cfg: &ResolveConfig, observed: Action) -> Self {
        Self::rooted(root, beliefs, cfg, Some(observed))
    }

    fn rooted(root: &GameState, beliefs: &[BeliefState], cfg: &ResolveConfig, observed: Option<Action>) -> Self {
        assert_eq!(beliefs.len(), 2, "heads-up vectorized resolving needs two ranges");
        let ResolveConfig { raise_cap, continuations, full_river, runout_sample, observed_floor, follow_floor } = cfg.clone();
        assert!(!continuations.is_empty(), "need at least one continuation");
        let board = root.board;
        // The opponent of the player this solve is for: it acts at the root only
        // when we solve from its observed action.
        let chooser = if observed.is_some() { root.current_player() } else { 1 - root.current_player() };
        let big_blind = root.big_blind as f64;

        // Initial reaches = belief marginals with board cards removed (the
        // explicit deal enumeration drops board-conflicting hands the same way).
        let mut board_mask = 0u64;
        for &c in &board {
            if c != NO_CARD {
                board_mask |= 1 << c;
            }
        }
        // Reach in features ordering: slot `features::combo_index(a,b)` holds the
        // belief probability for cards (a,b), looked up via `BeliefState::prob`
        // (which uses its own ordering internally).
        let seed = |b: &BeliefState| {
            let mut r = [0.0; NUM_COMBOS];
            for (i, slot) in r.iter_mut().enumerate() {
                let [a, c] = combo_cards(i);
                if board_mask & (1 << a) == 0 && board_mask & (1 << c) == 0 {
                    *slot = b.prob(a, c);
                }
            }
            r
        };
        let reach0 = seed(&beliefs[0]);
        let reach1 = seed(&beliefs[1]);

        // A turn root (river slot undealt) needs the runout table for its leaves;
        // a complete-board river root has none.
        let runout = board.contains(&NO_CARD).then(|| PreparedRunout::new(board));

        let mut me = Self {
            kinds: Vec::new(),
            stores: Vec::new(),
            root: 0,
            reach0,
            reach1,
            board,
            runout,
            runout_sample,
            prepared: Vec::new(),
            full_river,
            cards: (0..NUM_COMBOS).map(combo_cards).collect(),
            big_blind,
            raise_cap,
            scales: continuations,
            chooser,
            decision: 0,
            decision_path: Vec::new(),
            decision_actions: Vec::new(),
            observed,
            observed_floor,
            follow_floor,
            inner_root: 0,
            carried: None,
            scratch: solve::Scratch::default(),
            t: 0,
        };
        // A complete-board root shares one prepared showdown; incomplete roots
        // get one per dealt river card (full-river mode) or none (leaf cuts).
        let root_prep = if board.contains(&NO_CARD) {
            usize::MAX
        } else {
            me.prepared.push(PreparedShowdown::new(board));
            0
        };
        me.root = me.build(root.clone(), Vec::new(), 0, root_prep);
        me.inner_root = me.root;
        me.decision = me.root;
        me.decision_actions = me.menu(root, 0, &[]);
        if let Some(observed) = observed {
            let i = me.decision_actions.iter().position(|&a| a == observed).expect("the observed action is in the root menu");
            let NodeKind::Decision { children, .. } = &me.kinds[me.root] else {
                panic!("the observed action needs a decision to be taken at");
            };
            me.decision = children[i];
            me.decision_path = vec![i as u8];
            let mut next = root.clone();
            next.apply_action(observed);
            let raises = (next.current_bet > root.current_bet) as u32;
            me.decision_actions = me.menu(&next, raises, &me.decision_path);
        }
        me
    }

    /// The menu at our decision, aligned with the strategies emitted under
    /// [`decision_path`](Self::decision_path).
    pub fn decision_actions(&self) -> &[Action] {
        &self.decision_actions
    }

    /// The action path from the root to our decision — the history half of its
    /// [`subgame_info_key`].
    pub fn decision_path(&self) -> &[u8] {
        &self.decision_path
    }

    /// Constrain this resolve with the opponent's **carried counterfactual
    /// values** (continual re-solving): the root is wrapped in the re-solving
    /// gadget, a per-hand Follow/Terminate choice for the opponent whose
    /// Terminate banks `cfvs[hand]` (bb).  The solved strategy is then *safe*:
    /// the opponent's best response cannot exceed its carried guarantee, no
    /// matter that our strategy was recomputed since.  Extract fresh values
    /// after solving with [`opponent_cfvs`](Self::opponent_cfvs).
    pub fn with_opponent_gadget(mut self, cfvs: [f64; NUM_COMBOS]) -> Self {
        assert!(self.carried.is_none(), "gadget already applied");
        let term = self.kinds.len();
        self.kinds.push(NodeKind::CfvTerminal);
        let store = self.stores.len();
        self.stores.push(Mutex::new(NodeStore::new(2)));
        let id = self.kinds.len();
        self.kinds.push(NodeKind::Decision {
            player: self.chooser,
            store,
            // Action 0 = Terminate (bank the carry), action 1 = Follow.
            children: vec![term, self.root],
            board: self.board,
            history: Vec::new(),
            marker: MARKER_GADGET,
        });
        self.root = id;
        self.carried = Some(Box::new(cfvs));
        self
    }
}

/// Convenience: build, run, and emit in one call (mirrors `SubgameSolver::solve_for_iters`).
pub fn solve_vectorized(
    root: &GameState,
    beliefs: &[BeliefState],
    cfg: &ResolveConfig,
    iters: u64,
) -> VectorResolved {
    let mut solver = VectorCfr::new(root, beliefs, cfg);
    solver.run(iters);
    solver.into_resolved()
}
