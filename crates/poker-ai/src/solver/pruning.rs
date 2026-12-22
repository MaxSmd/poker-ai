//! Regret-Based Pruning (RBP) — Brown & Sandholm, NIPS 2015.
//!
//! In CFR most of the tree is, late in training, provably suboptimal: an action
//! whose cumulative regret has been deeply negative for a long stretch will keep
//! its regret-matching probability pinned at zero, so traversing its subtree
//! contributes nothing but compute.  RBP **stops traversing** such branches and
//! spends the saved iterations on the parts of the tree that still matter.
//!
//! The policy is governed by two parameters kept configurable so they can be
//! swept on Leduc:
//!
//! * **θ (`theta`)** — the regret threshold.  An action counts as "below
//!   threshold" on an iteration when its cumulative regret is `< θ` (θ is
//!   negative).  A more negative θ prunes more conservatively.
//! * **K (`k`)** — an action is pruned only after it has been below θ for `k`
//!   *consecutive* iterations, so a single noisy dip does not freeze a branch.
//!
//! Pruning is enabled only after `start_fraction` of training (the first 20%),
//! giving regrets time to settle before any branch is frozen.
//!
//! ## When RBP can fire at all
//!
//! **RBP does nothing under the default discount schedule, and that is a
//! property of the regime, not of (θ, K).**  DCFR scales accumulated negative
//! regret by `β/(β+1)` every iteration, so at `β = 0`
//! ([`Discount::RECOMMENDED`](crate::solver::dcfr::Discount::RECOMMENDED)) it is
//! halved each iteration and stays pinned near zero — it never reaches a θ deep
//! enough to prune safely.  `examples/bench_rbp.rs` measures this on Leduc and
//! reports "INERT — pruning never fired" for every swept `(θ, K)` under that
//! schedule.
//!
//! The production retrain (`scripts/retrain.sh`) now runs `β = 0.5`, where
//! negative regret does build up; [`SampledPruning`] is the form of pruning
//! the atomic trainer has for it (`train blueprint --prune=BB`, off by
//! default).
//!
//! //! So RBP is kept, not deleted, but it is **gated to the regimes where it
//! fires**: vanilla CFR and DCFR with `β > 0` (e.g. Linear CFR), which
//! [`Variant::accumulates_negative_regret`](crate::solver::variant::Variant::accumulates_negative_regret)
//! answers.  Enabling it elsewhere is not an error — the solver stays correct —
//! but it buys nothing, so callers should check the predicate rather than pay
//! for a flag that silently does nothing.  Its accumulators are allocated only
//! when pruning is on, so an unused RBP now costs no memory either.
//!
//! ## Interaction safeguards
//!
//! Pruning interacts with both optimistic updates and the VR-MCCFR baseline: a
//! frozen branch stops receiving the optimistic correction *and* stops updating
//! its baseline, so when it is re-expanded its control variate is stale.  The
//! safeguard is a **periodic full (unpruned) traversal** every `refresh_interval`
//! iterations that re-touches every branch — refreshing baselines and letting a
//! branch whose regret has recovered above θ reset its counter and rejoin play.
//! The solver owns that schedule; this module owns the per-action predicate.

/// Tunable RBP parameters.  Defaults are a reasonable Leduc starting point; the
/// plan asks for a θ/K sensitivity sweep before committing them at scale.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct PruningConfig {
    /// Regret threshold below which an action counts as a pruning candidate.
    pub theta: f64,
    /// Consecutive below-θ iterations required before an action is pruned.
    pub k: u32,
    /// Fraction of the iteration budget to train before pruning turns on.
    pub start_fraction: f64,
    /// Do a full unpruned traversal every this many iterations (baseline refresh
    /// + re-expansion check).  `0` disables the refresh.
    pub refresh_interval: u64,
}

impl Default for PruningConfig {
    fn default() -> Self {
        Self { theta: -300.0, k: 10, start_fraction: 0.2, refresh_interval: 1_000 }
    }
}

impl PruningConfig {
    /// Whether a cumulative regret value counts as below the pruning threshold
    /// this iteration.
    #[inline]
    pub fn below_threshold(&self, regret: f64) -> bool {
        regret < self.theta
    }

    /// Whether an action with this consecutive-below-θ streak should be pruned
    /// (skipped) on the current traversal.
    #[inline]
    pub fn should_prune(&self, consecutive_below: u32) -> bool {
        consecutive_below >= self.k
    }

    /// Whether `iteration` is a scheduled full-refresh iteration (no pruning, so
    /// every branch is re-touched).  Always true on iteration 0 of a cycle.
    #[inline]
    pub fn is_refresh_iteration(&self, iteration: u64) -> bool {
        self.refresh_interval != 0 && iteration.is_multiple_of(self.refresh_interval)
    }
}

/// Pruning for the lock-free trainer
/// ([`SoaMccfr::train_atomic`](crate::solver::mccfr::SoaMccfr::train_atomic)),
/// in the form Pluribus used: nothing is stored per action, so it costs no
/// memory.  On [`Self::SKIP_SHARE`] of the iterations the traverser skips an
/// action whose regret is below `-threshold`; the rest are full traversals, so
/// a skipped action keeps being re-examined and can come back.
///
/// Two actions are never skipped: one that regret matching would play (which
/// includes every action when none has positive regret), and one that ends the
/// hand, whose value costs nothing to look up.
///
/// Off by default, because on games small enough to score exactly it did not
/// pay.  Equal iterations, `β = 0.5`, mean of 6 seeds
/// (`examples/bench_discount.rs`, mode `prune`):
///
/// ```text
///   threshold    Leduc             NLHE 4 bb         NLHE 12 bb
///   none         100%  .0236       100%  .0182       100%  .0047
///   3000         100%  .0243       100%  .0182       100%  .0078
///   1000          97%  .0229       100%  .0182        89%  .0068
///    300          87%  .0365        97%  .0189        58%  .0363
/// ```
///
/// (share of nodes visited, exploitability in chips / bb).  The 200 bb
/// blueprint has far more hopeless branches and is unmeasured.
///
/// Like the streak-based form above it needs a discount schedule with
/// `β > 0`: see "When RBP can fire at all".
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampledPruning {
    /// How far below zero, in the game's payoff unit (big blinds for the
    /// blueprint), a regret must be.  Too small a value prunes actions that
    /// belong in a mixed strategy.
    pub threshold: f64,
    /// The first iteration that may prune: early regrets are noise.
    pub start: u64,
}

impl SampledPruning {
    /// Share of iterations that prune (Pluribus: 95%).
    pub const SKIP_SHARE: f64 = 0.95;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threshold_and_streak_predicates() {
        let cfg = PruningConfig { theta: -100.0, k: 5, start_fraction: 0.2, refresh_interval: 0 };
        assert!(cfg.below_threshold(-150.0));
        assert!(!cfg.below_threshold(-50.0));
        assert!(!cfg.should_prune(4), "below the streak requirement");
        assert!(cfg.should_prune(5), "meets the streak requirement");
        assert!(cfg.should_prune(20));
    }

    #[test]
    fn refresh_schedule() {
        let cfg = PruningConfig { theta: -100.0, k: 5, start_fraction: 0.2, refresh_interval: 100 };
        assert!(cfg.is_refresh_iteration(200));
        assert!(!cfg.is_refresh_iteration(150));

        let never = PruningConfig { refresh_interval: 0, ..cfg };
        assert!(!never.is_refresh_iteration(100), "refresh disabled");
    }
}
