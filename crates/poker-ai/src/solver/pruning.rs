//! Regret-Based Pruning (RBP) — Brown & Sandholm, NIPS 2015.
//!
//! An action whose cumulative regret has been deeply negative for a long time
//! keeps probability zero, so traversing its subtree is wasted work.  RBP stops
//! traversing such branches.  Two parameters:
//!
//! * **θ (`theta`)** — an action counts as below threshold when its cumulative
//!   regret is `< θ` (negative; more negative prunes less).
//! * **K (`k`)** — it is pruned only after `k` *consecutive* iterations below θ,
//!   so a single noisy dip does not freeze a branch.
//!
//! Pruning starts after `start_fraction` of training, once regrets have settled.
//!
//! ## When RBP can fire at all
//!
//! **Only where negative regret builds up**: vanilla CFR, and DCFR with `β > 0`.
//! At `β = 0` ([`Discount::RECOMMENDED`](crate::solver::dcfr::Discount::RECOMMENDED))
//! it is halved every iteration and never reaches a useful θ, so RBP does
//! nothing (`examples/bench_rbp.rs`).  Enabling it there is correct but useless;
//! callers should check
//! [`Variant::accumulates_negative_regret`](crate::solver::variant::Variant::accumulates_negative_regret).
//!
//! ## Periodic full traversal
//!
//! A frozen branch stops updating its baseline and its optimistic correction, so
//! both go stale.  Every `refresh_interval` iterations a full traversal
//! refreshes them and lets a branch whose regret has recovered rejoin.  The
//! solver owns that schedule; this module owns the per-action predicate.

/// Tunable RBP parameters.  Defaults are a reasonable Leduc starting point;
/// sweep θ/K for sensitivity before committing them at scale.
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
/// in the form Pluribus used, with nothing stored per action.  On
/// [`Self::SKIP_SHARE`] of the iterations the traverser skips an action whose
/// regret is below `-threshold`; the rest are full traversals, so a skipped
/// action can come back.
///
/// Never skipped: an action regret matching would play, and one that ends the
/// hand, whose value costs nothing to look up.
///
/// Off by default: on small games it did not pay (`docs/measurements.md`).  Like
/// the streak-based form it needs `β > 0`: see "When RBP can fire at all".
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
