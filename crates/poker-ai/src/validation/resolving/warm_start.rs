//! Warm-starting subgame solvers from blueprint values.
//!
//! Seeds the solver's regrets so its *first iterate* reproduces the blueprint
//! instead of a uniform strategy, which reaches a target exploitability in fewer
//! iterations.
//!
//! CFR⁺ plays `σ(a) ∝ [Z(a)]⁺`, so to open with a blueprint `π` we seed
//!
//! ```text
//!   Z(a) = π(a) · scale          (all non-negative ⇒ σ(a) = π(a))
//! ```
//!
//! `scale` is the *confidence* in the blueprint: the larger it is, the more
//! iterations it takes to move off it.  A value on the order of the per-iteration
//! counterfactual reach (here ~1) is a reasonable default.
//!
//! The blueprint must use the *same* `info_key`s as the subgame;
//! [`crate::validation::solver::predictive::PredictiveSolver::warm_start`]
//! ignores any key whose action count disagrees.

use std::collections::HashMap;

/// A reasonable default blueprint confidence (see module docs): enough prior
/// regret to set the opening strategy, small enough to be overruled quickly.
pub const DEFAULT_SCALE: f64 = 1.0;

/// Convert a blueprint strategy (`info_key → action probabilities`) into
/// warm-start regrets for a predictive subgame solver: `Z(a) = π(a) · scale`.
///
/// Pass the result to
/// [`PredictiveSolver::warm_start`](crate::validation::solver::predictive::PredictiveSolver::warm_start)
/// before training.
pub fn warm_start_regrets(
    blueprint: &HashMap<u64, Vec<f64>>,
    scale: f64,
) -> HashMap<u64, Vec<f64>> {
    blueprint
        .iter()
        .map(|(&key, probs)| {
            let seed = probs.iter().map(|&p| p.max(0.0) * scale).collect();
            (key, seed)
        })
        .collect()
}

/// Convenience: same as [`warm_start_regrets`] but reads an `f32` blueprint
/// table (the on-disk blueprint format) directly.
pub fn warm_start_regrets_f32(
    blueprint: &HashMap<u64, Vec<f32>>,
    scale: f64,
) -> HashMap<u64, Vec<f64>> {
    blueprint
        .iter()
        .map(|(&key, probs)| {
            let seed = probs.iter().map(|&p| (p.max(0.0) as f64) * scale).collect();
            (key, seed)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_reproduces_the_blueprint_as_the_opening_strategy() {
        // Seeding Z = π·scale (all ≥ 0) means σ ∝ [Z]⁺ = π exactly.
        let mut blueprint = HashMap::new();
        blueprint.insert(7u64, vec![0.25, 0.75]);
        let seed = warm_start_regrets(&blueprint, 4.0);
        let z = &seed[&7];
        assert_eq!(z, &vec![1.0, 3.0]);
        // Regret matching over [1, 3] gives [0.25, 0.75] — the blueprint.
        let total: f64 = z.iter().sum();
        let sigma: Vec<f64> = z.iter().map(|&r| r / total).collect();
        assert!((sigma[0] - 0.25).abs() < 1e-12 && (sigma[1] - 0.75).abs() < 1e-12);
    }

    #[test]
    fn f32_table_seeds_identically() {
        let mut bp32 = HashMap::new();
        bp32.insert(1u64, vec![0.5f32, 0.5]);
        let seed = warm_start_regrets_f32(&bp32, DEFAULT_SCALE);
        assert_eq!(seed[&1], vec![0.5, 0.5]);
    }
}
