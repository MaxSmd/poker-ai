//! The blueprint continuation strategies played beyond a depth-limit leaf —
//! the method of Modicum (Brown, Sandholm & Amos, *Depth-Limited Solving for
//! Imperfect-Information Games*, 2018) and Pluribus (2019).
//!
//! Valuing a leaf with a fixed stand-in lets a player exploit the search by
//! changing style after it: the resolver's leaf model, where the opponent
//! picks the pot size per hand, folded 81% to a turn lead where Slumbot
//! folds 43%.  Here the rest of the hand is **played by the blueprint**, and
//! at each leaf both players choose among [`CONTINUATIONS`] versions of it.

use poker_core::action::Action;

use crate::play::policy::CompactPolicy;

/// Continuation strategies offered at a leaf: the blueprint, then the
/// blueprint biased toward folding, toward checking/calling, and toward
/// betting/raising (Pluribus's four).
pub const CONTINUATIONS: usize = 4;

/// Where the leaf walks read the blueprint.  [`CompactPolicy`] in play; tests
/// supply fixed strategies.
pub trait ContinuationPolicy: Sync {
    /// The strategy at info set `key` over `actions`.
    fn probs(&self, key: u64, actions: &[Action]) -> Vec<f64>;

    /// [`probs`](Self::probs) written into `out` (`actions.len()` long).
    fn probs_into(&self, key: u64, actions: &[Action], out: &mut [f64]) {
        out.copy_from_slice(&self.probs(key, actions));
    }
}

impl ContinuationPolicy for CompactPolicy {
    fn probs(&self, key: u64, actions: &[Action]) -> Vec<f64> {
        // `get`, not `probs_or_uniform`: rollouts reach rare lines by design,
        // and must not drag down the hit rate that diagnoses the live bot.
        match self.get(key) {
            Some(p) if p.len() == actions.len() => p,
            _ => vec![1.0 / actions.len() as f64; actions.len()],
        }
    }

    fn probs_into(&self, key: u64, actions: &[Action], out: &mut [f64]) {
        if !self.get_into(key, out) {
            out.fill(1.0 / actions.len() as f64);
        }
    }
}

/// Bias `probs` (over `actions`) toward continuation `c`'s style: `0` leaves
/// the blueprint as is; `1` folds, `2` checks/calls and `3` bets/raises
/// `factor` times more often, renormalized.  A style with no matching legal
/// action leaves the distribution unchanged.
pub(super) fn bias(probs: &mut [f64], actions: &[Action], c: u8, factor: f64) {
    if c == 0 {
        return;
    }
    for (p, a) in probs.iter_mut().zip(actions) {
        let favoured = match c {
            1 => matches!(a, Action::Fold),
            2 => matches!(a, Action::Check | Action::Call),
            _ => matches!(a, Action::Raise(_) | Action::AllIn),
        };
        if favoured {
            *p *= factor;
        }
    }
    let total: f64 = probs.iter().sum();
    if total > 0.0 {
        for p in probs.iter_mut() {
            *p /= total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_scales_the_favoured_actions_and_renormalizes() {
        let acts = [Action::Fold, Action::Call, Action::Raise(10)];
        let mut p = vec![1.0 / 3.0; 3];
        bias(&mut p, &acts, 1, 5.0);
        assert!((p[0] - 5.0 / 7.0).abs() < 1e-12 && (p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let mut p = vec![0.5, 0.5, 0.0];
        bias(&mut p, &acts, 3, 5.0);
        assert_eq!(p, vec![0.5, 0.5, 0.0], "a never-taken action stays at zero");
        let mut p = vec![0.2, 0.3, 0.5];
        bias(&mut p, &acts, 0, 5.0);
        assert_eq!(p, vec![0.2, 0.3, 0.5], "continuation 0 is the blueprint");
    }
}
