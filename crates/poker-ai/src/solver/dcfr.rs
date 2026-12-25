//! Discounted CFR (DCFR) discount schedule — Brown & Sandholm, AAAI 2019.
//!
//! The full three-parameter form, by default `(α, β, γ) = (1.5, 0, 2)`:
//!
//! * `α` discounts accumulated **positive** regret, damping early noise.
//! * `β` discounts accumulated **negative** regret (`β = 0` halves it every
//!   iteration), so actions that early noise made look bad recover quickly.
//! * `γ` weights the **strategy sum** toward later iterations, which matters
//!   most for the blueprint: the average is what gets deployed.
//!
//! On iteration `t` (1-indexed) the running regret is multiplied by
//! `t^x / (t^x + 1)` before the new regret is added, and the strategy
//! contribution carries weight `∝ t^γ`.

/// DCFR discount parameters.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Discount {
    pub alpha: f64,
    pub beta: f64,
    pub gamma: f64,
}

impl Discount {
    /// The recommended `(α, β, γ) = (1.5, 0, 2)`.
    pub const RECOMMENDED: Discount = Discount { alpha: 1.5, beta: 0.0, gamma: 2.0 };

    /// Linear CFR (Brown & Sandholm 2019): `(α, β, γ) = (1, 1, 1)` — iteration
    /// `t` weighted by `t` everywhere.  Converges somewhat slower than
    /// [`RECOMMENDED`](Self::RECOMMENDED) per iteration, but regret magnitudes
    /// **grow** with `t` instead of staying bounded (β=1 discounts negatives the
    /// same way as positives), which is the regime where low-precision integer
    /// regret storage works ([`LeanTable`](crate::solver::lean_table::LeanTable)
    /// — and the reason Pluribus stored its blueprint as ints).  The bounded
    /// regrets of `RECOMMENDED` + quantized storage was tried and measurably
    /// broke convergence (see the note atop `regret_table.rs`).
    pub const LINEAR: Discount = Discount { alpha: 1.0, beta: 1.0, gamma: 1.0 };

    /// Multiplicative factor applied to accumulated **positive** regret at the
    /// start of iteration `t`.
    pub fn positive_factor(&self, t: u64) -> f64 {
        let x = (t as f64).powf(self.alpha);
        x / (x + 1.0)
    }

    /// Multiplicative factor applied to accumulated **negative** regret at the
    /// start of iteration `t`.  With `β = 0` this is the constant `0.5`.
    pub fn negative_factor(&self, t: u64) -> f64 {
        let x = (t as f64).powf(self.beta);
        x / (x + 1.0)
    }

    /// Weight applied to this iteration's contribution to the strategy sum.
    pub fn strategy_weight(&self, t: u64) -> f64 {
        (t as f64).powf(self.gamma)
    }
}

/// An average strategy kept **beside** the schedule's own one: iteration `t`
/// weighs `t^gamma`, and nothing up to and including iteration `from` counts.
///
/// The average never feeds back into training, so one run can accumulate
/// several and compare them on the same trajectories.  Why that is worth
/// doing: the sampled trainers discount a regret only when its info set is
/// visited, so a rarely visited one forgets almost nothing, and which average
/// suits it is not the one that suits a busy one (`bench_discount averages`).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Averaging {
    pub gamma: f64,
    pub from: u64,
}

impl Averaging {
    /// Weight of iteration `t`'s strategy in this average.
    pub fn weight(&self, t: u64) -> f64 {
        if t <= self.from {
            0.0
        } else {
            (t as f64).powf(self.gamma)
        }
    }
}

/// Parsed from `"γ"` or `"γ@FROM"`: `"1"` is the linear average, `"0@1000"` the
/// plain mean of everything after iteration 1000.
impl std::str::FromStr for Averaging {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("average {s:?}: give γ or γ@FROM, e.g. 1 or 0@1000000000");
        let (gamma, from) = s.split_once('@').unwrap_or((s, "0"));
        let gamma: f64 = gamma.trim().parse().map_err(|_| bad())?;
        let from: u64 = from.trim().parse().map_err(|_| bad())?;
        if !gamma.is_finite() || gamma < 0.0 {
            return Err(bad());
        }
        Ok(Averaging { gamma, from })
    }
}

impl std::fmt::Display for Averaging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.from {
            0 => write!(f, "{}", self.gamma),
            from => write!(f, "{}@{from}", self.gamma),
        }
    }
}

/// Parsed from `"α,β,γ"`, e.g. `"1.5,0.5,2"` (the trainer's `--discount`).
impl std::str::FromStr for Discount {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let parts: Vec<f64> = s
            .split(',')
            .map(|p| p.trim().parse::<f64>().map_err(|_| format!("bad number {p:?} in {s:?}")))
            .collect::<Result<_, _>>()?;
        match parts[..] {
            [alpha, beta, gamma] if parts.iter().all(|x| x.is_finite() && *x >= 0.0) => {
                Ok(Discount { alpha, beta, gamma })
            }
            _ => Err(format!("discount {s:?}: give three non-negative numbers α,β,γ")),
        }
    }
}

impl std::fmt::Display for Discount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{},{},{}", self.alpha, self.beta, self.gamma)
    }
}

#[cfg(test)]
mod parse_tests {
    use super::{Averaging, Discount};

    #[test]
    fn averaging_parses_and_weighs() {
        let late: Averaging = "0@1000".parse().unwrap();
        assert_eq!((late.weight(1000), late.weight(1001)), (0.0, 1.0));
        assert_eq!(late.to_string(), "0@1000");
        let linear: Averaging = "1".parse().unwrap();
        assert_eq!((linear.weight(1), linear.weight(7)), (1.0, 7.0));
        assert_eq!(linear.to_string(), "1");
        for bad in ["", "x", "-1", "1@", "0@-5", "0@1e9"] {
            assert!(bad.parse::<Averaging>().is_err(), "{bad} should not parse");
        }
    }

    #[test]
    fn discount_parses_three_numbers_and_prints_back() {
        let d: Discount = "1.5,0.5,2".parse().unwrap();
        assert_eq!((d.alpha, d.beta, d.gamma), (1.5, 0.5, 2.0));
        assert_eq!(d.to_string(), "1.5,0.5,2");
        assert_eq!(Discount::RECOMMENDED.to_string(), "1.5,0,2");
        for bad in ["1.5,0.5", "1.5,x,2", "1.5,-1,2", "1,2,3,4"] {
            assert!(bad.parse::<Discount>().is_err(), "{bad} should not parse");
        }
    }
}
