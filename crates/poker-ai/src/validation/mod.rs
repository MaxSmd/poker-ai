//! Oracles: code that exists **only to check the production code**.
//!
//! Nothing here ships: no path reachable from the `train`, `cluster` or `play`
//! binaries links a symbol from this module.  The two halves of the crate have
//! opposite goals:
//!
//! * **Production** is written for scale: flat storage, quantized tables, sampled
//!   traversals, vectorized public trees, lock-free threading.
//! * **Validation** is written for *obviousness*: full-tree traversal, `HashMap`
//!   storage, per-deal enumeration, exact best response — on games small enough
//!   to solve exactly.
//!
//! Each production optimization is admitted only once it reproduces its slow
//! twin's answer:
//!
//! | Production | is checked against |
//! |---|---|
//! | [`crate::solver::mccfr`] (sampled, SoA, atomic) | [`solver::full_cfr::Cfr`] on [`games::kuhn`] / [`games::leduc`], scored by [`solver::best_response::exploitability`] |
//! | [`crate::resolving::vector_cfr`] (vectorized public tree) | [`resolving::subgame::Subgame`] (explicit per-deal) |
//! | [`crate::games::blueprint`] mechanics | [`games::nlhe`] (curated-deal bridge) |
//!
//! **If you are optimizing something in this module, stop.**  Slowness here is
//! what makes the answer trustworthy.
//!
//! Everything here depends on production code and never the reverse: production
//! modules reference this one only from `#[cfg(test)]` blocks and doc links.

pub mod games;
pub mod resolving;
pub mod solver;
