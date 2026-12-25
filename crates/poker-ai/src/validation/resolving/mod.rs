//! The explicit-deal re-solving stack: subgame solving written the slow,
//! obvious way.
//!
//! [`subgame::Subgame`] enumerates every deal as its own tree node and solves it
//! with full-traversal CFR.  Hopeless at real scale, but transparently correct,
//! which makes it the oracle for [`crate::resolving::vector_cfr`]
//! (`vectorized_flop_resolve_agrees_with_explicit_oracle`).
//!
//! Alongside it: [`leaf_eval`] (depth-limit leaf values) and [`warm_start`]
//! (seeding regrets from the blueprint).

pub mod leaf_eval;
pub mod subgame;
pub mod warm_start;
