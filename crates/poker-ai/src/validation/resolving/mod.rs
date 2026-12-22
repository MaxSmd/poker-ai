//! The explicit-deal re-solving stack: continual re-solving written the slow,
//! obvious way.
//!
//! [`subgame::Subgame`] enumerates every deal in a subgame as its own tree node
//! and solves it with full-traversal CFR.  That is hopeless at real scale — it
//! is exactly what [`crate::resolving::vector_cfr`] replaces with one vectorized
//! pass over the public tree — but it is transparently correct, which makes it
//! the oracle the vectorized solver is held to
//! (`vectorized_flop_resolve_agrees_with_explicit_oracle`).
//!
//! Alongside it: [`leaf_eval`] (depth-limit leaf values) and [`warm_start`]
//! (seeding regrets from the blueprint).  The safe re-solving gadget lives in
//! the production solvers, each with its own tests.
//!
//! Belief tracking ([`crate::resolving::belief_state`]) is *not* here: it is
//! production code, used by the live bot on every decision.

pub mod leaf_eval;
pub mod subgame;
pub mod warm_start;
