//! Small, exactly-solvable games with **known** equilibria, plus a curated-deal
//! NLHE bridge — the fixtures every solver is proven on before it is trusted.
//!
//! A bug in a sampled MCCFR loop does not crash; it just converges to something
//! slightly wrong.  The way to catch that is to watch the solver reproduce a
//! known solution first.  These games implement the same
//! [`Game`](crate::games::Game) trait as the production ones, so the *same*
//! solver code runs on both.
//!
//! * [`kuhn`] — 3-card, 1-street; game value known analytically.
//! * [`leduc`] — 6-card, 2-street; the standard CFR benchmark.
//! * [`nlhe`] — real NLHE mechanics over a *curated* deal set, small enough to
//!   enumerate: checks the engine wiring (betting, pots, showdown) under
//!   full-traversal CFR.

pub mod kuhn;
pub mod leduc;
pub mod nlhe;
