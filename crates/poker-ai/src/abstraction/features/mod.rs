//! Hand-strength and equity features for card abstraction.
//!
//! The features that card bucketing clusters on, all computed exactly.  The
//! primitive is [`river_equity`]: the probability that a hand beats a uniformly
//! random one on a *complete* board.  Expected hand strength, its second moment,
//! draw potential and the equity histogram average it over the possible board
//! completions.  The offline build computes them per board with the sweeps in
//! `sweep.rs`.

mod equity;
mod ochs;
mod sweep;
#[cfg(test)]
mod tests;

// The canonical combo bijection (one crate-wide ordering — see `util::combos`
// for why there must be exactly one); re-exported here because the sweeps
// define and consume it.
pub use crate::util::combos::{combo_cards, combo_index};

pub use equity::{
    ehs, ehs_histogram, hand_vs_hand_equity, river_equity,
};
pub use ochs::{board_ochs, ochs_opponent_clusters, OCHS_K};
pub use sweep::{
    board_cfvs, board_equities, board_histograms, board_runout_cfvs, PreparedRunout,
    PreparedShowdown,
};
