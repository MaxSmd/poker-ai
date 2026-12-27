//! Play-time deployment: turn the trained blueprint + resolving stack into an
//! agent that plays real hands — currently against **Slumbot**
//! (slumbot.com, heads-up NLHE, 200 bb).
//!
//! * [`protocol`] — Slumbot's action-string format, parsing, chip accounting
//! * [`cards`] — card codec between the wire strings and engine encoding
//! * [`equity`] — all-in equity vs. a belief range, the fallback when the
//!   abstract hand has ended before the real one and no blueprint node exists
//! * [`luck`] — AIVAT-style chance-node control variate for luck-adjusted
//!   match scoring (pot-weighted equity deltas at each board reveal)
//! * [`policy`] — the trained strategy `data/blueprint_holdem.bin`, in its
//!   dense (by info-set index) and hashed-key formats
//! * [`tracker`] — dual-state (real ↔ abstract) tracking with pseudo-harmonic
//!   action translation
//! * [`bot`] — the decision engine: blueprint policy + Bayes range tracking +
//!   full-range vectorized river re-solving
//! * [`slumbot`] — the HTTP client
//! * [`depths`] — one bot per trained stack depth, for tables where stacks and
//!   blinds change
//! * [`chipzen`] — Chipzen's view of a hand in the terms above (the network
//!   side is the `chipzen` crate)
//!
//! The match runner lives in `bin/play/` (`play slumbot <hands>`).

pub mod bot;
pub mod cards;
pub mod chipzen;
pub mod depths;
pub mod equity;
pub mod luck;
pub mod policy;
pub mod protocol;
pub mod slumbot;
pub mod tracker;

pub use bot::{Bot, BotConfig, DecisionPath, DecisionTrace, HandState, RiverCheck, RIVER_ARMS};
pub use depths::{DepthBots, DepthHand};
pub use policy::CompactPolicy;
pub use protocol::Stakes;
