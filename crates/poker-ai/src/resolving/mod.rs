//! Production re-solving: belief tracking and the vectorized public-tree solver
//! the live bot runs.
//!
//! The slow explicit-deal version — [`Subgame`](crate::validation::resolving::subgame),
//! leaf evaluators, warm starts — is the oracle, and lives in
//! [`crate::validation::resolving`].

pub mod belief_state;
pub mod blueprint_values;
pub mod vector_cfr;
pub mod vector_search;
