//! What each opponent hand is worth when both players follow the blueprint
//! for the rest of the river — the reference a safe river re-solve holds the
//! opponent to (the flop and turn search takes the same reference from its own
//! walk, see `vector_search::safety`).

use poker_core::state::{GameState, NO_CARD};

use super::belief_state::{combo_cards, NUM_COMBOS};
use super::vector_cfr::valid_reach;
use super::vector_search::ContinuationPolicy;
use crate::abstraction::features::PreparedShowdown;
use crate::games::blueprint::{BlueprintHoldem, BlueprintState};

struct River<'a, P> {
    game: &'a BlueprintHoldem,
    policy: &'a P,
    showdown: PreparedShowdown,
    buckets: Vec<u64>,
    /// Combos that avoid the board, by index.
    live: Vec<usize>,
    /// The seat being valued.
    opp: usize,
    big_blind: f64,
}

/// Seat `opp`'s value per hand (bb, net over the whole hand, `combo_index`
/// order) from river node `state` on, both players on the blueprint, against
/// `reach` — the other seat's range.  Exact on the real board; zero for hands
/// that no hand in `reach` can be dealt against.
///
/// `None` off the river or past the end of the hand.
pub fn blueprint_values<P: ContinuationPolicy>(
    game: &BlueprintHoldem,
    policy: &P,
    state: &BlueprintState,
    opp: usize,
    reach: &[f64; NUM_COMBOS],
) -> Option<[f64; NUM_COMBOS]> {
    let gs = game.game_state(state);
    if gs.is_terminal() || gs.board.contains(&NO_CARD) || gs.street != 3 {
        return None;
    }
    let blocked = gs.board.iter().fold(0u64, |m, &c| m | 1 << c);
    let river = River {
        game,
        policy,
        showdown: PreparedShowdown::new(gs.board),
        buckets: game.bucket_vector(&gs.board),
        live: (0..NUM_COMBOS)
            .filter(|&h| combo_cards(h).iter().all(|c| blocked & (1 << c) == 0))
            .collect(),
        opp,
        big_blind: game.big_blind_chips() as f64,
    };
    let mut out = [0.0; NUM_COMBOS];
    river.walk(gs, state.street_raises(), &mut state.history().to_vec(), reach, &mut out);
    let mass = valid_reach(&gs.board, reach);
    for (v, m) in out.iter_mut().zip(mass) {
        *v = if m > 0.0 { *v / m } else { 0.0 };
    }
    Some(out)
}

impl<P: ContinuationPolicy> River<'_, P> {
    /// The opponent's counterfactual values at `gs`, into `out`.
    fn walk(&self, gs: &GameState, raises: u8, history: &mut Vec<u8>, reach: &[f64; NUM_COMBOS], out: &mut [f64; NUM_COMBOS]) {
        out.fill(0.0);
        if gs.is_terminal() {
            if gs.folded != 0 {
                let payoff = gs.terminal_payoffs()[self.opp] as f64 / self.big_blind;
                *out = valid_reach(&gs.board, reach);
                out.iter_mut().for_each(|v| *v *= payoff);
            } else {
                self.showdown.accumulate(reach, gs.pot as f64 / 2.0 / self.big_blind, out);
            }
            return;
        }
        let player = gs.current_player();
        let acts = self.game.capped_actions(gs, raises);
        let width = acts.len();
        let mut rows = vec![0.0; NUM_COMBOS * width];
        for &h in &self.live {
            let key = self.game.key_from_bucket(player, 5, self.buckets[h], history);
            self.policy.probs_into(key, &acts, &mut rows[h * width..(h + 1) * width]);
        }
        let mut child_out = [0.0; NUM_COMBOS];
        for (a, &act) in acts.iter().enumerate() {
            let mut child = gs.clone();
            child.apply_action(act);
            let child_raises = self.game.raises_after(raises, gs.street, gs.current_bet, &child);
            let ours = player != self.opp;
            let mut child_reach = *reach;
            if ours {
                for &h in &self.live {
                    child_reach[h] *= rows[h * width + a];
                }
            }
            history.push(a as u8);
            self.walk(&child, child_raises, history, &child_reach, &mut child_out);
            history.pop();
            for &h in &self.live {
                out[h] += child_out[h] * if ours { 1.0 } else { rows[h * width + a] };
            }
        }
    }
}
