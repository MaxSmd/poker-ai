//! How exploitable the river re-solve is, measured exactly instead of by
//! playing hands.
//!
//! The big blind acts first on the river.  For each thing it can do there, run
//! the small blind's live solve and let every big-blind hand best-respond to
//! it; the big blind then takes its best first action, hand by hand.  That is
//! the most any opponent could win from the river on against the strategy we
//! really play (up to purification, and with our later decisions taken from
//! the same solve).  An equilibrium of the same river gives the least that
//! number can be, so the difference is what our solve gives away.

use poker_core::action::Action;

use super::{Bot, HandState};
use crate::play::protocol::parse_action;
use crate::play::tracker::RealMove;
use crate::resolving::belief_state::{BeliefState, NUM_COMBOS};
use crate::resolving::vector_cfr::{ResolveConfig, VectorCfr};

/// The river solves compared, as `(name, river_from_reply, river_gadget)`.
pub const RIVER_ARMS: [(&str, bool, bool); 3] =
    [("trusting", false, false), ("no gadget", true, false), ("safe", true, true)];

/// [`Bot::river_check`]'s result for one arm, in big blinds per river reached.
#[derive(Clone, Copy, Debug)]
pub struct RiverCheck {
    pub pot_bb: f64,
    /// What a best-responding big blind wins beyond the equilibrium: with the
    /// range we track for it, and with every hand equally likely (an opponent
    /// that plays the earlier streets nothing like our blueprint).
    pub loss: f64,
    pub loss_any_hand: f64,
    /// Our raise and fold frequency against the bet nearest half the pot.
    pub raise_half_pot: f64,
    pub fold_half_pot: f64,
    /// Mean time of a live solve.
    pub secs: f64,
}

impl Bot {
    /// Check the river that begins after `action_str` (ending in the river's
    /// `/`), where we hold the small blind.  `hs` is the hand as we have
    /// played it so far; it is not advanced.  One result per [`RIVER_ARMS`].
    pub fn river_check(&mut self, hs: &HandState, action_str: &str, board: &[u8]) -> Result<[RiverCheck; 3], String> {
        let mut start = hs.clone();
        let parsed = parse_action(action_str)?;
        self.sync(&mut start, &parsed, board);
        if parsed.street != 3 || parsed.next_pos != 0 || start.my_pos != 1 {
            return Err("river_check needs the start of a river where we are the small blind".into());
        }
        let opp = 1 - start.my_seat;
        let root = self.resolve_root(&start, &parsed, board, opp);
        let beliefs = start.ranges.clone();
        let ours: [f64; NUM_COMBOS] = beliefs[start.my_seat].probs.as_slice().try_into().unwrap();

        let menu = VectorCfr::new(&root, &beliefs, &ResolveConfig::capped(self.cfg.river_cap)).decision_actions().to_vec();
        // The big blind's range as we track it, and one that knows nothing.
        let mut any = BeliefState::uniform();
        any.remove_board(board);
        let assumed = [beliefs[opp].clone(), any];
        let mut best = [[f64::NEG_INFINITY; NUM_COMBOS]; 3];
        // The equilibrium's value to each hand, under each range.
        let mut base = [[f64::NEG_INFINITY; NUM_COMBOS]; 2];
        let pot = root.pot as f64;
        let half = |a: &Action| match a {
            Action::Raise(to) => (*to as f64 / pot - 0.5).abs(),
            _ => f64::INFINITY,
        };
        let nearest = (0..menu.len()).min_by(|&a, &b| half(&menu[a]).total_cmp(&half(&menu[b]))).unwrap();
        let mut facing_half = [(0.0, 0.0); 3];
        let mut secs = [0.0; 3];
        let configured = (self.cfg.river_from_reply, self.cfg.river_gadget);
        for (i, &act) in menu.iter().enumerate() {
            let token = match act {
                Action::Check => "k".to_string(),
                Action::Raise(to) => RealMove::BetTo(to).to_incr(),
                _ => RealMove::BetTo(root.street_bets[opp] + root.stacks[opp]).to_incr(),
            };
            let line = format!("{action_str}{token}");
            let mut faced = start.clone();
            let parsed = parse_action(&line)?;
            self.sync(&mut faced, &parsed, board);
            let here = self.resolve_root(&faced, &parsed, board, faced.my_seat);
            for (arm, &(_, from_reply, gadget)) in RIVER_ARMS.iter().enumerate() {
                (self.cfg.river_from_reply, self.cfg.river_gadget) = (from_reply, gadget);
                let t0 = std::time::Instant::now();
                let mut live = self.solve(&mut faced.clone(), &here, &line, board);
                secs[arm] += t0.elapsed().as_secs_f64() / menu.len() as f64;
                keep_best(&mut best[arm], &live.opponent_best_response(&ours));
                if i == nearest {
                    facing_half[arm] = live.raise_and_fold(&ours);
                }
            }
            (self.cfg.river_from_reply, self.cfg.river_gadget) = configured;
            // Longer than the live solve, and with the observed action's floor
            // only where the equilibrium would leave it unsolved.
            let cfg = ResolveConfig { observed_floor: 1e-4, ..ResolveConfig::capped(self.cfg.river_cap) };
            for (range, base) in assumed.iter().zip(&mut base) {
                let mut ranges = beliefs.clone();
                ranges[opp] = range.clone();
                let mut exact = VectorCfr::after_opponent(&root, &ranges, &cfg, act);
                exact.run(2 * self.cfg.river_iters);
                keep_best(base, &exact.opponent_best_response(&ours));
            }
        }
        // Average over the big blind's hands, against a small-blind hand
        // dealt from our range.
        let mass = crate::resolving::vector_cfr::valid_reach(&root.board, &ours);
        let loss = |arm: usize, i: usize| {
            let (mut sum, mut total) = (0.0, 0.0);
            for h in 0..NUM_COMBOS {
                let w = assumed[i].probs[h] * mass[h];
                if w > 0.0 {
                    sum += w * (best[arm][h] - base[i][h]);
                    total += w;
                }
            }
            sum / total
        };
        Ok(std::array::from_fn(|arm| RiverCheck {
            pot_bb: pot / root.big_blind as f64,
            loss: loss(arm, 0),
            loss_any_hand: loss(arm, 1),
            raise_half_pot: facing_half[arm].0,
            fold_half_pot: facing_half[arm].1,
            secs: secs[arm],
        }))
    }
}

fn keep_best(best: &mut [f64; NUM_COMBOS], values: &[f64; NUM_COMBOS]) {
    for (b, v) in best.iter_mut().zip(values) {
        *b = b.max(*v);
    }
}
