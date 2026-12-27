//! A Chipzen hand (<https://github.com/chipzen-ai/chipzen-sdk>,
//! `POKER-GAME-STATE-PROTOCOL.md`) as the bot's stakes, position and action
//! string, and the bot's move as a Chipzen action.
//!
//! Chipzen's stacks differ between players and carry over, and a bet may
//! exceed what the opponent can call.  Everything is cut to the effective
//! stack here, so the bot sees equal stacks ([`Stakes`]).

use super::protocol::{parse_action_at, Parsed, Stakes};
use super::tracker::RealMove;

/// One entry of `action_history`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub seat: u8,
    /// `post_small_blind`, `fold`, `check`, `call`, `raise`, ...
    pub action: String,
    /// `raise`: the street level raised to.  `call` and blinds: chips added.
    pub amount: u32,
}

/// What a `turn_request` says besides the cards.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Turn {
    pub my_seat: u8,
    /// `preflop`, `flop`, `turn` or `river`.
    pub phase: String,
    pub my_stack: u32,
    pub opponent_stack: u32,
    pub min_raise: u32,
    pub max_raise: u32,
    pub valid_actions: Vec<String>,
    pub history: Vec<Entry>,
}

/// A decision in the bot's terms.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Spot {
    pub stakes: Stakes,
    /// 0 = big blind, 1 = small blind.
    pub pos: u8,
    pub action: String,
}

/// An answer in Chipzen's terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    Fold,
    Check,
    Call,
    /// Raise **to** this street level.
    Raise(u32),
}

fn street(phase: &str) -> Result<u8, String> {
    match phase {
        "preflop" => Ok(0),
        "flop" => Ok(1),
        "turn" => Ok(2),
        "river" => Ok(3),
        other => Err(format!("unknown phase {other:?}")),
    }
}

/// The street of each entry.  The official SDK leaves it out, but heads-up
/// the order of play gives it: a check or call closes the street once the
/// other player has acted on it.
fn streets(history: &[Entry]) -> Vec<u8> {
    let (mut at, mut closes) = (0, false);
    history
        .iter()
        .map(|e| {
            let street = at;
            match e.action.as_str() {
                "check" | "call" if closes => {
                    at += 1;
                    closes = false;
                }
                "check" | "call" | "raise" => closes = true,
                _ => {}
            }
            street
        })
        .collect()
}

impl Turn {
    /// The spot to decide.  `Ok(None)` when no chip is left to win or lose
    /// (a blind put a player all-in and it is already matched).
    pub fn spot(&self) -> Result<Option<Spot>, String> {
        let me = self.my_seat as usize;
        if me > 1 {
            return Err(format!("seat {me}: only heads-up is supported"));
        }

        // Chips each seat has put in, in total and on the current street.
        let (mut total, mut level) = ([0u32; 2], [0u32; 2]);
        let mut blinds: [Option<(usize, u32)>; 2] = [None; 2];
        let mut at = 0;
        for (e, s) in self.history.iter().zip(streets(&self.history)) {
            let seat = e.seat as usize;
            if seat > 1 {
                return Err(format!("seat {seat} acted: only heads-up is supported"));
            }
            if s != at {
                at = s;
                level = [0; 2];
            }
            let to = match e.action.as_str() {
                "raise" => e.amount,
                "call" => level[seat] + e.amount,
                "post_small_blind" | "post_big_blind" => {
                    blinds[(e.action == "post_big_blind") as usize] = Some((seat, e.amount));
                    e.amount
                }
                "check" | "fold" => level[seat],
                "post_ante" if e.amount == 0 => level[seat],
                other => return Err(format!("unsupported action {other:?} for {}", e.amount)),
            };
            total[seat] += to.checked_sub(level[seat]).ok_or("a bet level went down")?;
            level[seat] = to;
        }
        let [Some((sb_seat, sb)), Some((bb_seat, bb))] = blinds else {
            return Err("the blinds are missing from the history".into());
        };
        if sb_seat == bb_seat {
            return Err("one seat posted both blinds".into());
        }

        let mut start = total;
        start[me] += self.my_stack;
        start[1 - me] += self.opponent_stack;
        let stack = start[0].min(start[1]);
        // A big blind that took the poster's last chip may be a short one.
        let big_blind = if start[bb_seat] == bb { bb.max(2 * sb) } else { bb };
        let stakes = Stakes { small_blind: sb, big_blind, stack };
        if stack <= sb {
            return Ok(None);
        }

        let action = self.action_string(stack)?;
        let pos = (me == sb_seat) as u8;
        let parsed = parse_action_at(&action, stakes).map_err(|e| format!("{action:?} at {stakes:?}: {e}"))?;
        if parsed.next_pos < 0 {
            return Ok(None);
        }
        self.check(&parsed, pos, total).map_err(|e| format!("{action:?} at {stakes:?}: {e}"))?;
        Ok(Some(Spot { stakes, pos, action }))
    }

    /// The history as an action string, bets cut to the effective `stack`.
    fn action_string(&self, stack: u32) -> Result<String, String> {
        let mut out = String::new();
        let mut at = 0;
        // This street's bet level, and what each player had in before it.
        let (mut bet, mut before) = (0, 0);
        for (e, s) in self.history.iter().zip(streets(&self.history)) {
            if s != at {
                out.push('/');
                before += bet;
                bet = 0;
                at = s;
            }
            match e.action.as_str() {
                "fold" => out.push('f'),
                "check" => out.push('k'),
                "call" => out.push('c'),
                "raise" => {
                    let to = e.amount.min(stack - before);
                    // Raising a player who is all-in already is only a call.
                    if to > bet {
                        bet = to;
                        out.push_str(&RealMove::BetTo(to).to_incr());
                    } else {
                        out.push('c');
                    }
                }
                _ => bet = bet.max(e.amount.min(stack)),
            }
        }
        out.push_str(&"/".repeat(street(&self.phase)?.saturating_sub(at) as usize));
        Ok(out)
    }

    /// Whether the string says what the server says: our turn, on this
    /// street, with these chips in.
    fn check(&self, p: &Parsed, pos: u8, total: [u32; 2]) -> Result<(), String> {
        if p.next_pos != pos as i8 || p.street != street(&self.phase)? {
            return Err(format!("position {} to act on street {}, the server asks us ({pos}) on the {}", p.next_pos, p.street, self.phase));
        }
        for (at, seat) in [(pos, self.my_seat as usize), (1 - pos, 1 - self.my_seat as usize)] {
            let (ours, theirs) = (p.total_committed[at as usize], total[seat].min(p.stakes.stack));
            if ours != theirs {
                return Err(format!("seat {seat} has {theirs} in, the action string says {ours}"));
            }
        }
        Ok(())
    }

    fn can(&self, action: &str) -> bool {
        self.valid_actions.iter().any(|a| a == action)
    }

    /// The bot's move `incr` as an action the server accepts.
    pub fn answer(&self, incr: &str) -> Result<Answer, String> {
        let mv = RealMove::from_incr(incr).ok_or_else(|| format!("bad move {incr:?}"))?;
        Ok(match mv {
            RealMove::Fold if self.can("fold") => Answer::Fold,
            RealMove::BetTo(to) if self.can("raise") => {
                // All-in for the shorter stack may be less than a full raise
                // to us: raise the least we can, the rest comes back.
                Answer::Raise(to.clamp(self.min_raise.min(self.max_raise), self.max_raise))
            }
            RealMove::Call | RealMove::BetTo(_) if self.can("call") => Answer::Call,
            _ => self.nothing_at_stake(),
        })
    }

    /// The free move: check, or a call that costs nothing we could keep.
    pub fn nothing_at_stake(&self) -> Answer {
        if self.can("check") {
            Answer::Check
        } else {
            Answer::Call
        }
    }
}

#[cfg(test)]
mod tests;
