//! `play river` — what our river re-solve gives away, measured exactly.
//!
//! ```text
//! play river --log=HANDS.jsonl [--rivers=N] [bot flags]
//! ```
//!
//! Takes logged hands where we are the small blind and the river is reached
//! with chips behind, replays our own earlier moves, and lets the big blind
//! best-respond to our river solve ([`Bot::river_check`]) — the live one, the
//! trusting one it replaced, and the live one without its gadget
//! ([`RIVER_ARMS`]).  No hands are played, so there is no luck to average out:
//! a few dozen rivers compare settings that would need hundreds of thousands
//! of hands against Slumbot.  It measures the river only, and not against
//! Slumbot's own strategy.
//!
//! The same `--rivers` always gives the same rivers; `--out` writes them one by
//! one.

use std::io::Write as _;

use poker_ai::play::cards::parse_cards;
use poker_ai::play::protocol::{parse_action, STACK_SIZE};
use poker_ai::play::{Bot, RiverCheck, RIVER_ARMS};
use poker_ai::util::cli::{data_dir, flag};
use poker_ai::util::stats::WinRate;

use super::replay::{token_at, token_starts, visible};
use super::{build_bot, validate, BOT_FLAGS};

#[derive(serde::Deserialize)]
struct Logged {
    i: u64,
    pos: u8,
    hole: Vec<String>,
    board: Vec<String>,
    action: String,
}

pub(super) fn run(args: &[String]) {
    validate(args, &[BOT_FLAGS, &["log", "rivers", "out"]].concat(), 0);
    let Some(log) = flag::<String>(args, "log") else {
        eprintln!("usage: play river --log=HANDS.jsonl [--rivers=N] [--out=PATH] [bot flags]");
        std::process::exit(2);
    };
    let text = std::fs::read_to_string(&log).unwrap_or_else(|e| {
        eprintln!("cannot read {log}: {e}");
        std::process::exit(1);
    });
    let hands: Vec<Logged> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("bad hand line: {e}")))
        .filter(|h: &Logged| river_start(h).is_some())
        .collect();
    let wanted = flag::<usize>(args, "rivers").unwrap_or(40).clamp(1, hands.len().max(1));
    let mut out = flag::<String>(args, "out").map(|p| std::fs::File::create(&p).expect("create --out"));
    let mut bot = build_bot(args, &data_dir(args));
    println!("\n{wanted} of the {} rivers in {log} with us in the small blind", hands.len());
    let mut loss: [WinRate; 3] = Default::default();
    let mut any: [WinRate; 3] = Default::default();
    // Raise frequency, fold frequency and seconds, summed.
    let mut sums = [[0.0; 3]; 3];
    let mut n = 0.0;
    // Evenly spaced through the log.
    for hand in (0..wanted.min(hands.len())).map(|k| &hands[k * hands.len() / wanted]) {
        let arms = match check(&mut bot, hand) {
            Ok(arms) => arms,
            Err(e) => {
                eprintln!("  hand {}: {e}", hand.i);
                continue;
            }
        };
        n += 1.0;
        for (arm, c) in arms.iter().enumerate() {
            loss[arm].record(100.0 * c.loss / c.pot_bb);
            any[arm].record(100.0 * c.loss_any_hand / c.pot_bb);
            for (s, x) in sums[arm].iter_mut().zip([c.raise_half_pot, c.fold_half_pot, c.secs]) {
                *s += x;
            }
        }
        if let Some(f) = out.as_mut() {
            let arm = |c: &RiverCheck| {
                serde_json::json!({
                    "loss_bb": c.loss, "loss_any_bb": c.loss_any_hand,
                    "raise": c.raise_half_pot, "fold": c.fold_half_pot, "secs": c.secs,
                })
            };
            let line: serde_json::Map<_, _> = RIVER_ARMS.iter().zip(&arms).map(|(a, c)| (a.0.to_string(), arm(c))).collect();
            writeln!(f, "{}", serde_json::json!({"i": hand.i, "pot_bb": arms[0].pot_bb, "arms": line})).expect("write --out");
        }
        println!("  {n:>3} rivers   given away: {}", RIVER_ARMS.iter().zip(&loss).map(|(a, l)| format!("{} {}", a.0, pct(l))).collect::<Vec<_>>().join("   "));
    }
    println!("\nGiven to a best-responding big blind beyond equilibrium, % of the pot (95% CI, {n} rivers):");
    println!("{:<12}{:>18}{:>18}{:>10}{:>8}{:>10}", "solve", "tracked range", "any hand", "raise", "fold", "s/solve");
    for (arm, &(name, ..)) in RIVER_ARMS.iter().enumerate() {
        let [raise, fold, secs] = sums[arm].map(|s| s / n);
        println!("{name:<12}{:>18}{:>18}{:>9.0}%{:>7.0}%{secs:>10.2}", pct(&loss[arm]), pct(&any[arm]), 100.0 * raise, 100.0 * fold);
    }
    println!("(raise and fold: against the bet nearest half pot, over our whole range)");
}

/// `WinRate` reports per 100 samples; the samples here are % of the pot.
fn pct(w: &WinRate) -> String {
    format!("{:.1} ± {:.1}", w.bb100() / 100.0, w.ci95() / 100.0)
}

/// The action string up to the start of the river, if we are the small blind
/// there and both players still have chips.
fn river_start(h: &Logged) -> Option<&str> {
    let (end, _) = h.action.match_indices('/').nth(2)?;
    let start = &h.action[..=end];
    let p = parse_action(start).ok()?;
    (h.pos == 1 && h.board.len() == 5 && p.street == 3 && p.next_pos == 0 && p.total_committed[0] < STACK_SIZE).then_some(start)
}

fn check(bot: &mut Bot, h: &Logged) -> Result<[RiverCheck; 3], String> {
    let hole = parse_cards(&h.hole)?;
    let board = parse_cards(&h.board)?;
    let start = river_start(h).ok_or("no river")?;
    let mut hs = bot.start_hand(h.pos, [hole[0], hole[1]]);
    for at in token_starts(start) {
        let parsed = parse_action(&start[..at])?;
        if parsed.next_pos == h.pos as i8 {
            let seen = visible(&board, parsed.street)?;
            bot.act_forced(&mut hs, &start[..at], &seen, token_at(start, at))?;
        }
    }
    bot.river_check(&hs, start, &board)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_a_logged_river_and_skips_hands_without_one() {
        use poker_ai::games::blueprint::BlueprintHoldem;
        use poker_ai::play::{BotConfig, CompactPolicy};
        let s = |v: &[&str]| v.iter().map(|c| c.to_string()).collect::<Vec<_>>();
        let hand = |pos: u8, action: &str| Logged {
            i: 1,
            pos,
            hole: s(&["Ks", "6h"]),
            board: s(&["9h", "7c", "6d", "2s", "Jd"]),
            action: action.into(),
        };
        let river = hand(1, "b200c/kk/kk/b200c");
        assert_eq!(river_start(&river), Some("b200c/kk/kk/"));
        assert_eq!(river_start(&hand(0, "b200c/kk/kk/b200c")), None, "we are the big blind");
        assert_eq!(river_start(&hand(1, "b200c/kk/b100f")), None, "no river");
        assert_eq!(river_start(&hand(1, "b20000c///")), None, "no chips behind");

        let cfg = BotConfig { river_iters: 20, river_cap: 1, ..Default::default() };
        let mut bot = Bot::new(BlueprintHoldem::new(400, 2, 1, 0).with_raise_cap(3), CompactPolicy::from_entries(vec![]), cfg);
        for c in check(&mut bot, &river).expect("a river") {
            assert_eq!(c.pot_bb, 4.0);
            assert!(c.loss.is_finite() && c.loss_any_hand.is_finite() && c.secs > 0.0);
            assert!(c.raise_half_pot + c.fold_half_pot <= 1.0 + 1e-6);
        }
        assert_eq!(bot.forced_mismatches(), 0);
    }
}
