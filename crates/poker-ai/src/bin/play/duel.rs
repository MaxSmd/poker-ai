//! `play duel` — two bots against each other locally, on mirrored deals.
//!
//! ```text
//! play duel [pairs] [bot A flags] [--vs="bot B flags"] [--log-hands=PATH] [--deal-seed=N]
//! ```
//!
//! Bot A is configured by the usual bot flags.  Bot B gets the same flags
//! with every search flag removed (`--search`, `--search-*`, `--no-search`,
//! `--no-search-flop`; not `--no-resolve`, which also turns off the river
//! re-solve), then whatever `--vs` adds — so `play duel 3000
//! --search` is the search against the blueprint it searches from, and
//! `--vs="--data=data/bp_3321"` pits two blueprints.
//!
//! **Why:** a 10k-hand Slumbot match takes a day and resolves ±30 bb/100,
//! while the changes being tested are worth 5-10.  Here every deal is
//! played twice with the bots swapped between seats (same holes, same
//! board), so the cards' luck cancels between the two hands; the AIVAT
//! chance correction of the Slumbot matches and both bots' own action-luck
//! terms (both strategies are known here) are removed on top.  A pair is
//! one sample: `bb/100` is A's mean per hand, the interval is over pairs.
//!
//! Caveat: beating another bot is not being less exploitable — and the
//! search assumes the blueprint plays on beyond its leaves, which against
//! the blueprint itself holds exactly and flatters it.  A loss here is
//! strong evidence; a win still wants Slumbot or `play expl` behind it.

use std::io::Write as _;

use poker_ai::play::cards::card_str;
use poker_ai::play::luck::luck_adjustment;
use poker_ai::play::protocol::{parse_action, BIG_BLIND, STACK_SIZE};
use poker_ai::play::Bot;
use poker_ai::util::cli::{data_dir, flag};
use poker_ai::util::rng::xorshift_next_u64;
use poker_ai::util::stats::WinRate;
use poker_core::evaluate_7_lut;

use super::{build_bot, check_search_flags, hands_arg, validate, BOT_FLAGS};

pub(super) fn run(args: &[String]) {
    validate(args, &[BOT_FLAGS, &["vs", "log-hands", "deal-seed"]].concat(), 1);
    let pairs = hands_arg(args);
    let a_args: Vec<String> = args.iter().filter(|a| !a.starts_with("--vs=")).cloned().collect();
    let b_args = opponent_args(args);
    validate(&b_args, &[BOT_FLAGS, &["log-hands", "deal-seed"]].concat(), 1);
    // Both before either blueprint loads, so a bad B costs no A load.
    check_search_flags(&a_args);
    check_search_flags(&b_args);

    let describe = |a: &[String]| a[2..].iter().filter(|x| x.starts_with("--")).cloned().collect::<Vec<_>>().join(" ");
    println!("Bot A: {}", describe(&a_args));
    println!("Bot B: {}", describe(&b_args));
    let mut bots = [build_bot(&a_args, &data_dir(&a_args)), build_bot(&b_args, &data_dir(&b_args))];

    let mut log = flag::<String>(args, "log-hands").map(|p| {
        std::fs::File::create(&p).unwrap_or_else(|e| {
            eprintln!("cannot open {p}: {e}");
            std::process::exit(1);
        })
    });
    let mut rng = flag::<u64>(args, "deal-seed").unwrap_or(7) | 1;
    let mut raw = WinRate::default();
    let mut adjusted = WinRate::default();
    let mut errors = 0u64;
    println!("Playing {pairs} mirrored deal pairs ({} hands) ...", 2 * pairs);
    let mut hand_no = 0u64;
    for pair in 1..=pairs {
        let deal = deal(&mut rng);
        let (mut pair_raw, mut pair_adj) = (0.0, 0.0);
        let mut failed = false;
        // A sits in each seat once: pos 0 (BB) with holes[0], then pos 1.
        for a_pos in [0u8, 1] {
            hand_no += 1;
            match play_hand(&mut bots, a_pos, &deal, pair) {
                Ok(h) => {
                    pair_raw += h.a_winnings as f64;
                    pair_adj += h.a_winnings as f64 - h.luck - h.a_action_luck + h.b_action_luck;
                    if let Some(f) = log.as_mut() {
                        let _ = writeln!(f, "{}", h.to_json(hand_no, a_pos, &deal));
                    }
                }
                Err(e) => {
                    errors += 1;
                    eprintln!("pair {pair}: hand error ({errors} so far): {e}");
                    failed = true;
                }
            }
        }
        if failed {
            if errors > 20 && errors * 10 > pair {
                eprintln!("too many errors; giving up");
                break;
            }
            continue;
        }
        raw.record(pair_raw / 2.0 / BIG_BLIND as f64);
        adjusted.record(pair_adj / 2.0 / BIG_BLIND as f64);
        if pair.is_multiple_of(50) || pair == pairs {
            println!(
                "  {pair:>6} pairs   A: {:>7.1} ± {:.1} bb/100   adjusted {:>7.1} ± {:.1} bb/100",
                raw.bb100(),
                raw.ci95(),
                adjusted.bb100(),
                adjusted.ci95()
            );
        }
    }
    println!(
        "\nDone: {} pairs ({} hands), A vs B {:.1} ± {:.1} bb/100 (95% CI over pairs), adjusted {:.1} ± {:.1} bb/100, {errors} errors",
        raw.hands,
        2 * raw.hands,
        raw.bb100(),
        raw.ci95(),
        adjusted.bb100(),
        adjusted.ci95()
    );
    for (name, bot) in ["A", "B"].iter().zip(&bots) {
        println!("Bot {name}: {}; tracking {}", bot.lookup_counts(), bot.tracking_counts());
    }
}

/// Bot B's arguments: A's minus every search flag (`--no-search`
/// included), plus `--vs`'s.  `--no-resolve` is kept: it also turns off the
/// river re-solve, so it is not a search flag, and a B that should search
/// needs A run without it.
fn opponent_args(args: &[String]) -> Vec<String> {
    let is_search = |a: &str| {
        a == "--search" || a.starts_with("--search-") || a == "--no-search" || a == "--no-search-flop"
    };
    let mut out: Vec<String> = args
        .iter()
        .filter(|a| !a.starts_with("--vs=") && !a.starts_with("--log-hands") && !is_search(a))
        .cloned()
        .collect();
    if let Some(vs) = args.iter().find_map(|a| a.strip_prefix("--vs=")) {
        out.extend(vs.split_whitespace().map(str::to_owned));
    }
    out
}

/// Holes for pos 0 and pos 1, and the five board cards.
struct Deal {
    holes: [[u8; 2]; 2],
    board: [u8; 5],
}

fn deal(rng: &mut u64) -> Deal {
    let mut deck: Vec<u8> = (0..52).collect();
    for i in 0..9 {
        let j = i + (xorshift_next_u64(rng) % (52 - i as u64)) as usize;
        deck.swap(i, j);
    }
    Deal { holes: [[deck[0], deck[1]], [deck[2], deck[3]]], board: [deck[4], deck[5], deck[6], deck[7], deck[8]] }
}

struct Hand {
    action: String,
    /// Bot A's net chips.
    a_winnings: i64,
    /// AIVAT chance correction for A, in chips.
    luck: f64,
    /// Each bot's own action-luck term, from its own side, in chips.
    a_action_luck: f64,
    b_action_luck: f64,
}

impl Hand {
    /// The Slumbot match log's format with A as "us", so the same analyzers
    /// (`spot_report.py`) read it.
    fn to_json(&self, index: u64, a_pos: u8, deal: &Deal) -> String {
        let cards = |cs: &[u8]| cs.iter().map(|&c| card_str(c)).collect::<Vec<_>>();
        let parsed = parse_action(&self.action).ok();
        let shown = parsed.map(|p| visible(p.street)).unwrap_or(0);
        serde_json::json!({
            "i": index,
            "pos": a_pos,
            "winnings": self.a_winnings,
            "luck": self.luck,
            "action_luck": self.a_action_luck - self.b_action_luck,
            "reached_street": parse_action(&self.action).map(|p| p.street).unwrap_or(0),
            "hole": cards(&deal.holes[a_pos as usize]),
            "bot_hole": cards(&deal.holes[1 - a_pos as usize]),
            "board": cards(&deal.board[..shown]),
            "action": self.action,
        })
        .to_string()
    }
}

/// The common random seed of a decision: FNV-1a over the deal and the
/// action string so far.
fn decision_seed(deal_id: u64, action: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in deal_id.to_le_bytes().iter().chain(action.as_bytes()) {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Board cards showing on `street` (0 = preflop).
fn visible(street: u8) -> usize {
    match street {
        0 => 0,
        1 => 3,
        2 => 4,
        _ => 5,
    }
}

/// Referee one hand: A (`bots[0]`) at Slumbot position `a_pos`, B at the
/// other; each is asked to act on the action string as Slumbot would send
/// it (street separators appended when a street closes).
///
/// Before every decision the actor's random stream restarts at a hash of
/// the deal and the action string (common random numbers): in the mirrored
/// hand the same seat with the same cards facing the same history draws the
/// same numbers, so the pair diverges only where the bots' strategies do —
/// without it two independent draws of the same mixed strategy split most
/// pairs (paired results correlated −0.22 over 669 pairs, ±70 bb/100 at
/// 1300 hands, no better than unpaired).
fn play_hand(bots: &mut [Bot; 2], a_pos: u8, deal: &Deal, deal_id: u64) -> Result<Hand, String> {
    let pos_of = [a_pos, 1 - a_pos];
    let mut states = [
        bots[0].start_hand(pos_of[0], deal.holes[pos_of[0] as usize]),
        bots[1].start_hand(pos_of[1], deal.holes[pos_of[1] as usize]),
    ];
    let mut action = String::new();
    loop {
        let p = parse_action(&action)?;
        if p.next_pos < 0 {
            break;
        }
        let who = if p.next_pos as u8 == a_pos { 0 } else { 1 };
        let board = &deal.board[..visible(p.street)];
        bots[who].reseed(decision_seed(deal_id, &action));
        let incr = bots[who].act(&mut states[who], &action, board)?;
        action.push_str(&incr);
        let q = parse_action(&action).map_err(|e| format!("bot {} played {incr:?} after {action:?}: {e}", ["A", "B"][who]))?;
        if q.next_pos >= 0 && q.street > p.street {
            action.push('/');
        }
        if action.len() > 400 {
            return Err(format!("runaway action string {action:?}"));
        }
    }
    let p = parse_action(&action)?;
    let a = a_pos as usize;
    let folder = p.events.last().filter(|e| matches!(e.kind, poker_ai::play::protocol::EventKind::Fold)).map(|e| e.pos as usize);
    let a_winnings = match folder {
        Some(f) if f == a => -(p.total_committed[a] as i64),
        Some(_) => p.total_committed[1 - a] as i64,
        None => {
            let rank = |pos: usize| {
                let h = deal.holes[pos];
                let b = deal.board;
                evaluate_7_lut(&[h[0], h[1], b[0], b[1], b[2], b[3], b[4]])
            };
            let stake = p.total_committed[0].min(p.total_committed[1]).min(STACK_SIZE) as i64;
            match rank(a).cmp(&rank(1 - a)) {
                std::cmp::Ordering::Greater => stake,
                std::cmp::Ordering::Less => -stake,
                std::cmp::Ordering::Equal => 0,
            }
        }
    };
    let shown = &deal.board[..visible(p.street)];
    let luck = luck_adjustment(deal.holes[a], deal.holes[1 - a], shown, &action).unwrap_or(0.0);
    Ok(Hand {
        a_winnings,
        luck,
        a_action_luck: states[0].action_luck_chips(),
        b_action_luck: states[1].action_luck_chips(),
        action,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opponent_drops_search_flags_and_adds_vs() {
        let args: Vec<String> = ["play", "duel", "100", "--search", "--search-ms=500", "--no-search-flop", "--cap=3,3,2,1", "--vs=--data=x --purify=0.2", "--log-hands=a.jsonl"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(opponent_args(&args), ["play", "duel", "100", "--cap=3,3,2,1", "--data=x", "--purify=0.2"]);
    }

    #[test]
    fn deals_are_nine_distinct_cards_and_reproducible() {
        let (mut r1, mut r2) = (7u64, 7u64);
        for _ in 0..200 {
            let (d1, d2) = (deal(&mut r1), deal(&mut r2));
            let mut all: Vec<u8> = d1.holes.concat();
            all.extend_from_slice(&d1.board);
            let mut sorted = all.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 9);
            assert!(all.iter().all(|&c| c < 52));
            assert_eq!(d1.board, d2.board);
        }
    }

    /// The referee end to end: two (blueprint-less, uniform) bots play
    /// mirrored deals to completion through the action-string protocol,
    /// every hand ends legally, and no hand moves more than a stack.
    #[test]
    fn mirrored_hands_play_out_between_two_bots() {
        use poker_ai::games::blueprint::BlueprintHoldem;
        use poker_ai::play::{BotConfig, CompactPolicy};
        let bot = |seed| {
            let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_cap(2);
            let cfg = BotConfig { resolve_river: false, seed, ..Default::default() };
            Bot::new(game, CompactPolicy::from_entries(vec![]), cfg)
        };
        let mut bots = [bot(1), bot(2)];
        let mut rng = 11u64;
        let mut streets = [0usize; 4];
        for id in 0..60 {
            let d = deal(&mut rng);
            for a_pos in [0u8, 1] {
                let h = play_hand(&mut bots, a_pos, &d, id).expect("hand plays out");
                assert!(h.a_winnings.unsigned_abs() <= STACK_SIZE as u64, "{h:?}", h = h.action);
                let p = parse_action(&h.action).unwrap();
                assert_eq!(p.next_pos, -1, "hand over: {}", h.action);
                streets[p.street as usize] += 1;
            }
        }
        assert!(streets[1] + streets[2] + streets[3] > 0, "some hands see a flop: {streets:?}");
    }

    /// Common random numbers make a bot against an identical copy of itself
    /// exactly zero on every mirrored pair — the mirroring and the shared
    /// draws cancel everything, so only real strategy differences remain.
    #[test]
    fn identical_bots_cancel_exactly_on_every_pair() {
        use poker_ai::games::blueprint::BlueprintHoldem;
        use poker_ai::play::{BotConfig, CompactPolicy};
        let bot = |seed| {
            let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_cap(2);
            let cfg = BotConfig { resolve_river: false, seed, ..Default::default() };
            Bot::new(game, CompactPolicy::from_entries(vec![]), cfg)
        };
        let mut bots = [bot(1), bot(99)];
        let mut rng = 5u64;
        let mut nonzero = 0;
        for id in 0..80 {
            let d = deal(&mut rng);
            let first = play_hand(&mut bots, 0, &d, id).unwrap();
            let second = play_hand(&mut bots, 1, &d, id).unwrap();
            assert_eq!(first.action, second.action, "same seat, cards and draws play the same hand");
            assert_eq!(first.a_winnings + second.a_winnings, 0, "pair {id} does not cancel");
            nonzero += (first.a_winnings != 0) as usize;
        }
        assert!(nonzero > 40, "hands do move chips ({nonzero}/80)");
    }
}
