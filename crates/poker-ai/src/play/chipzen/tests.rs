//! The translation against single spots from the protocol, and against a
//! referee that plays whole matches by Chipzen's rules.

use super::*;
use crate::games::blueprint::RaiseCaps;
use crate::play::depths::tests::uniform_bots;
use crate::play::{BotConfig, DepthBots};
use crate::util::rng::{xorshift_next_u64, xorshift_next_unit};
use poker_core::evaluate_7_lut;

const PHASES: [&str; 4] = ["preflop", "flop", "turn", "river"];

fn entry(seat: u8, action: &str, amount: u32) -> Entry {
    Entry { seat, action: action.into(), amount }
}

fn turn(my_seat: u8, phase: &str, stacks: [u32; 2], raise: [u32; 2], valid: &[&str], history: Vec<Entry>) -> Turn {
    Turn {
        my_seat,
        phase: phase.into(),
        my_stack: stacks[my_seat as usize],
        opponent_stack: stacks[1 - my_seat as usize],
        min_raise: raise[0],
        max_raise: raise[1],
        valid_actions: valid.iter().map(|s| s.to_string()).collect(),
        history,
    }
}

/// The `turn_request` example of the protocol document (section 3.3), whose
/// call amounts are chips added and raise amounts street levels.
#[test]
fn reads_the_protocol_example() {
    let t = turn(
        0,
        "flop",
        [970, 950],
        [40, 970],
        &["fold", "call", "raise"],
        vec![
            entry(0, "post_small_blind", 5),
            entry(1, "post_big_blind", 10),
            entry(0, "raise", 30),
            entry(1, "call", 20),
            entry(1, "raise", 20),
        ],
    );
    let spot = t.spot().unwrap().unwrap();
    assert_eq!(spot.action, "b30c/b20");
    assert_eq!(spot.pos, 1);
    assert_eq!(spot.stakes, Stakes { small_blind: 5, big_blind: 10, stack: 1000 });
    assert_eq!(t.answer("c"), Ok(Answer::Call));
    assert_eq!(t.answer("b60"), Ok(Answer::Raise(60)));
    assert_eq!(t.answer("b970"), Ok(Answer::Raise(970)));
}

#[test]
fn a_bet_past_the_shorter_stack_is_cut_to_it() {
    // Seat 1 covers us and shoves 15 000 into our 5 000.
    let t = turn(
        0,
        "preflop",
        [4_900, 0],
        [29_800, 5_000],
        &["fold", "call"],
        vec![
            entry(0, "post_small_blind", 100),
            entry(1, "post_big_blind", 200),
            entry(1, "raise", 15_000),
        ],
    );
    // The small blind acts first, so give it a limp.
    let mut t = t;
    t.history.insert(2, entry(0, "call", 100));
    t.my_stack = 4_800;
    let spot = t.spot().unwrap().unwrap();
    assert_eq!((spot.action.as_str(), spot.stakes.stack), ("cb5000", 5_000));
}

#[test]
fn an_all_in_smaller_than_the_legal_raise_becomes_the_smallest_legal_one() {
    // The opponent has 250 behind its bet of 400; putting it all-in is a
    // raise to 650, and the server wants 800.
    let t = turn(
        0,
        "flop",
        [9_000, 250],
        [800, 9_000],
        &["fold", "call", "raise"],
        vec![
            entry(0, "post_small_blind", 50),
            entry(1, "post_big_blind", 100),
            entry(0, "call", 50),
            entry(1, "check", 0),
            entry(1, "raise", 400),
        ],
    );
    let spot = t.spot().unwrap().unwrap();
    assert_eq!((spot.action.as_str(), spot.stakes.stack), ("ck/b400", 750));
    assert_eq!(t.answer("b650"), Ok(Answer::Raise(800)));
    // What the server then records reads back as the all-in it was.
    let mut later = t.clone();
    later.history.push(entry(0, "raise", 800));
    assert_eq!(later.action_string(750).unwrap(), "ck/b400b650");
}

#[test]
fn a_short_big_blind_leaves_the_nominal_blind_and_no_free_decision() {
    // 130 chips cannot cover a 200 blind.
    let history = vec![entry(0, "post_small_blind", 100), entry(1, "post_big_blind", 130)];
    let t = turn(0, "preflop", [19_770, 0], [330, 19_870], &["fold", "call"], history);
    let spot = t.spot().unwrap().unwrap();
    assert_eq!(spot.stakes, Stakes { small_blind: 100, big_blind: 200, stack: 130 });

    // 70 chips do not even cover the small blind: nothing to decide.
    let history = vec![entry(0, "post_small_blind", 100), entry(1, "post_big_blind", 70)];
    let t = turn(0, "preflop", [19_830, 0], [270, 19_930], &["check"], history);
    assert_eq!(t.spot(), Ok(None));
    assert_eq!(t.nothing_at_stake(), Answer::Check);
}

#[test]
fn what_it_cannot_play_is_an_error() {
    let blinds = || vec![entry(0, "post_small_blind", 5), entry(1, "post_big_blind", 10)];
    let with = |e: Entry| {
        let mut h = blinds();
        h.push(e);
        turn(0, "preflop", [990, 990], [20, 1000], &["fold", "call"], h).spot()
    };
    assert!(with(entry(0, "post_ante", 5)).is_err(), "antes");
    assert!(with(entry(2, "fold", 0)).is_err(), "a third player");
    assert!(with(entry(0, "call", 5)).is_err(), "not our turn");
}

/// One Chipzen hand between seats 0 and 1, refereed by the documented rules.
struct Table {
    stacks: [u32; 2],
    level: [u32; 2],
    bb: u32,
    last_raise: u32,
    pot: u32,
    phase: usize,
    acted: [bool; 2],
    history: Vec<Entry>,
}

impl Table {
    fn new(stacks: [u32; 2], dealer: usize, blinds: [u32; 2]) -> Self {
        let mut t = Self {
            stacks,
            level: [0; 2],
            bb: blinds[1],
            last_raise: blinds[1],
            pot: 0,
            phase: 0,
            acted: [false; 2],
            history: vec![],
        };
        for (seat, blind, name) in [(dealer, blinds[0], "post_small_blind"), (1 - dealer, blinds[1], "post_big_blind")] {
            let amount = blind.min(t.stacks[seat]);
            t.pay(seat, amount);
            t.history.push(entry(seat as u8, name, amount));
        }
        t
    }

    fn pay(&mut self, seat: usize, chips: u32) {
        self.stacks[seat] -= chips;
        self.level[seat] += chips;
        self.pot += chips;
    }

    fn request(&self, seat: usize) -> Turn {
        let bet = self.level[0].max(self.level[1]);
        let mut valid = vec![];
        if bet > self.level[seat] {
            valid.extend(["fold", "call"]);
        } else {
            valid.push("check");
        }
        if self.stacks[1 - seat] > 0 && self.stacks[seat] > bet - self.level[seat] {
            valid.push("raise");
        }
        turn(
            seat as u8,
            PHASES[self.phase],
            self.stacks,
            [bet + self.last_raise, self.level[seat] + self.stacks[seat]],
            &valid,
            self.history.clone(),
        )
    }

    /// Apply `answer`, panicking on what the server would reject.
    fn play(&mut self, seat: usize, answer: Answer) {
        let t = self.request(seat);
        let bet = self.level[0].max(self.level[1]);
        let (name, amount) = match answer {
            Answer::Fold => ("fold", 0),
            Answer::Check => ("check", 0),
            Answer::Call => ("call", (bet - self.level[seat]).min(self.stacks[seat])),
            Answer::Raise(to) => ("raise", to),
        };
        assert!(t.can(name), "{name} is not among {:?} after {:?}", t.valid_actions, self.history);
        match answer {
            Answer::Raise(to) => {
                assert!((t.min_raise.min(t.max_raise)..=t.max_raise).contains(&to), "raise to {to}: {t:?}");
                self.last_raise = self.last_raise.max(to - bet);
                self.pay(seat, to - self.level[seat]);
            }
            _ => self.pay(seat, amount),
        }
        self.acted[seat] = true;
        self.history.push(entry(seat as u8, name, amount));
    }

    /// Play the hand out and settle it.  `decide(seat, turn, board)`.
    fn run(mut self, dealer: usize, board: &[u8; 5], holes: &[[u8; 2]; 2], decide: &mut dyn FnMut(usize, &Turn, &[u8]) -> Answer) -> [u32; 2] {
        let mut winner = None;
        'hand: for phase in 0..4 {
            self.phase = phase;
            if phase > 0 {
                self.level = [0; 2];
                self.acted = [false; 2];
                self.last_raise = self.bb;
            }
            let mut seat = if phase == 0 { dealer } else { 1 - dealer };
            loop {
                let owes = self.level[1 - seat] > self.level[seat];
                let can_act = self.stacks[seat] > 0 && (owes || self.stacks[1 - seat] > 0);
                if can_act && (owes || !self.acted[seat]) {
                    let shown = &board[..[0, 3, 4, 5][phase]];
                    let answer = decide(seat, &self.request(seat), shown);
                    self.play(seat, answer);
                    if answer == Answer::Fold {
                        winner = Some(1 - seat);
                        break 'hand;
                    }
                } else {
                    break;
                }
                seat = 1 - seat;
            }
            // Whatever the shorter stack could not match goes back.
            let over = self.level[0].abs_diff(self.level[1]);
            let more = (self.level[1] > self.level[0]) as usize;
            self.stacks[more] += over;
            self.pot -= over;
        }
        let rank = |s: usize| {
            let (h, b) = (holes[s], board);
            evaluate_7_lut(&[h[0], h[1], b[0], b[1], b[2], b[3], b[4]])
        };
        let winner = winner.or(match rank(0).cmp(&rank(1)) {
            std::cmp::Ordering::Greater => Some(0),
            std::cmp::Ordering::Less => Some(1),
            std::cmp::Ordering::Equal => None,
        });
        match winner {
            Some(w) => self.stacks[w] += self.pot,
            None => {
                self.stacks[0] += self.pot / 2;
                self.stacks[1] += self.pot - self.pot / 2;
            }
        }
        self.stacks
    }
}

/// The blinds of hand `n` (from 0), as Chipzen described them: up every 20.
fn blinds(n: usize) -> [u32; 2] {
    let big = [100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000][(n / 20).min(9)];
    [big / 2, big]
}

/// Whole matches of the bot (seat 0) against random legal play.  Returns
/// the hands played at each trained depth.
fn matches(bots: &mut DepthBots, count: usize, seed: u64) -> std::collections::BTreeMap<u32, usize> {
    let mut rng = seed;
    let mut used = std::collections::BTreeMap::new();
    for _ in 0..count {
        let mut stacks = [10_000u32; 2];
        let mut n = 0;
        while stacks[0] > 0 && stacks[1] > 0 {
            assert!(n < 1_000, "the match ends");
            let mut deck: Vec<u8> = (0..52).collect();
            for i in 0..9 {
                deck.swap(i, i + (xorshift_next_u64(&mut rng) % (52 - i as u64)) as usize);
            }
            let holes = [[deck[0], deck[1]], [deck[2], deck[3]]];
            let board = [deck[4], deck[5], deck[6], deck[7], deck[8]];
            let mut hand = None;
            let mut said = String::new();
            let table = Table::new(stacks, n % 2, blinds(n));
            stacks = table.run(n % 2, &board, &holes, &mut |seat, t, shown| {
                if seat == 1 {
                    let u = xorshift_next_unit(&mut rng);
                    return if u < 0.25 && t.can("raise") {
                        let (lo, hi) = (t.min_raise.min(t.max_raise), t.max_raise);
                        // Mostly small, sometimes everything.
                        Answer::Raise(if u < 0.04 { hi } else { (lo + lo / 2).min(hi) })
                    } else if u < 0.35 && t.can("fold") {
                        Answer::Fold
                    } else {
                        t.nothing_at_stake()
                    };
                }
                let Some(spot) = t.spot().expect("a readable hand") else {
                    return t.nothing_at_stake();
                };
                assert!(spot.action.starts_with(&said), "{:?} continues {said:?}", spot.action);
                let hand = hand.get_or_insert_with(|| bots.start_hand(spot.pos, holes[0], spot.stakes));
                let incr = bots.act(hand, &spot.action, shown).expect("a move");
                parse_action_at(&format!("{}{incr}", spot.action), spot.stakes).expect("a legal move");
                *used.entry(bots.depth_of(hand)).or_insert(0) += 1;
                said = format!("{}{incr}", spot.action);
                t.answer(&incr).expect("an answer")
            });
            assert_eq!(stacks[0] + stacks[1], 20_000, "chips are conserved");
            n += 1;
        }
    }
    used
}

/// Hundreds of matches with the blueprint path alone: every answer is legal
/// at the referee, our own moves read back as we meant them, and every
/// depth gets used.
#[test]
fn whole_matches_are_played_legally() {
    let cfg = BotConfig { resolve_river: false, resolve_desynced: false, purify: 0.0, seed: 3, ..Default::default() };
    let depths = [2, 3, 5, 8, 12, 17, 25, 33, 50, 67, 100];
    let used = matches(&mut uniform_bots(&depths, &cfg), 60, 0xC41F);
    assert_eq!(used.keys().copied().collect::<Vec<_>>(), depths, "{used:?}");
}

/// The same with the river solved, at stakes and stacks of every size.
#[test]
fn whole_matches_with_river_solves_are_played_legally() {
    let cfg = BotConfig { river_iters: 4, turn_iters: 2, runout_sample: 2, river_cap: 1, seed: 5, ..Default::default() };
    matches(&mut uniform_bots(&[3, 8, 25, 67, 100], &cfg), 2, 0xBEEF);
}

/// Matches with trained depths, searches included: the check to run on
/// the real blueprints before a season.
///
/// `CHIPZEN_AVERAGE=0` checks that extra average instead of the run's own.
///
/// `CHIPZEN_DEPTHS=data/depths cargo test --release -p poker-ai --lib trained_depths -- --ignored --nocapture`
#[test]
#[ignore = "needs CHIPZEN_DEPTHS=<directory of trained depths>"]
fn whole_matches_with_trained_depths() {
    let Some(dir) = std::env::var_os("CHIPZEN_DEPTHS") else {
        println!("CHIPZEN_DEPTHS is not set: nothing checked");
        return;
    };
    let cfg = BotConfig { search: true, search_ms: 60, search_flop_ms: 60, river_iters: 50, seed: 7, ..Default::default() };
    let average = std::env::var("CHIPZEN_AVERAGE").ok();
    let mut bots =
        DepthBots::load(std::path::Path::new(&dir), RaiseCaps([3, 3, 2, 1]), &cfg, average.as_deref()).unwrap();
    println!("decisions by depth: {:?}", matches(&mut bots, 6, 0x5EA5));
    for (bb, bot) in bots.bots().filter(|(_, b)| b.lookup_counts().total() > 0) {
        println!("{bb:>3} bb: {}; {}", bot.lookup_counts(), bot.tracking_counts());
        assert!(bot.lookup_counts().hit_rate() > 0.9, "{bb} bb plays without its blueprint");
    }
}
