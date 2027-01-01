//! `chipzen` — play on <https://chipzen.ai> from this machine.
//!
//! Connects to the lobby with the official SDK and plays every heads-up
//! hold'em match the site sends.  The strategy is one blueprint per stack
//! depth ([`DepthBots`]), as `scripts/train_depths.sh` trains them.
//!
//! ```text
//! CHIPZEN_BOT_ID=... CHIPZEN_EXTBOT_TOKEN=... chipzen [flags]
//!
//!   --depths=DIR       trained depths, DIR/<N>bb/ (default data/depths)
//!   --cap=P,F,T,R      raise caps of the training run (default 3,3,2,1)
//!   --average=G        play the extra average with weight t^G of every depth
//!                      (0 is the one train_depths.sh keeps) instead of the
//!                      training run's own
//!   --no-search        play flop and turn from the blueprint, without search
//!   --max-matches=N    stop after N matches (default: run until stopped)
//!   --log=PATH         append every match's messages as JSON lines
//!                      (default DIR/matches.jsonl)
//!   --threads=N        worker threads (default 16)
//!   --seed=N           random seed (default: the time)
//!   --check            play the SDK's offline test hands and exit: no
//!                      connection, no account needed
//! ```

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chipzen_bot::{
    run_conformance_checks, run_external_cli, Action, Bot, ConformanceSeverity, GameState, RunConformanceOptions,
    RunExternalArgs,
};
use poker_ai::games::blueprint::RaiseCaps;
use poker_ai::play::cards::parse_card;
use poker_ai::play::chipzen::{Answer, Entry, Turn};
use poker_ai::play::{BotConfig, DepthBots, DepthHand};
use poker_ai::util::cli::{strict_flag, validate_flags};
use serde_json::Value;

/// The clock assumed until `match_start` names one: Chipzen's shortest.
const DEFAULT_CLOCK_MS: u64 = 5_000;

/// What all matches of this process share.  One lock: matches can overlap,
/// and two searches at once would each take longer than one after the other.
struct Shared {
    bots: Mutex<DepthBots>,
    /// Matches with a decision due: thinking, or waiting for `bots`.
    due: AtomicU32,
    log: Option<Mutex<std::fs::File>>,
}

impl Shared {
    fn new(bots: DepthBots, log: Option<Mutex<std::fs::File>>) -> Self {
        Self { bots: Mutex::new(bots), due: AtomicU32::new(0), log }
    }
}

/// Counts one decision as due until dropped.
struct Due<'a>(&'a AtomicU32);

impl<'a> Due<'a> {
    fn new(due: &'a AtomicU32) -> Self {
        due.fetch_add(1, Ordering::SeqCst);
        Self(due)
    }
}

impl Drop for Due<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

/// How long to think about a decision that already waited for `waited`, with
/// `due` of them (this one included) to finish one after the other.  Thinking
/// ends at 70% of the clock for all of them; the rest is for the network and the
/// work around a search.  Never more than half the clock, and never less than a
/// twentieth: a solve cut off at once would play almost at random.
fn time_to_think(clock: Duration, waited: Duration, due: u32) -> Duration {
    let left = (clock * 7 / 10).saturating_sub(waited);
    (left / due.max(1)).clamp(clock / 20, clock / 2)
}

/// One match.
struct Player {
    shared: Arc<Shared>,
    clock_ms: u64,
    /// The hand being played, and the action string it must continue.
    hand: Option<(String, DepthHand, String)>,
}

impl Player {
    fn new(shared: Arc<Shared>) -> Self {
        Self { shared, clock_ms: DEFAULT_CLOCK_MS, hand: None }
    }

    fn log(&self, msg: &Value) {
        if let Some(log) = &self.shared.log {
            let mut file = log.lock().unwrap_or_else(|e| e.into_inner());
            let _ = writeln!(file, "{msg}");
        }
    }

    fn learn_clock(&mut self, msg: &Value) {
        if let Some(ms) = msg.get("turn_timeout_ms").and_then(Value::as_u64) {
            self.clock_ms = ms;
        }
    }

    fn answer(&mut self, state: &GameState) -> Result<Answer, String> {
        let asked = Instant::now();
        let shared = self.shared.clone();
        let _due = Due::new(&shared.due);
        let turn = turn(state)?;
        let Some(spot) = turn.spot()? else {
            return Ok(turn.nothing_at_stake());
        };
        let cards = |cs: &[chipzen_bot::Card]| {
            cs.iter().map(|c| parse_card(&format!("{}{}", c.rank, c.suit))).collect::<Result<Vec<u8>, _>>()
        };
        let hole: [u8; 2] = cards(&state.hole_cards)?.try_into().map_err(|_| "not two hole cards")?;
        let board = cards(&state.board)?;

        // A panic in an earlier turn poisons the lock but leaves the bots
        // usable: the hand it broke is dropped below.
        let mut bots = self.shared.bots.lock().unwrap_or_else(|e| e.into_inner());
        let clock = Duration::from_millis(self.clock_ms);
        bots.limit_time(Some(time_to_think(clock, asked.elapsed(), shared.due.load(Ordering::SeqCst))));

        // Go on with the hand only if it continues what we last said.  The
        // server plays for a bot that is late or away; then the hand is read
        // again from its start.
        let id = format!("{}/{}", state.round_id, state.hand_number);
        let mut hand = match self.hand.take() {
            Some((of, hand, said)) if of == id && spot.action.starts_with(&said) => hand,
            _ => bots.start_hand(spot.pos, hole, spot.stakes),
        };
        let incr = bots.act(&mut hand, &spot.action, &board)?;
        let answer = turn.answer(&incr)?;
        self.hand = Some((id, hand, format!("{}{incr}", spot.action)));
        Ok(answer)
    }
}

/// The SDK's state in the translator's terms.
fn turn(state: &GameState) -> Result<Turn, String> {
    let chips = |n: i64| u32::try_from(n).map_err(|_| format!("{n} is not a chip count"));
    let seat = |n: i64| u8::try_from(n).map_err(|_| format!("{n} is not a seat"));
    let [opponent] = state.opponent_stacks[..] else {
        return Err(format!("{} opponents: only heads-up is supported", state.opponent_stacks.len()));
    };
    Ok(Turn {
        my_seat: seat(state.your_seat)?,
        phase: state.phase.clone(),
        my_stack: chips(state.your_stack)?,
        opponent_stack: chips(opponent)?,
        min_raise: chips(state.min_raise)?,
        max_raise: chips(state.max_raise)?,
        valid_actions: state.valid_actions.clone(),
        history: state
            .action_history
            .iter()
            .map(|e| Ok(Entry { seat: seat(e.seat)?, action: e.action.clone(), amount: chips(e.amount.unwrap_or(0))? }))
            .collect::<Result<_, String>>()?,
    })
}

impl Bot for Player {
    fn decide(&mut self, state: &GameState) -> Action {
        // A decision takes seconds; this lets the runtime keep the lobby alive.
        match tokio::task::block_in_place(|| self.answer(state)) {
            Ok(Answer::Fold) => Action::Fold,
            Ok(Answer::Check) => Action::Check,
            Ok(Answer::Call) => Action::Call,
            Ok(Answer::Raise(to)) => Action::Raise(to as u64),
            Err(e) => {
                eprintln!("CANNOT PLAY hand {}: {e} -- checking or folding", state.hand_number);
                self.hand = None;
                if state.valid_actions.iter().any(|a| a == "check") {
                    Action::Check
                } else {
                    Action::Fold
                }
            }
        }
    }

    fn on_match_start(&mut self, msg: &Value) {
        self.learn_clock(msg);
        println!("match {}: {} ms per decision, {}", msg["match_id"], self.clock_ms, msg["game_config"]);
        self.log(msg);
    }

    fn on_reconnected(&mut self, msg: &Value) {
        self.learn_clock(msg);
        self.log(msg);
    }

    fn on_round_result(&mut self, msg: &Value) {
        self.log(msg);
    }

    fn on_decision_latency(&mut self, ms: f64) {
        if ms > 0.8 * self.clock_ms as f64 {
            eprintln!("slow decision: {ms:.0} of {} ms", self.clock_ms);
        }
    }

    fn on_match_end(&mut self, msg: &Value) {
        println!("match over: {msg}");
        self.log(msg);
        let bots = self.shared.bots.lock().unwrap_or_else(|e| e.into_inner());
        for (bb, bot) in bots.bots().filter(|(_, b)| b.lookup_counts().total() > 0) {
            println!("  {bb:>3} bb: {}; {}", bot.lookup_counts(), bot.tracking_counts());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flags = ["depths", "cap", "average", "no-search", "max-matches", "log", "threads", "seed", "check"];
    validate_flags(&args, 1, &flags, 0);
    let has = |name: &str| args.iter().any(|a| a == name);
    let threads = strict_flag(&args, "threads").unwrap_or(16);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().expect("set once");

    let dir: PathBuf = strict_flag(&args, "depths").unwrap_or_else(|| "data/depths".into());
    let clock = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    let cfg = BotConfig {
        search: !has("--no-search"),
        seed: strict_flag(&args, "seed").unwrap_or(clock),
        ..Default::default()
    };
    let caps = strict_flag(&args, "cap").unwrap_or(RaiseCaps([3, 3, 2, 1]));
    if has("--average") {
        fail("--average needs a value, e.g. --average=0");
    }
    let average: Option<String> = strict_flag(&args, "average");
    println!("Loading depths from {} (average {}) ...", dir.display(), average.as_deref().unwrap_or("of the run"));
    let bots = DepthBots::load(&dir, caps, &cfg, average.as_deref()).unwrap_or_else(|e| fail(&e));
    println!("  {:?} bb, flop/turn search {}", bots.depths(), if cfg.search { "on" } else { "off" });

    let check = has("--check");
    let log = (!check).then(|| {
        let path: PathBuf = strict_flag(&args, "log").unwrap_or_else(|| dir.join("matches.jsonl"));
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path);
        Mutex::new(file.unwrap_or_else(|e| fail(&format!("cannot open {}: {e}", path.display()))))
    });
    let shared = Arc::new(Shared::new(bots, log));

    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build().expect("a runtime");
    if check {
        let ok = runtime.block_on(conformance(Player::new(shared)));
        std::process::exit(if ok { 0 } else { 1 });
    }
    let run = RunExternalArgs { max_matches: strict_flag(&args, "max-matches"), ..RunExternalArgs::new() };
    match runtime.block_on(run_external_cli(move || Player::new(shared.clone()), run)) {
        Ok(results) => println!("{} matches played", results.len()),
        Err(e) => fail(&format!("disconnected: {e}")),
    }
}

/// The SDK's scripted hands; whether none failed.
async fn conformance(player: Player) -> bool {
    let options = RunConformanceOptions { timeout: std::time::Duration::from_secs(60) };
    let checks = run_conformance_checks(player, options).await;
    for c in &checks {
        println!("{:?} {}: {}", c.severity, c.name, c.message);
    }
    checks.iter().all(|c| !matches!(c.severity, ConformanceSeverity::Fail))
}

fn fail(why: &str) -> ! {
    eprintln!("{why}");
    std::process::exit(1)
}

#[cfg(test)]
mod tests;
