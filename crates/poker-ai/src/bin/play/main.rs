//! Play the trained bot against **Slumbot** (slumbot.com, heads-up NLHE,
//! 200 bb, blinds 50/100), or measure it locally.
//!
//! Subcommands: `slumbot` (play a match), `chart` (print a strategy chart),
//! `expl` (abstract-game exploitability of the **blueprint**), `lbr`
//! (exploitability lower bound of the **live agent** by local best response —
//! the only measurement here that exercises re-solving), `replay` (what the
//! agent would do in logged spots — see `replay.rs`), `compact` (rewrite an
//! older blueprint strategy file at about a fifth of its size — see
//! `compact.rs`).
//!
//! ```text
//! play slumbot [hands] [flags]
//! play lbr     [hands] [--lbr-seed=S] [bot flags]
//! play replay  --spots=SPOTS.jsonl --out=TRACE.jsonl [bot flags]
//! play river   --log=HANDS.jsonl [--rivers=N] [bot flags]
//!
//!   hands              number of hands to play (default 1000)
//!   --data=DIR         artifact directory (default `data`): needs
//!                      blueprint_holdem.bin + {flop,turn,river}_buckets.bin
//!                      from the SAME training run.  A dense strategy file
//!                      (what `train blueprint --soa` writes) is checked
//!                      against the game these flags build and refused if
//!                      the two do not match
//!   --policy=PATH      blueprint strategy file, overriding
//!                      DATA/blueprint_holdem.bin (the path training writes
//!                      to, so a preserved run needs this)
//!   --stack-bb=N       blueprint stack depth in bb (default 200 — Slumbot's)
//!   --cap=N            blueprint raise cap (default 3 — must match training);
//!                      --cap=P,F,T,R for a per-street-capped blueprint
//!   --no-resolve       blueprint-only (skip the vectorized re-solve entirely,
//!                      including for spots the abstraction lost track of)
//!   --resolve-turn     re-solve the turn (OFF by default: its leaf model
//!                      over-folds — see BotConfig::resolve_turn)
//!   --no-resolve-turn  blueprint on the turn (the default; still accepted)
//!   --resolve-flop     re-solve the flop (OFF by default: its leaf model
//!                      over-folds — see BotConfig::resolve_flop)
//!   --no-resolve-flop  blueprint on the flop (the default; still accepted)
//!   --runout-sample=N  board completions evaluated per iteration at a
//!                      depth-cut leaf, 0 = exact (default 64).  What makes
//!                      turn/flop re-solving affordable: a flop leaf has 1176
//!                      completions, and exact cost 24.6 s/decision
//!   --turn-full-river  turn resolves solve the real river betting instead of
//!                      cutting at the reveal.  Exact, and 798 s/decision —
//!                      an offline reference, not a playable mode
//!   --no-continual     solve every decision unconstrained: no CFV gadget and
//!                      no values carried between a hand's resolves
//!   --river-trusting   the river re-solve as it was before 2026-12-22: rooted
//!                      at our own decision, trusting the blueprint for which
//!                      hands the opponent bets (BotConfig::river_from_reply)
//!   --no-river-gadget  the safe river solve without holding the opponent to
//!                      its blueprint values (BotConfig::river_gadget)
//!   --iters=N          CFR⁺ iterations per river resolve (default 1500)
//!   --turn-iters=N     CFR⁺ iterations per turn/flop resolve (default 500)
//!   --river-cap=N      raise cap inside a resolve, every street (default 3)
//!   --continuations=L  comma-separated turn/flop leaf pot scales, first 0.0
//!                      (default 0.0,0.75,1.5,3.0; a single 0.0 = check-down)
//!   --purify=X         drop action probabilities below X (default 0.1)
//!   --search           flop and turn by depth-limited search with blueprint
//!                      continuation strategies at the leaves (OFF by default;
//!                      results in BotConfig::search);
//!                      --no-search is still accepted
//!   --threads=N        worker threads (default 16, or RAYON_NUM_THREADS):
//!                      halle is shared, so never all of its cores
//!   --search-ms=N      time per turn search in ms (default 2000): the search
//!                      is range-vectorized Linear CFR (resolving::vector_search)
//!                      (flop and turn; --no-search-flop: turn only)
//!   --search-flop-ms=N time per flop search in ms (default 6000)
//!   --search-unsafe    search without the safety gadget (which lets each
//!                      opponent hand take its on-policy blueprint value
//!                      instead, bounding the range as a whole), for
//!                      comparison; needs --search, and not with
//!                      --no-search or --no-resolve
//!   --search-k=K       continuation strategies per player at a leaf, 1-4
//!                      (default 4: blueprint, fold-, call-, raise-biased)
//!   --search-bias=X    how strongly the biased continuations lean (default 5)
//!   --opp-range-floor=X  floor on the likelihood of the opponent's postflop
//!                      actions in its range update (default 0 = plain
//!                      Bayes; 1 = postflop actions do not narrow its range)
//!   --seed=N           sampling seed (default 1)
//!   --log-hands=PATH   write full per-hand histories (final action string,
//!                      both hands, position, board, winnings) as JSONL,
//!                      truncating PATH — the post-mortem feed for
//!                      scripts/analyze_slumbot.py
//!   --token=T          reuse a session token (also persisted to
//!                      DATA/slumbot_token.txt automatically)
//!   --username=U --password=P   log in a registered account instead
//! ```
//!
//! Prints a running bb/100 with a 95% confidence interval and `@wandb` metric
//! lines (compatible with scripts/train_wandb.py), and appends one line per
//! hand to DATA/slumbot_results.csv.

mod chart;
mod compact;
mod duel;
mod expl;
mod lbr;
mod replay;
mod river;
mod slumbot;

use std::path::{Path, PathBuf};

use poker_ai::abstraction::bucket_map::BucketMap;
use poker_ai::games::blueprint::{BlueprintHoldem, RaiseCaps};
use poker_ai::play::{Bot, BotConfig, CompactPolicy};
use poker_ai::util::cli::{flag, strict_flag, validate_flags};

const ABSTRACT_BB: u32 = 2;
const ABSTRACT_SB: u32 = 1;

/// The flags that configure the playing agent ([`build_bot`]) — shared by
/// `slumbot` and `lbr`, which each add their own.
const BOT_FLAGS: &[&str] = &[
    "data", "policy", "stack-bb", "cap", "no-resolve", "resolve-turn", "no-resolve-turn", "resolve-flop", "no-resolve-flop",
    "turn-full-river", "runout-sample", "no-continual", "iters", "turn-iters", "river-cap",
    "continuations", "purify", "opp-range-floor", "search", "no-search", "search-k", "search-bias",
    "search-debug", "search-ms", "search-flop-ms", "search-unsafe", "no-search-flop", "seed",
    "river-trusting", "no-river-gadget",
];

/// The flags in [`BOT_FLAGS`] that are on/off switches, read by exact match
/// (`a == "--name"`): a new switch goes in both lists, which the
/// `switches_are_bot_flags` test and `validate`'s check keep honest.
const SWITCHES: &[&str] = &[
    "no-resolve", "resolve-turn", "no-resolve-turn", "resolve-flop", "no-resolve-flop", "turn-full-river", "no-continual",
    "search", "no-search", "search-debug", "search-unsafe", "no-search-flop",
    "river-trusting", "no-river-gadget",
];

/// `--cap=N` or `--cap=P,F,T,R` (default 3).  Unlike [`flag`], a value that
/// does not parse exits: a silently defaulted cap loads a differently shaped
/// game, and the only symptom is a collapsed lookup hit rate.
fn cap_flag(args: &[String]) -> RaiseCaps {
    strict_flag(args, "cap").unwrap_or(RaiseCaps::uniform(3))
}

/// Reject unknown flags and stray positionals (shared with the other binaries),
/// plus the one value-bearing flag that would silently misbehave: a bare
/// `--log-hands out.jsonl` drops the path on the floor and logs elsewhere.
fn validate(args: &[String], allowed: &[&str], positionals: usize) {
    validate_flags(args, 2, allowed, positionals);
    // Switches are read by exact match, so `--search-unsafe=1` would pass
    // the name check above and then be silently ignored.
    if let Some(a) = args.iter().find(|a| {
        SWITCHES.iter().any(|s| a.strip_prefix("--").and_then(|b| b.strip_prefix(s)).is_some_and(|r| r.starts_with('=')))
    }) {
        eprintln!("`{a}`: this flag is a switch and takes no value");
        std::process::exit(2);
    }
    if args.iter().any(|a| a == "--log-hands") {
        eprintln!("--log-hands needs a path: --log-hands=data/hands.jsonl");
        std::process::exit(2);
    }
}

/// The optional `[hands]` positional after the subcommand (default 1000).
fn hands_arg(args: &[String]) -> u64 {
    args.get(2).filter(|a| !a.starts_with("--")).and_then(|s| s.parse().ok()).unwrap_or(1000)
}

/// Path to the blueprint strategy: `--policy=PATH`, else `DIR/blueprint_holdem.bin`.
fn policy_path(args: &[String], dir: &Path) -> PathBuf {
    flag::<String>(args, "policy")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("blueprint_holdem.bin"))
}

/// Load the blueprint strategy named by [`policy_path`], exiting if it cannot
/// be read.
fn load_policy(args: &[String], dir: &Path) -> CompactPolicy {
    let path = policy_path(args, dir);
    println!("Loading blueprint strategy {} ...", path.display());
    let policy = CompactPolicy::load(&path).unwrap_or_else(|e| {
        eprintln!("cannot load {}: {e}", path.display());
        std::process::exit(1);
    });
    println!(
        "  {} info sets, {} in memory ({})",
        policy.len(),
        fmt_bytes(policy.resident_bytes()),
        if policy.is_dense() { "dense" } else { "hashed keys — `play compact` rewrites it at about a fifth the size" }
    );
    policy
}

/// A byte count as MB below a gigabyte, GB from there.
fn fmt_bytes(bytes: usize) -> String {
    if bytes < 1_000_000_000 {
        format!("{:.0} MB", bytes as f64 / 1e6)
    } else {
        format!("{:.2} GB", bytes as f64 / 1e9)
    }
}

/// The abstract game and the blueprint strategy trained on it, paired: the
/// one way a `play` command gets either.  A dense strategy file fixes what
/// the game's info keys must be and which table layout it must have
/// ([`CompactPolicy::bind`]); a game that does not match exits here, with
/// the reason, instead of playing from the wrong rows.
fn load_blueprint(args: &[String], dir: &Path, stack_bb: u32, cap: RaiseCaps) -> (BlueprintHoldem, CompactPolicy) {
    println!("Loading abstraction from {} ({stack_bb}bb, cap-{cap})", dir.display());
    let game = load_game(dir, stack_bb, cap);
    let policy = load_policy(args, dir);
    match policy.bind(game) {
        Ok(game) => (game, policy),
        Err(e) => {
            eprintln!("cannot play {} with this game: {e}", policy_path(args, dir).display());
            std::process::exit(1);
        }
    }
}

/// Worker threads when neither `--threads` nor `RAYON_NUM_THREADS` says:
/// the searches run on a shared server, where taking all 128 cores starves
/// everyone else (`nice` only lowers priority).
const DEFAULT_THREADS: usize = 16;

fn main() {
    let mut args: Vec<String> = std::env::args().collect();
    // `--threads=N` caps the worker pool for every subcommand (searches,
    // resolves); taken out here so the subcommands' flag checks never see it.
    let threads = args.iter().find_map(|a| a.strip_prefix("--threads=").map(str::to_owned));
    args.retain(|a| !a.starts_with("--threads="));
    let threads = match threads {
        Some(t) => t.parse::<usize>().ok().filter(|&n| n > 0).unwrap_or_else(|| {
            eprintln!("--threads wants a positive number, got {t:?}");
            std::process::exit(2)
        }),
        None if std::env::var_os("RAYON_NUM_THREADS").is_some() => 0, // rayon reads it
        None => DEFAULT_THREADS,
    };
    if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    }
    match args.get(1).map(String::as_str) {
        Some("slumbot") => slumbot::run(&args),
        Some("chart") => chart::run(&args),
        Some("compact") => compact::run(&args),
        Some("duel") => duel::run(&args),
        Some("expl") => expl::run(&args),
        Some("lbr") => lbr::run(&args),
        Some("replay") => replay::run(&args),
        Some("river") => river::run(&args),
        _ => {
            eprintln!(
                "usage: play slumbot [hands] | duel [pairs] [--vs=\"FLAGS\"] | chart | expl | lbr [hands] | replay --spots=PATH --out=PATH | river --log=PATH | compact  [flags]\n\
                 see the header of src/bin/play/main.rs"
            );
            std::process::exit(2);
        }
    }
}

/// Load the abstract game exactly as it was trained (same stack, cap, and
/// bucket maps) — key compatibility with `data/blueprint_holdem.bin` depends
/// on all three.
fn load_game(dir: &Path, stack_bb: u32, cap: RaiseCaps) -> BlueprintHoldem {
    let mut game =
        BlueprintHoldem::new(stack_bb * ABSTRACT_BB, ABSTRACT_BB, ABSTRACT_SB, 0).with_raise_caps(cap);
    for (street, name) in ["flop_buckets.bin", "turn_buckets.bin", "river_buckets.bin"]
        .iter()
        .enumerate()
    {
        let path = dir.join(name);
        match BucketMap::load(&path) {
            Ok(map) => {
                println!("  {}: {} buckets loaded from {}", ["flop", "turn", "river"][street], map.num_buckets(), path.display());
                game = game.with_street_bucket(street, map);
            }
            Err(e) => {
                eprintln!(
                    "WARNING: no bucket map at {} ({e}) — keys will not match a bucketed blueprint",
                    path.display()
                );
            }
        }
    }
    game
}

/// `--search-unsafe` only means something to a bot that searches:
/// anywhere else it would do nothing, and a safe-vs-unsafe
/// comparison would measure nothing.  Exits naming the flag in the way.
/// Separate from [`build_bot`] so `duel` can check both bots before loading
/// either blueprint.
fn check_search_flags(args: &[String]) {
    let has = |name: &str| args.iter().any(|a| a == name);
    if !has("--search-unsafe") {
        return;
    }
    let blocker = if !has("--search") {
        Some("it needs --search")
    } else if has("--no-search") {
        Some("--no-search turns the search off")
    } else if has("--no-resolve") {
        Some("--no-resolve turns the search off")
    } else {
        None
    };
    if let Some(why) = blocker {
        eprintln!("--search-unsafe only affects the flop/turn search: {why}");
        std::process::exit(2);
    }
}

/// Build the playing agent from the shared flags — the setup `slumbot` and
/// `lbr` both need, kept in one place so the two commands cannot drift into
/// configuring different bots and producing incomparable numbers.
fn build_bot(args: &[String], dir: &Path) -> Bot {
    check_search_flags(args);
    let stack_bb: u32 = flag(args, "stack-bb").unwrap_or(200);
    let cap = cap_flag(args);
    let continuations: Vec<f64> = flag::<String>(args, "continuations")
        .map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect::<Vec<f64>>())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![0.0, 0.75, 1.5, 3.0]);
    let no_resolve = args.iter().any(|a| a == "--no-resolve");
    let cfg = BotConfig {
        resolve_river: !no_resolve,
        resolve_turn: !no_resolve
            && args.iter().any(|a| a == "--resolve-turn")
            && !args.iter().any(|a| a == "--no-resolve-turn"),
        resolve_flop: !no_resolve
            && args.iter().any(|a| a == "--resolve-flop")
            && !args.iter().any(|a| a == "--no-resolve-flop"),
        river_iters: flag(args, "iters").unwrap_or(1_500),
        turn_iters: flag(args, "turn-iters").unwrap_or(500),
        river_cap: flag(args, "river-cap").unwrap_or(3),
        continuations,
        turn_full_river: args.iter().any(|a| a == "--turn-full-river"),
        runout_sample: flag(args, "runout-sample").unwrap_or(64),
        continual: !args.iter().any(|a| a == "--no-continual"),
        resolve_desynced: !no_resolve,
        river_from_reply: !args.iter().any(|a| a == "--river-trusting"),
        river_gadget: !args.iter().any(|a| a == "--river-trusting" || a == "--no-river-gadget"),
        purify: flag(args, "purify").unwrap_or(0.1),
        opp_range_floor: strict_flag(args, "opp-range-floor").unwrap_or(0.0),
        search: !no_resolve
            && args.iter().any(|a| a == "--search")
            && !args.iter().any(|a| a == "--no-search"),
        search_ms: strict_flag(args, "search-ms").unwrap_or(2_000),
        search_flop_ms: strict_flag(args, "search-flop-ms").unwrap_or(6_000),
        search_safe: !args.iter().any(|a| a == "--search-unsafe"),
        search_flop: !args.iter().any(|a| a == "--no-search-flop"),
        search_continuations: strict_flag(args, "search-k").unwrap_or(4usize).clamp(1, 4),
        search_bias: strict_flag(args, "search-bias").unwrap_or(5.0),
        search_debug: args.iter().any(|a| a == "--search-debug"),
        seed: flag(args, "seed").unwrap_or(1),
    };

    let (game, policy) = load_blueprint(args, dir, stack_bb, cap);
    let resolve_state = |on: bool, iters: u64| {
        if on {
            format!("on ({iters} iters, cap {})", cfg.river_cap)
        } else {
            "off".into()
        }
    };
    println!(
        "  resolve — river: {}, turn: {}, flop: {}",
        resolve_state(cfg.resolve_river, cfg.river_iters),
        resolve_state(cfg.resolve_turn, cfg.turn_iters),
        resolve_state(cfg.resolve_flop, cfg.turn_iters),
    );
    if cfg.search {
        println!(
            "  {}: vectorized search, {} ms, K={} (bias {})",
            if cfg.search_flop { "flop/turn" } else { "turn" },
            if cfg.search_flop {
                format!("{}/{}", cfg.search_flop_ms, cfg.search_ms)
            } else {
                cfg.search_ms.to_string()
            },
            cfg.search_continuations,
            cfg.search_bias
        );
    }
    if cfg.resolve_turn || cfg.resolve_flop {
        println!("  continuations (K={}): {:?}", cfg.continuations.len(), cfg.continuations);
    }
    Bot::new(game, policy, cfg)
}

#[cfg(test)]
mod tests {
    use super::{BOT_FLAGS, SWITCHES};

    /// `SWITCHES` is a hand-kept subset of `BOT_FLAGS`: every switch must be
    /// a bot flag, and every bot flag `build_bot` reads by exact match
    /// (`a == "--name"`) must be listed as a switch, or `--name=1` would
    /// pass `validate` and be ignored.
    #[test]
    fn switches_are_bot_flags() {
        for s in SWITCHES {
            assert!(BOT_FLAGS.contains(s), "switch `{s}` is not in BOT_FLAGS");
        }
        let src = include_str!("main.rs");
        for f in BOT_FLAGS {
            let exact = format!("a == \"--{f}\"");
            if src.contains(&exact) {
                assert!(SWITCHES.contains(f), "`--{f}` is read as a switch but missing from SWITCHES");
            }
        }
    }
}
