//! The full heads-up NLHE blueprint trainer — the production run.
//!
//! Loads the `cluster`-built card abstraction, caps the betting abstraction,
//! and trains on either the HashMap or the flat SoA store (the latter with the
//! lock-free atomic path for many-core boxes).  Checkpoints every chunk so a
//! multi-hour run survives interruption.

use std::path::Path;

use poker_ai::abstraction::bucket_map::BucketMap;
use poker_ai::games::blueprint::{BlueprintHoldem, RaiseCaps};
use poker_ai::play::policy::{write_dense_policy, write_policy};
use poker_ai::solver::variant::Variant;
use poker_ai::solver::dcfr::{Averaging, Discount};
use poker_ai::solver::mccfr::Mccfr;
use poker_ai::solver::pruning::SampledPruning;

use poker_ai::util::cli::strict_flag;

use crate::harness::{run_chunked, CursorTrainer, SoaMode, SoaTrainer};
use crate::{data_dir, emit_metric, parse_cadence, BIG_BLIND, SMALL_BLIND};

/// `--cap=N` (every street) or `--cap=P,F,T,R` (per street), default 1.  A
/// value that does not parse exits rather than silently training cap-1.
fn parse_caps(args: &[String]) -> RaiseCaps {
    strict_flag(args, "cap").unwrap_or(RaiseCaps::uniform(1))
}

/// The solver stack's name in the run header and W&B config, read from the
/// solver itself so a resumed run reports the checkpoint's configuration
/// rather than the command line's.
fn solver_label(variant: Variant, baseline: bool) -> String {
    let base = if baseline { "+baseline" } else { "" };
    match variant {
        Variant::Dcfr(d) => format!("DCFR{base}({d})"),
        Variant::Vanilla => format!("CFR{base}"),
    }
}

/// A resumed run keeps the checkpoint's solver configuration, whatever the
/// command line says — the table either has a baseline array or it does not.
/// Say so, rather than let `--no-baseline` look like it took effect.
fn warn_if_baseline_differs(requested: bool, checkpoint: bool) {
    if requested != checkpoint {
        eprintln!(
            "note: the checkpoint was trained {} the baseline and the run continues that way; \
             the flag only applies to a fresh run",
            if checkpoint { "with" } else { "without" }
        );
    }
}

/// `--discount=α,β,γ`, `None` when the flag is absent (a fresh run then uses
/// DCFR's (1.5, 0, 2)).  A value that does not parse exits rather than
/// silently training the default.
fn parse_discount(args: &[String]) -> Option<Discount> {
    strict_flag(args, "discount")
}

/// The same for the schedule: a resumed run keeps the checkpoint's.  Only a
/// `--discount` actually given can disagree with it.
fn warn_if_discount_differs(requested: Option<Discount>, checkpoint: Variant) {
    let Some(requested) = requested else { return };
    let same = match checkpoint {
        Variant::Dcfr(d) => d.to_string() == requested.to_string(),
        Variant::Vanilla => false,
    };
    if !same {
        eprintln!(
            "note: the checkpoint was trained with {checkpoint:?} and the run continues that way; \
             --discount={requested} only applies to a fresh run"
        );
    }
}

/// `--prune=BB`: the regret threshold, `None` when the flag is absent.
fn parse_prune(args: &[String]) -> Option<f64> {
    if args.iter().any(|a| a == "--prune") {
        refuse("--prune needs a threshold in big blinds, e.g. --prune=2000");
    }
    let threshold: f64 = strict_flag(args, "prune")?;
    if !(threshold > 0.0 && threshold.is_finite()) {
        refuse("--prune takes a positive number of big blinds");
    }
    Some(threshold)
}

/// `--also-average=γ[@FROM],...`: averages kept beside the schedule's own.
fn parse_averages(args: &[String]) -> Vec<Averaging> {
    if args.iter().any(|a| a == "--also-average") {
        refuse("--also-average needs a list, e.g. --also-average=1,0@1000000000");
    }
    let list: Option<String> = strict_flag(args, "also-average");
    let averages: Vec<Averaging> = list
        .iter()
        .flat_map(|l| l.split(','))
        .map(|a| a.parse().unwrap_or_else(|e: String| refuse(&format!("--also-average: {e}"))))
        .collect();
    // Two of a kind would be exported to one file.
    if averages.iter().enumerate().any(|(i, a)| averages[..i].contains(a)) {
        refuse("--also-average names an average twice");
    }
    averages
}

/// Where an extra average's strategy goes, beside `blueprint_holdem.bin`.
fn average_file(a: Averaging) -> String {
    format!("blueprint_holdem.avg-{}.bin", a.to_string().replace('@', "-from-"))
}

fn refuse(why: &str) -> ! {
    eprintln!("{why}");
    std::process::exit(2);
}

/// The `raise_cap` W&B config value: a number for a uniform cap, as every
/// earlier run logged it, and a string for per-street caps.
fn cap_metric(cap: RaiseCaps) -> String {
    let text = cap.to_string();
    if text.contains(',') {
        format!("{text:?}")
    } else {
        text
    }
}

/// Build the blueprint game at `stack` chips and `cap` raises/street, with every
/// per-street `{flop,turn,river}_buckets.bin` map found in `dir`
/// attached (a missing map leaves that street unabstracted — correct, but its
/// info sets won't plateau, which is the signal that the abstraction is needed).
pub fn load_blueprint_game(dir: &Path, stack: u32, cap: RaiseCaps, verbose: bool) -> BlueprintHoldem {
    let mut game = BlueprintHoldem::new(stack, BIG_BLIND, SMALL_BLIND, 0).with_raise_caps(cap);
    for (street, name) in [(0usize, "flop"), (1, "turn"), (2, "river")] {
        let path = dir.join(format!("{name}_buckets.bin"));
        match BucketMap::load(&path) {
            Ok(map) => {
                if verbose {
                    println!("  {name}: {} buckets loaded from {}", map.num_buckets(), path.display());
                }
                game = game.with_street_bucket(street, map);
            }
            Err(_) if verbose => {
                println!("  {name}: no abstraction at {} — street stays unabstracted", path.display());
            }
            Err(_) => {}
        }
    }
    game
}

/// Train the **full heads-up NLHE blueprint** ([`BlueprintHoldem`]) with
/// external-sampling DCFR + the VR-MCCFR baseline, checkpointing each chunk.
/// Card abstraction is loaded from the `cluster`-built
/// `data/{flop,turn,river}_buckets.bin`; betting is capped at `--cap` raises per
/// street (the main lever on memory, see `memory_estimate`).
///
/// ```text
/// train blueprint [iters] [stack_bb] [seed] [flags]
///   --cap=N            raises per street (default 1); --cap=P,F,T,R sets
///                      preflop/flop/turn/river separately
///   --soa              flat SoA regret store (~10× smaller; needs full-coverage
///                      maps + finite cap)
///   --optimistic       predictive regret updates (serial path only; not --soa)
///   --parallel[=BATCH] mini-batch parallel MCCFR (keeps the baseline)
///   --discount=A,B,G   DCFR schedule (α,β,γ), default 1.5,0,2; a resumed
///                      run keeps its checkpoint's
///   --no-baseline      train without the VR-MCCFR control variate: a third
///                      less table memory under --soa (8 instead of 12 bytes
///                      per slot) and fewer memory touches per node, for a
///                      variance reduction `examples/bench_discount.rs` could
///                      not tell from zero at equal iterations
///   --prune=BB         (with --soa --atomic) skip actions whose regret is
///                      more than BB big blinds below zero on 95% of the
///                      iterations, after the first fifth of the run; needs a
///                      --discount with β > 0.  An experiment: it did not pay
///                      on small exact games (`bench_discount prune`) and is
///                      unmeasured at 200 bb.  Not stored in the checkpoint,
///                      so repeat it with --resume
///   --also-average=L   (with --soa, not --parallel) further averages of the same
///                      run, comma-separated: G weighs iteration t by t^G, and
///                      G@N counts only what comes after iteration N.  Each
///                      costs 4 bytes per slot and is saved as
///                      blueprint_holdem.avg-*.bin for `play --policy=`
///   --resume           continue from blueprint_holdem[_soa].ckpt
///   --chunk=N          iterations per progress line + checkpoint (default ~1%)
///   --data=DIR         artifact directory (default `data/`)
/// ```
///
/// Exploitability is NOT measured in-loop; measure the trained artifact with
/// `play expl`.
pub fn run_blueprint(args: &[String]) {
    if args.iter().any(|a| a == "--soa") {
        run_blueprint_soa(args);
        return;
    }
    if parse_prune(args).is_some() {
        refuse("--prune needs --soa --atomic");
    }
    if !parse_averages(args).is_empty() {
        refuse("--also-average needs --soa");
    }
    let nums: Vec<&String> = args[2..].iter().filter(|a| !a.starts_with("--")).collect();
    let iters: u64 = nums.first().and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
    let stack_bb: u32 = nums.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let seed: u64 = nums.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let stack = stack_bb * BIG_BLIND;

    let flag = |name: &str| args.iter().any(|a| a == name);
    let cap = parse_caps(args);
    let parallel_batch = args.iter().find_map(|a| {
        a.strip_prefix("--parallel")
            .map(|rest| rest.strip_prefix('=').and_then(|b| b.parse().ok()).unwrap_or(256))
    });
    let optimistic = flag("--optimistic");
    let resume = flag("--resume");
    let baseline = !flag("--no-baseline");
    let discount = parse_discount(args);

    let dir = data_dir(args);
    std::fs::create_dir_all(&dir).expect("create data directory");
    let ckpt_path = dir.join("blueprint_holdem.ckpt");

    let solver = if resume && ckpt_path.exists() {
        let game = load_blueprint_game(&dir, stack, cap, true);
        let s = Mccfr::load_checkpoint(&ckpt_path, game).expect("load checkpoint");
        println!("Resuming from {} at iteration {}", ckpt_path.display(), s.iterations());
        warn_if_baseline_differs(baseline, s.uses_baseline());
        warn_if_discount_differs(discount, s.variant());
        s
    } else {
        let game = load_blueprint_game(&dir, stack, cap, true);
        let discount = discount.unwrap_or(Discount::RECOMMENDED);
        let mut s = Mccfr::with_seed(game, Variant::Dcfr(discount), seed);
        if baseline {
            s = s.with_baseline();
        }
        // Optimistic is serial-only: it composes poorly with batch staleness.
        if parallel_batch.is_none() && optimistic {
            s = s.with_optimistic();
        }
        s
    };

    // From the solver, not the flags: a resumed run keeps the checkpoint's.
    let mut features =
        vec![solver_label(solver.variant(), solver.uses_baseline()), format!("cap={cap}")];
    if optimistic {
        features.push("optimistic".into());
    }
    if let Some(b) = parallel_batch {
        features.push(format!("parallel(batch={b})"));
    }
    let feat = features.join("+");
    println!(
        "Training heads-up NLHE blueprint: {iters} iters, {stack_bb}bb stacks, seed {seed} [{feat}]"
    );

    emit_metric(
        "wandb-config",
        &[
            ("mode", "\"blueprint\"".into()),
            ("iters", iters.to_string()),
            ("stack_bb", stack_bb.to_string()),
            ("seed", seed.to_string()),
            ("raise_cap", cap_metric(cap)),
            ("resume", resume.to_string()),
            ("features", format!("{feat:?}")),
        ],
    );

    let mut trainer = CursorTrainer { solver, parallel_batch, expl: None };
    run_chunked(&mut trainer, iters, &parse_cadence(args, iters), &ckpt_path);

    // Persist the deployable average strategy as f32 (halves the footprint),
    // streamed rather than buffered — see `play::policy::write_policy`.
    let path = dir.join("blueprint_holdem.bin");
    let avg = trainer.solver.average_strategy();
    let n = write_policy(
        &path,
        avg.into_iter().map(|(k, v)| (k, v.into_iter().map(|x| x as f32).collect())),
    )
    .expect("write strategy");
    println!("Saved {n} info sets -> {}", path.display());
}

/// Train the heads-up NLHE blueprint with the **flat SoA regret store** instead
/// of the `HashMap` — the ~10×-smaller table that lets the cap-2
/// abstraction fit a 128 GB box.  Needs a finite `--cap` and full-coverage
/// `data/{flop,turn,river}_buckets.bin` (the dense index has one slot per
/// `(sequence, bucket)`); the game's [`BlueprintHoldem::with_indexing`] enforces
/// both.  DCFR + the VR-MCCFR baseline; `--parallel` keeps the baseline.
/// `--optimistic` is not available on this path (the SoA solver carries no
/// momentum accumulator — it stayed off to keep the store minimal).
pub fn run_blueprint_soa(args: &[String]) {
    use poker_ai::solver::mccfr::SoaMccfr;

    let nums: Vec<&String> = args[2..].iter().filter(|a| !a.starts_with("--")).collect();
    let iters: u64 = nums.first().and_then(|s| s.parse().ok()).unwrap_or(1_000_000);
    let stack_bb: u32 = nums.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let seed: u64 = nums.get(2).and_then(|s| s.parse().ok()).unwrap_or(1);
    let stack = stack_bb * BIG_BLIND;

    let cap = parse_caps(args);
    let parallel_batch = args.iter().find_map(|a| {
        a.strip_prefix("--parallel")
            .map(|rest| rest.strip_prefix('=').and_then(|b| b.parse().ok()).unwrap_or(256))
    });
    // Lock-free atomic training (`--atomic[=THREADS]`): the many-core path —
    // near-linear scaling, NOT bit-deterministic (see SoaMccfr::train_atomic).
    // Takes precedence over --parallel.
    let atomic_threads: Option<usize> = args.iter().find_map(|a| {
        a.strip_prefix("--atomic").map(|rest| {
            rest.strip_prefix('=').and_then(|n| n.parse().ok()).unwrap_or_else(|| {
                std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
            })
        })
    });
    let resume = args.iter().any(|a| a == "--resume");
    let baseline = !args.iter().any(|a| a == "--no-baseline");
    let discount = parse_discount(args);

    let mode = SoaMode::from_flags(atomic_threads, parallel_batch);
    let prune = parse_prune(args);
    if prune.is_some() && atomic_threads.is_none() {
        refuse("--prune needs --atomic");
    }
    let averages = parse_averages(args);
    if !averages.is_empty() && matches!(mode, SoaMode::Parallel(_)) {
        refuse("--also-average works with --atomic or serial training, not --parallel");
    }

    let dir = data_dir(args);
    std::fs::create_dir_all(&dir).expect("create data directory");
    let ckpt_path = dir.join("blueprint_holdem_soa.ckpt");

    let solver = if resume && ckpt_path.exists() {
        let game = load_blueprint_game(&dir, stack, cap, true).with_indexing();
        let s = SoaMccfr::load_checkpoint(&ckpt_path, game).unwrap_or_else(|e| {
            // Not a panic: the likeliest cause is a flag that differs from
            // the interrupted run's, and the message says which kind.
            eprintln!("cannot resume: {e}");
            std::process::exit(1);
        });
        println!("Resuming from {} at iteration {}", ckpt_path.display(), s.iterations());
        warn_if_baseline_differs(baseline, s.uses_baseline());
        warn_if_discount_differs(discount, s.variant());
        if s.extra_averages() != averages {
            // Not a note: an average cannot be started in the middle of a run,
            // and one dropped from the flags would still cost its memory.
            let kept: Vec<String> = s.extra_averages().iter().map(|a| a.to_string()).collect();
            refuse(&format!("the checkpoint keeps the averages [{}]: resume with the same --also-average", kept.join(",")));
        }
        s
    } else {
        let game = load_blueprint_game(&dir, stack, cap, true).with_indexing();
        let discount = discount.unwrap_or(Discount::RECOMMENDED);
        let s = SoaMccfr::with_seed(game, Variant::Dcfr(discount), seed).with_extra_averages(&averages);
        if baseline {
            s.with_baseline()
        } else {
            s
        }
    };
    let solver = match prune {
        Some(_) if !solver.variant().accumulates_negative_regret() => {
            refuse("--prune does nothing under this discount schedule (beta = 0): train with e.g. --discount=1.5,0.5,2")
        }
        Some(threshold) => solver.with_atomic_pruning(SampledPruning { threshold, start: iters / 5 }),
        None => solver,
    };
    // From the solver, not the flags: a resumed run keeps the checkpoint's.
    let feat = format!(
        "{}+cap={cap}+soa+{}{}{}",
        solver_label(solver.variant(), solver.uses_baseline()),
        mode.label(),
        prune.map(|t| format!("+prune({t}bb)")).unwrap_or_default(),
        averages.iter().map(|a| format!("+avg({a})")).collect::<String>()
    );
    println!(
        "Training heads-up NLHE blueprint (SoA store): {iters} iters, {stack_bb}bb stacks, seed {seed} [{feat}]"
    );
    println!(
        "Flat table: {} info sets, {} bytes/info set (vs ~350 for the HashMap Node)",
        solver.capacity(),
        solver.bytes_per_info_set()
    );

    emit_metric(
        "wandb-config",
        &[
            ("mode", "\"blueprint-soa\"".into()),
            ("iters", iters.to_string()),
            ("stack_bb", stack_bb.to_string()),
            ("seed", seed.to_string()),
            ("raise_cap", cap_metric(cap)),
            ("info_sets", solver.capacity().to_string()),
            ("resume", resume.to_string()),
            ("features", format!("{feat:?}")),
        ],
    );

    let mut trainer = SoaTrainer { solver, mode };
    run_chunked(&mut trainer, iters, &parse_cadence(args, iters), &ckpt_path);
    let solver = trainer.solver;

    // Export the deployable average strategy in the dense policy format: one
    // u16 probability per table slot, in the table's own order, so the file
    // needs no key per info set (`play::policy`) — about a fifth of the
    // hashed-key artifact the HashMap path writes, on disk and in `play`'s
    // memory.  `play` pairs it with a game laid out like this one, i.e. the
    // same --cap, stack depth and bucket maps.
    //
    // Streamed, never materialized: the table is still resident here, and
    // this is the one moment in the run where dying costs the most.
    let path = dir.join("blueprint_holdem.bin");
    let n = write_dense_policy(&path, solver.layout(), |at, out| solver.average_strategy_into(at, out))
        .expect("write strategy");
    println!("Saved {n} info sets -> {} (dense policy, {} slots)", path.display(), solver.layout().total_slots());
    for (which, &a) in averages.iter().enumerate() {
        let path = dir.join(average_file(a));
        let n = write_dense_policy(&path, solver.layout(), |at, out| solver.extra_average_strategy_into(which, at, out))
            .expect("write strategy");
        println!("Saved {n} info sets -> {} (average {a})", path.display());
    }
}

