# Poker AI

A heads-up No-Limit Texas Hold'em agent written from scratch in Rust. It follows
the Libratus / Pluribus recipe: train a coarse **blueprint strategy** offline by
self-play, then sharpen it **at the table** by solving the actual situation in
front of it.

It plays [Slumbot](https://www.slumbot.com), the standard public benchmark bot, at
200 big blinds. With flop and turn search it scored **−6.8 ± 22.0 bb/100** over
20,000 hands: a small loss, not statistically distinguishable from break-even.
[docs/summary.md](docs/summary.md) has every result and its caveats.

| Street | How a move is chosen |
|---|---|
| Preflop | look up the blueprint |
| Flop, turn | look up the blueprint, or run a depth-limited search with `--search` |
| River | re-solve the real pot, stacks and bets over all 1326 hands per player |

No strategy rule is hand-written: play comes from training and search only.

## Quick start

You need a Rust toolchain; the analysis scripts also need Python 3. This trains a
20 bb push/fold strategy, which needs no card abstraction, in about a minute on a
laptop:

```bash
cargo run --release --bin train -- 3000000 20 1
```

It prints its exploitability as it goes (about 36 mbb/hand at the end), then a
13×13 chart of the hands the small blind should shove, and saves the strategy to
`data/blueprint_pushfold.bin`. Most of the minute is the exploitability
measurement; add `--expl-every=100` to measure only at the start and the end.

## Training and playing the full game

The real blueprint takes a server: about 20 GB of memory and days of compute.
`scripts/retrain.sh` runs the whole pipeline with the current production settings,
skips steps that are already done, and resumes after an interruption:

```bash
cargo build --release
WAIT_LOAD=0 ./scripts/retrain.sh        # writes to data/bp_menu/
```

| Step | Command it runs | Time (32 threads) |
|---|---|---|
| 1. Group similar hands into buckets | `cluster` | 5–8 h |
| 2. Train 10 billion iterations | `train blueprint` | 1.5–2 days |
| 3. Print the preflop strategy | `play chart` | seconds |
| 4. Measure each average the run kept | `play expl` | hours |

To play the trained blueprint yourself, with flop and turn search:

```bash
cargo run --release --bin play -- slumbot 10000 \
    --data=data/bp_menu --cap=3,3,2,1 --search
```

**`--cap` must match the training run.** `play` assumes 3 when the flag is
missing, `train` assumes 1.

[docs/usage.md](docs/usage.md) covers each step by hand, every command and flag,
and the evaluation tools.

## Checking your changes

```bash
./check.sh          # build, clippy, docs, tests       ~2 min
./check.sh gates    # fast code against slow oracles   ~10 min
./check.sh all      # both
```

Run the first before you stop for the day. Run the gates after touching a solver,
the abstraction or a resolver: they prove the fast production code still agrees
with a slow, obviously correct version of itself. They use 2 threads at background
priority to stay usable on an 8 GB laptop; `NICE=0 ./check.sh gates` runs them at
full speed.

Benchmarks are in neither, because speed has no pass or fail. They are
[listed in the usage guide](docs/usage.md#benchmarks).

## Repository layout

```
crates/poker-core/     game engine: rules, betting, hand evaluation, undo
crates/poker-ai/
  src/abstraction/     which hands count as similar: features, clustering, buckets
  src/games/           push/fold and the full blueprint game
  src/solver/          the CFR trainers and their regret tables
  src/resolving/       solving at the table: river re-solve, flop/turn search
  src/evaluation/      exploitability, best response, local best response
  src/play/            the live bot, bet translation, Slumbot client
  src/validation/      slow reference versions, for checking only
  src/bin/             train, cluster, memory_estimate, play
  examples/            benchmarks
docs/                  see below
scripts/               long runs and match-log analysis
data/                  generated files, not in git
```

Nothing under `validation/` is linked into a shipped binary. See
[Production and validation](docs/architecture.md#production-and-validation).

## Documentation

| Read this | To find out |
|---|---|
| [architecture.md](docs/architecture.md) | how the parts fit together and how the bot decides a move |
| [usage.md](docs/usage.md) | every command, flag, environment variable and script |
| [summary.md](docs/summary.md) | what has been measured, and what has not |
| [options.md](docs/options.md) | why each setting is what it is, and what the alternatives cost |
| [abstraction.md](docs/abstraction.md) | how hands are grouped into buckets |
| [action-abstraction.md](docs/action-abstraction.md) | which bet sizes the blueprint knows |
| [cfr-notes.md](docs/cfr-notes.md) | the solver algorithms and how they are validated |
| [memory-budget.md](docs/memory-budget.md) | what a training run costs in memory |
| [poker-core-deep-dive.md](docs/poker-core-deep-dive.md) | the design of the game engine |

Module-level detail lives in the code: `cargo doc --no-deps --open`.
