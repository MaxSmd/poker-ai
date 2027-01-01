# Usage

Every command, flag, environment variable and script. For why a default is what
it is, see [options.md](options.md).

- [Training pipeline](#training-pipeline)
- [Playing](#playing)
- [Evaluating](#evaluating)
- [Scripts](#scripts)
- [Files in `data/`](#files-in-data)
- [Environment variables](#environment-variables)
- [Benchmarks](#benchmarks)

Conventions shared by all the binaries:

- Flags are written `--name=value`, never `--name value`. Positional arguments
  are numbers. An unknown flag stops the program, so a typo cannot train the
  wrong thing for two days.
- `--data=DIR` (default `data/`) is where files are read and written. Give each
  blueprint its own directory: its strategy only works with its own bucket maps.
- Examples assume `cargo build --release` and run from the repository root. On
  x86-64 Linux the build targets the CPU it runs on
  ([.cargo/config.toml](../.cargo/config.toml)), so build on the machine you
  will use.

## Training pipeline

[`scripts/retrain.sh`](../scripts/retrain.sh) does all of this. By hand:

### 1. Check the size: `memory_estimate`

```bash
POKER_AI_ESTIMATE_PLAYERS=2 POKER_AI_ESTIMATE_STACKS=200 \
POKER_AI_ESTIMATE_CAPS="3;3,3,2,1" \
    ./target/release/memory_estimate 12000 12000 1200
```

The arguments are the flop, turn and river bucket counts (default 1500 1500 3000,
the same as `cluster`). It counts the exact betting tree and prints table memory
with and without the baseline, and the size of the finished strategy. Heads-up
rows take under a second. Do this first: the bucket counts and raise caps decide
whether a run fits. [options.md](options.md#memory) explains the columns.

### 2. Build the card abstraction: `cluster`

```bash
# Production: every board, on a server
POKER_AI_CLUSTER_MEM_GB=8 POKER_AI_RIVER_OCHS=1 \
    ./target/release/cluster 0 1 12000 12000 1200 --data=data/bp_menu

# Laptop: 300 boards per street, enough to try the pipeline without --soa
./target/release/cluster 300 1
```

```
cluster [boards] [seed] [flop_buckets] [turn_buckets] [river_buckets] [--data=DIR]
```

`boards` is the number of boards per street, 0 for all (default 300). The flat
trainer (`--soa`) needs all of them. A street whose equity cache would exceed
`POKER_AI_CLUSTER_MEM_GB` (default 1.5) is skipped; at the default that is the
turn, which needs 2.8 GB.

### 3. Train: `train blueprint`

```bash
./target/release/train blueprint 10000000000 200 1 --cap=3,3,2,1 \
    --soa --atomic=32 --no-baseline --discount=1.5,0.5,2 \
    --also-average=1,0@1000000000 --chunk=200000000 --resume --data=data/bp_menu
```

```
train blueprint [iterations] [stack_bb] [seed] [flags]     defaults: 1000000 20 1
```

| Flag | Meaning |
|---|---|
| `--cap=N` or `--cap=P,F,T,R` | raises allowed per street, for all streets or for preflop, flop, turn and river (default **1**) |
| `--soa` | flat regret table, 10–15 times smaller than the default hash map. Needs every board in step 2 |
| `--atomic[=THREADS]` | with `--soa`: lock-free parallel training, near-linear in cores. Not reproducible bit for bit. Defaults to every core, so set it on a shared machine |
| `--parallel[=BATCH]` | reproducible parallel training; stops gaining at about 7 cores |
| `--no-baseline` | drop the variance-reduction baseline: a third less table, ~20% more nodes per second |
| `--discount=A,B,G` | DCFR schedule (default `1.5,0,2`; production uses `1.5,0.5,2`) |
| `--also-average=G[@N],...` | with `--soa`, not `--parallel`: keep further averages of the same run, weighing iteration t by t^G and counting only what comes after iteration N. 4 bytes per slot each, saved as `blueprint_holdem.avg-*.bin` for `play --policy=`. [Why](options.md#which-average-to-play) |
| `--resume` | continue from the checkpoint in `--data`, if there is one |
| `--chunk=N` | iterations between progress lines and checkpoints (default 1% of the run) |
| `--prune=BB` | experimental, with `--soa --atomic` and β > 0. [Leave it off](options.md#training-refinements) |
| `--optimistic` | experimental, without `--soa` |

An interruption costs at most one chunk. A resumed run keeps the checkpoint's
baseline and discount settings whatever the flags say, and refuses a checkpoint
trained with a different cap, stack or bucket count. Repeat `--prune` when
resuming; it is not stored.

There is no exploitability figure during blueprint training, because sampled
estimates are meaningless on a tree this size. Measure the result with
[`play expl`](#evaluating).

### 4. Look at the result: `play chart`

```bash
./target/release/play chart --cap=3,3,2,1 --data=data/bp_menu
```

Prints the preflop strategy as 13×13 grids: the small blind's opens and the big
blind's response to the smallest one. It takes seconds and shows a broken
blueprint faster than any match.

### Push/fold

```
train [iterations] [stack_bb] [seed] [flags]               defaults: 1000000 20 1
train compare [iterations] [stack_bb] [seed]
```

Without `blueprint`, `train` solves push/fold hold'em, the small game used to test
solver changes. It takes `--soa`, `--atomic`, `--parallel`, `--optimistic`,
`--rbp`, `--resume`, `--chunk` and `--expl-every=N` (measure exploitability every
N chunks, default 10). `--rbp` does nothing at the default discount and says so.
`train compare` prints a before-and-after table of the refinements.

## Playing

```bash
./target/release/play slumbot 10000 --data=data/bp_menu --cap=3,3,2,1 --search \
    --log-hands=data/bp_menu/hands.jsonl
```

Progress lines show the raw and the luck-adjusted result with a 95% confidence
interval, and the **blueprint hit rate**. A hit rate below 90% means the flags do
not match the blueprint and the match measures nothing.

These flags configure the bot. `slumbot`, `duel`, `lbr`, `replay` and `river` all
take them.

**Blueprint**

| Flag | Default | Meaning |
|---|---|---|
| `--data=DIR` | `data` | directory with the strategy and its bucket maps |
| `--policy=PATH` | `DATA/blueprint_holdem.bin` | a different strategy file |
| `--cap=N` or `P,F,T,R` | **3** | must match training |
| `--stack-bb=N` | 200 | must match training |
| `--threads=N` | 16 | worker threads. The river re-solve has its own pool, set by `POKER_AI_RESOLVE_THREADS` |
| `--seed=N` | 1 | seed for the bot's own randomness |
| `--purify=X` | 0.1 | never play an action with probability below X |

**River re-solve** (on by default)

| Flag | Default | Meaning |
|---|---|---|
| `--iters=N` | 1500 | iterations per river solve |
| `--turn-iters=N` | 500 | iterations per flop or turn solve, used only where the blueprint has no matching node |
| `--river-cap=N` | 3 | raises allowed inside a solve, on any street. A bet we are facing does not count |
| `--river-trusting` | off | the solve as it was before 2026-12-22, for comparison |
| `--no-river-gadget` | off | do not hold the opponent to its blueprint values |
| `--no-continual` | off | solve each decision on its own, with no gadget at all |
| `--continuations=L` | `0.0,0.75,1.5,3.0` | leaf pot scales for the flop and turn solve |
| `--runout-sample=N` | 64 | boards sampled per leaf in that solve; 0 is exact |
| `--opp-range-floor=X` | 0 | limits how far one postflop action narrows the opponent's range |
| `--no-resolve` | off | blueprint only; also turns the search off |

**Flop and turn search** (off by default)

| Flag | Default | Meaning |
|---|---|---|
| `--search` | off | search flop and turn decisions |
| `--search-flop-ms=N` | 6000 | time per flop decision |
| `--search-ms=N` | 2000 | time per turn decision |
| `--no-search-flop` | off | search the turn only |
| `--no-search` | – | accepted for old scripts; search is already off by default |
| `--search-unsafe` | off | drop the safety gadget, for comparison |
| `--search-k=K` | 4 | continuation strategies per player at a leaf, 1–4 |
| `--search-bias=X` | 5 | how strongly those continuations lean |
| `--search-debug` | off | print an account of every search to stderr |

`slumbot` also takes `--log-hands=PATH` (one JSON object per hand; overwrites
PATH), `--token=T`, and `--username=U --password=P`. A password given as a flag is
visible to other users of the machine in the process list.

### Chipzen: changing stacks and blinds

[Chipzen](https://chipzen.ai) matches start 100 bb deep, the blinds rise every 20
hands, and play goes on until one bot has all the chips. One blueprint knows one
depth, so this takes several:

```bash
BUCKETS_FROM=data/bp_fine ./scripts/train_depths.sh     # writes data/depths/<N>bb/
cargo build --release -p chipzen                        # not part of a plain build
./target/release/chipzen --check                        # offline: loads every depth, tests the handshake
CHIPZEN_BOT_ID=... CHIPZEN_EXTBOT_TOKEN=... ./target/release/chipzen
```

Each hand is played with the trained depth nearest to the shorter stack. Bets are
translated in pot fractions as against Slumbot, and the river is solved at the real
stacks. Flop and turn search is on. A move takes at most about half the match's clock,
and less when other matches are waiting for theirs. The bot must be connected when a match starts; the client reconnects by itself. Every depth is
trained with [two averages](options.md#which-average-to-play), and `--average=0` plays the
uniform one; `<N>bb/summary.txt` has the exploitability of both. The flags are in
the header of [`main.rs`](../crates/chipzen/src/main.rs).

`--check` does not test the play. For that, before a season, play whole matches
against random moves, with the trained depths and Chipzen's rules:

```bash
CHIPZEN_DEPTHS=$PWD/data/depths cargo test --release -p poker-ai --lib trained_depths -- --ignored --nocapture
```

It fails on an illegal move or if a depth is played without its blueprint. It does
not say how strong the bot is. `CHIPZEN_AVERAGE=0` checks the uniform average.

### Older strategy files

Strategies trained without `--soa`, or before the dense format, are about five
times larger. `play` reads both. To convert one:

```bash
./target/release/play compact --cap=2 --data=DIR     # writes DIR/blueprint_holdem_dense.bin
```

It checks every entry against the original and leaves the original alone.
`--out=PATH` changes the destination. It needs both versions in memory at once:
about 19 GB for a 595M-info-set blueprint.

## Evaluating

Matches are noisy: about ±22 bb/100 after 20,000 hands and ±10 after 100,000. Fix
the number of hands and the pass rule **before** starting. The other tools exist
because most changes are smaller than that noise.

| Question | Command | Cost |
|---|---|---|
| How does the bot do against a strong opponent? | `play slumbot` | ~15 h per 10,000 hands without search |
| Is version A better than version B? | `play duel` | a few thousand pairs; slow with search on |
| How good is the blueprint itself? | `play expl` | minutes to hours |
| What does a best response win against our river play? | `play river` | several solves per river |
| What would the bot do in these logged spots? | `play replay` | one decision per spot |
| Can a simple exploiter beat the live bot? | `play lbr` | a few thousand hands; slow with re-solving on |

```
play duel [pairs] [bot flags] --vs="FLAGS" [--log-hands=PATH] [--deal-seed=N]
```

Two bots play each deal twice with the seats swapped, which cancels most of the
card luck. Bot B gets bot A's flags minus the search flags, plus whatever `--vs`
adds. So `play duel 3000 --search` is search against its own blueprint, and
`--vs="--data=data/other"` compares blueprints. Beating a blueprint-like opponent
flatters the search, which assumes exactly that opponent. Trust a loss more than a
win.

```
play expl [--flops=N|all] [--board-samples=N] [--seed=N] [--data --policy --cap --stack-bb]
```

How much a best response wins against the blueprint, in mbb/hand, inside the
abstract betting tree (defaults: 16 flops, 2 samples per later card). Sampling
biases it slightly upwards, so compare two blueprints with the same `--flops`,
`--board-samples` and `--seed`. It measures the blueprint, not the live bot.

```
play river --log=HANDS.jsonl [--rivers=N] [--out=PATH] [bot flags]
```

Takes logged rivers and computes exactly what a best-responding opponent would
win against each version of the river solve. No hands are played, so there is no
luck to average out.

```
play replay --spots=SPOTS.jsonl --out=TRACE.jsonl [bot flags]
```

Records what the bot would do at chosen decisions of logged hands.
`scripts/replay_spots.py` picks the spots and summarises the traces.

```
play lbr [hands] [--lbr-seed=N] [bot flags]
```

Local best response plays the whole live bot. A win for it is a lower bound on
the bot's exploitability; a loss proves nothing.

### Finding a leak

1. Log a match with `--log-hands`.
2. `python3 scripts/spot_report.py hands.jsonl` ranks the spots where our action
   frequencies differ most from Slumbot's. These are leads, not proof.
3. `python3 scripts/replay_spots.py select …` extracts one spot.
4. `play replay` runs it under different flags, and `replay_spots.py summarize`
   compares them against a rule fixed in advance.
5. Play a match only for a change that passed.

## Scripts

Each script documents its settings in its header. The shell scripts are
configured by environment variables, such as `THREADS=16 ./scripts/duel.sh`.

| Script | Purpose |
|---|---|
| `retrain.sh` | the whole training pipeline, then the exploitability of each average. `MATCH_HANDS=10000` adds a match |
| `train_depths.sh` | one blueprint per stack depth for Chipzen, through `retrain.sh` |
| `duel.sh` | `play duel` plus a spot report |
| `river_check.sh` | tests the river solve against logged spots and an exact best response |
| `overnight_evals.sh` | a sweep of `lbr` and `expl` ablations. Set up for a cap-2 blueprint in `data/` |
| `debug_search.sh`, `search_summary.py` | replays spots with the search and prints what it thinks |
| `spot_report.py` | action frequencies, ours against Slumbot's, spot by spot |
| `analyze_slumbot.py` | where the money goes: by position, street and pot size |
| `replay_spots.py` | selects spots for `play replay` and compares the traces |
| `desync_audit.py` | splits a match by whether the opponent left the blueprint's betting tree |
| `train_wandb.py` | runs `train` with Weights & Biases logging |

To chart a training run (`pip install wandb` first):

```bash
python3 scripts/train_wandb.py --name my-run -- \
    blueprint 10000000000 200 1 --cap=3,3,2,1 --soa --atomic=32 --resume
```

## Files in `data/`

| File | Written by | Notes |
|---|---|---|
| `{flop,turn,river}_equity.bin` | `cluster` | several GB; only `cluster` uses them, safe to delete afterwards |
| `{flop,turn,river}_buckets.bin` | `cluster` | needed to train **and** to play |
| `blueprint_holdem_soa.ckpt` | `train blueprint --soa` | as large as the regret table; needed to resume or extend |
| `blueprint_holdem.ckpt` | `train blueprint` | the same, without `--soa` |
| `blueprint_holdem.bin` | `train blueprint` | the strategy that `play` loads |
| `depths/<N>bb/` | `train_depths.sh` | one directory per stack depth, as above |
| `depths/matches.jsonl` | `chipzen` | every match's start, hand results and end |
| `blueprint_pushfold.bin`, `.ckpt` | `train` | the push/fold game |
| `slumbot_token.txt` | `play slumbot` | session token, reused by the next match |
| `slumbot_results.csv` | `play slumbot` | hand number and winnings; appended to across matches |

Rebuilding the buckets makes every blueprint trained on the old ones unusable.

## Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `RAYON_NUM_THREADS` | all | worker threads; `play --threads` wins over it |
| `POKER_AI_RESOLVE_THREADS` | `play` | threads for the river re-solve (default 16) |
| `POKER_AI_PAR_DEPTH` | `play` | tree depth down to which that solve splits work (default 4); changes speed, never results |
| `POKER_AI_CLUSTER_MEM_GB` | `cluster` | memory allowed per street's cache (default 1.5) |
| `POKER_AI_RIVER_OCHS=1` | `cluster` | the better river feature; production uses it |
| `POKER_AI_ESTIMATE_PLAYERS` | `memory_estimate` | comma list (default `2,6`) |
| `POKER_AI_ESTIMATE_STACKS` | `memory_estimate` | comma list in bb (default `20,50,100`) |
| `POKER_AI_ESTIMATE_CAPS` | `memory_estimate` | semicolon list (default `1;2;3`), e.g. `"2;3,3,2,1"` |
| `POKER_AI_ESTIMATE_STATES` | `memory_estimate` | search limit (default 15M states); raise it if a row says "aborted" |
| `POKER_AI_ESTIMATE_LEGACY_CAP=1` | `memory_estimate` | sizes blueprints from before all-in was exempt from the cap |
| `POKER_AI_METRICS=1` | `train` | print `@wandb` lines; set by `train_wandb.py` |

## Benchmarks

Run these on an idle machine. Each explains its results in its header.

| Command | Measures |
|---|---|
| `cargo run --release --example bench_train_paths -- big` | training speed on a tree too large for the cache |
| `cargo run --release --example bench_discount` | discount schedules, baseline and pruning, by exact exploitability |
| `cargo run --release --example bench_resolve_cost` | seconds per re-solve (`-- all` adds arms that need several GB) |
| `cargo run --release --example bench_ochs` | the two river features |
| `cargo run --release --example bench_rbp` | regret-based pruning settings |
| `cargo run --release --example inspect_buckets` | which hands share a bucket |
| `cargo bench -p poker-core` | hand evaluation, apply/undo, tree traversal |
