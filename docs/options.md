# Options guide

What each setting costs, what it buys, and why the default is what it is. For the
flags themselves see [usage.md](usage.md).

Figures come from this repository: the examples and tests named beside them, or the
matches and tables in [results.md](results.md). Unless noted, they were taken on an M1
MacBook Air.

- [Recommended settings](#recommended-settings)
- [Trainers and tables](#trainers-and-tables)
- [Memory](#memory)
- [Buckets](#buckets)
- [Betting tree](#betting-tree)
- [Discount schedule](#discount-schedule)
- [Training refinements](#training-refinements)
- [Training speed](#training-speed)
- [At the table](#at-the-table)
- [Evaluation tools](#evaluation-tools)

## Recommended settings

| Decision | Use | Because |
|---|---|---|
| Trainer | `--soa --atomic` | smallest table, and the only path that scales with cores |
| Discount | `1.5,0.5,2` for long runs, the default `1.5,0,2` for short ones | [Discount schedule](#discount-schedule) |
| Baseline | `--no-baseline` | a third less memory for no clear loss |
| Buckets | many on flop and turn, few on the river | [Buckets](#buckets) |
| River feature | `POKER_AI_RIVER_OCHS=1` | better buckets at every count tested |
| Raise caps | `3,3,2,1` | later streets cost the most memory, and the river is re-solved |
| At the table | river re-solve, plus `--search` | best measured combination, though not proven |

Before relying on a new solver feature, run it on Kuhn, Leduc and push/fold first.

## Trainers and tables

| Trainer | Memory | Use it for | Limits |
|---|---|---|---|
| `SoaMccfr` (`--soa`) | 12 bytes per slot, 8 without the baseline | blueprint training | needs a finite raise cap and bucket maps covering every board |
| `Mccfr` (hash map, default) | about 350 bytes per information set | partial abstractions, experiments; supports every refinement | no atomic training |
| `LeanMccfr` (16-bit table) | 6 bytes per slot | when memory is the hard limit | Linear CFR only, serial only, not exposed as a flag |

An *information set* is one bucket at one point in the betting; a *slot* is one action
there.

The 16-bit table matched the `f32` one on push/fold over 1M iterations. It needs Linear
CFR: with β = 0 regrets stay small and 16-bit rounding error drowns them, while under
Linear CFR they grow. A 16-bit floating-point table under DCFR was tried and rejected:
convergence was about four times worse. Read the header of
[`lean_table.rs`](../crates/poker-ai/src/solver/lean_table.rs) before trying again.

## Memory

**Ask the tool, not a formula.** [`memory_estimate`](usage.md#1-check-the-size-memory_estimate)
counts the exact betting tree in under a second. An early version that estimated
instead of counting was wrong by a factor of 400.

Heads-up, 200 bb:

| Bet menu | Raise caps | Buckets (flop/turn/river) | Info sets | Slots | Table | Table, `--no-baseline` | Strategy file |
|---|---|---|---|---|---|---|---|
| **today** | **3,3,2,1** | **12000/12000/1200** | 416M | 1.11B | 13.4 GB | **8.9 GB** | 2.2 GB |
| old | 3,3,2,1 | 12000/12000/1200 (`bp_fine`) | 892M | 2.43B | 29.2 GB | 19.5 GB | 4.9 GB |
| old | 3 | 12000/12000/1200 | 1.40B | 3.90B | 46.8 GB | 31.2 GB | 7.8 GB |
| old | 3 | 1500/1500/3000 (defaults) | 1.44B | 3.95B | 47.4 GB | 31.6 GB | 7.9 GB |
| old | 3 | 500/500/800 | 392M | 1.07B | 12.9 GB | 8.6 GB | 2.2 GB |

The bold row is production, which also keeps two extra averages: 17.8 GB. "Old" is the
bet menu used [until December 2026](#betting-tree). Training also loads 0.3 GB of bucket
maps. The operating system hands out memory only when it is touched, so parts of the
table that training never reaches cost nothing.

**Training** stores up to four kinds of number per slot, each an `f32` (the arithmetic
is done in `f64`): the regret, the average strategy, the baseline (unless
`--no-baseline`), and each average named by `--also-average`. Nothing is stored per information set. They come in runs, one per
point in the betting tree, so a small list of runs
([`Layout`](../crates/poker-ai/src/games/layout.rs), a few megabytes) is enough to find
any slot.

The checkpoint is as large as the table, and the old one stays until the new one is
written. Leave room for two on disk.

**Playing** needs 2 bytes per slot: one `u16` probability, on disk and in memory. It is
accurate to 0.000015, each decision still sums to exactly 1, and an action that was
never played stays at exactly 0. Older strategies kept a key per information set and are
about five times larger; `play compact`
[converts them](usage.md#older-strategy-files).

### Why the average strategy is rounded at random

The sum behind the average strategy grows so large that, in `f32`, a new contribution
is eventually smaller than the smallest step the number can take. Ordinary rounding
then drops every later contribution. The average silently freezes after about 17
million visits, which busy preflop decisions reach early in a long run.

The trainer rounds up or down at random instead, with probabilities that make the
result correct on average, so small contributions still add up. For a busy information
set after 2 billion iterations, the sum is about 3e27, the smallest step there 2e20, and
one contribution 4e18. Each is rounded up with probability 0.017, and the total ends up
an estimated 0.04% off.

This is safe because the sum is only ever added to, never read back into training. Doing
the same to the *regrets* was tried in 16-bit form and made convergence about four times
worse. [`regret_table.rs`](../crates/poker-ai/src/solver/regret_table.rs) has the full
argument and the tests.

## Buckets

| | Flop | Turn | River |
|---|---|---|---|
| Production (`scripts/retrain.sh`) | 12000 | 12000 | 1200 |
| Default of `cluster` and `memory_estimate` | 1500 | 1500 | 3000 |

**Spend on the flop and turn.** The river holds most of the information sets, so it
looks like the place for more buckets. The evidence points the other way: a retrain that
tripled the flop and turn buckets and left the river alone was
[3.85 times less exploitable](results.md#findings), though not all of that is due to
buckets. Mistakes on early streets are reached more often and carry into every later
one, and the river is re-solved at the table anyway.

**Use OCHS on the river.** It gave better buckets at every count tested: 12% lower error
at 8 buckets, 38% at 50 (`examples/bench_ochs.rs`). It is off by default because its
cache is 8 times larger (3.9 GB).

## Betting tree

**Raise caps (`--cap`) are the largest lever on size.** With the production buckets, a
cap of 3 everywhere needed 3.90 billion slots on the old menu, and 3,3,2,1 needed 2.43
billion. A low river cap is cheap because the river is re-solved. It is not free: a
blueprint with one river raise bets hands it should not, which misled the older river
solve ([results.md](results.md#the-safe-river-solve)).

**Every size on the menu multiplies through all later streets.** The
[current menu](architecture.md#bet-sizes) was chosen like this:

- **Flop raises get only two sizes.** What lies behind a flop raise was 71% of the table
  and happened on 6% of flops. Elsewhere raises use the same fractions as bets.
- **0.4 preflop is exactly a minimum raise.** It was 0.5 (2.5 bb) until July 2026; a
  real minimum open now matches a menu size instead of being rounded up.
- **Slumbot's commonest sizes are on the menu**: its first flop bet is half the pot 94%
  of the time, and it 3-bets a 2 bb open to 6 bb every time.

The menu changed in December 2026. Before that it was preflop 0.4, 1.0, 2.0; flop 0.33,
0.67, 1.0; turn 0.5, 0.75, 1.0. `data/bp_fine` was trained on that one and needs a build
from before the change. What the new menu gains against Slumbot is unmeasured.

## Discount schedule

`--discount=α,β,γ`. Early iterations are noisy, and this sets how fast they are
forgotten. Measured by `examples/bench_discount.rs`, which prints the full table, on
Leduc and small hold'em games:

| Schedule | Result |
|---|---|
| none (plain CFR) | at least as good as the default at small budgets, behind it later on deeper games |
| **1.5, 0, 2** (default) | never the best, never far off at small budgets |
| **1.5, 0.5, 2** (production) | starts slower, then wins clearly: at 1.6M iterations 2.6 times better at 12 bb and 13 times at 20 bb |
| 1, 1, 1 (Linear) | about 2 to 12 times worse than the default after 400k iterations |
| 1.5, 1, 2 | the worst: about 3 to 24 times worse |

The crossover for β = 0.5 comes at around 10 iterations per information set, roughly
where a production run ends. It was adopted on that basis and has not been compared
directly at 200 bb.

### Which average to play

The strategy that gets played is an average over the run, and γ sets its weights: t²
in production. The discount reaches a regret only when its information set is visited,
so at 200 bb the common lines forget their early mistakes and the rare ones hardly do.
The two want different averages. `bench_discount -- averages`: exploitability of four
averages of the same run, 400k iterations, mean of 3 seeds. "Never forgets" is β = 2,
standing in for the rare lines.

| Game | Regret | t² | t | uniform after 10% | uniform |
|---|---|---|---|---|---|
| Leduc | forgets | 0.023 | 0.020 | 0.021 | 0.025 |
| 12 bb | forgets | 0.0033 | 0.0037 | 0.0053 | 0.0072 |
| 20 bb | forgets | 0.0030 | 0.0039 | 0.0063 | 0.0118 |
| Leduc | never forgets | 0.200 | 0.108 | 0.032 | 0.022 |
| 12 bb | never forgets | 0.193 | 0.109 | 0.037 | 0.011 |
| 20 bb | never forgets | 0.455 | 0.273 | 0.075 | 0.027 |

A production run is a mix of both. `--also-average=1,0@1000000000` therefore keeps two
more beside t², and `scripts/retrain.sh` compares the three. For `data/bp_menu` (200 bb,
10 billion iterations; `play expl --flops=32`, seeds 1 and 2, bb/hand):

| | t² | t | uniform after 10% |
|---|---|---|---|
| Seed 1 | 7.1 | 6.5 | 6.0 |
| Seed 2 | 6.9 | 6.3 | 5.8 |

## Training refinements

| Option | Status | Evidence |
|---|---|---|
| Baseline (on unless `--no-baseline`) | off in production | makes sampled values less noisy (about 20% on Kuhn, 10% on Leduc), but at equal iterations exploitability changed only −6% to +11%, for a third of the table and about 20% of the speed. Unmeasured at 200 bb |
| `--optimistic` (Farina et al. 2021), hash map only | not recommended | helps the last iterate, but the average is what gets played, and on push/fold that got worse: 130.7 against 111.5 mbb/hand |
| `--rbp` (Brown & Sandholm 2015), push/fold only | not recommended | saved 9% of the work on Kuhn. Does nothing at β = 0, and too shallow a threshold gives wrong strategies |
| `--prune=BB` (Pluribus style), atomic only | not recommended | skips work but costs accuracy, see below. Unmeasured at 200 bb |
| `--resume` | always use it | a serial or batched run continues exactly as if never interrupted |

`--prune` measured by `bench_discount -- prune`: equal iterations, β = 0.5, mean of 6
seeds. Each cell is the share of nodes visited and the exploitability (chips for Leduc,
bb for hold'em).

| Threshold | Leduc | Hold'em, 4 bb | Hold'em, 12 bb |
|---|---|---|---|
| none | 100%, 0.0236 | 100%, 0.0182 | 100%, 0.0047 |
| 3000 | 100%, 0.0243 | 100%, 0.0182 | 100%, 0.0078 |
| 1000 | 97%, 0.0229 | 100%, 0.0182 | 89%, 0.0068 |
| 300 | 87%, 0.0365 | 97%, 0.0189 | 58%, 0.0363 |

## Training speed

| Path | Repeatable? | Scaling |
|---|---|---|
| serial | bit for bit | one core |
| `--parallel` | bit for bit, for a given seed and batch size | 1.09× on the laptop; about 7 effective cores on a 64-core server |
| `--atomic` | no | 4.5× on 4 performance cores |

Atomic training lets threads update the same table without waiting for each other, so
the order of rounding varies between runs. A test compares its exploitability with the
serial trainer's. Comparing strategies hand by hand would not work: two serial runs
with different seeds differ just as much.

On four M1 cores it reaches 23.1M nodes/s with a table that fits in the cache and
17.7M with a 340 MB one (`bench_train_paths`). Judge speed changes on the second,
because the real table never fits.

## At the table

### River re-solve (on)

Solving the real pot and stacks removes rounding of bet sizes where the pots are
largest. Before the safe solve it took 1.9 s per decision on 16 threads. The safe solve
also covers the opponent's other actions and costs more; `play river` prints the time.

On one test river, with a solved one-raise blueprint and the opponent betting half the
pot:

| Version | We raise | Won by a best response (4 bb pot) |
|---|---|---|
| `--river-trusting` | 47% | 1.21 bb |
| `--no-river-gadget` | 21% | 0.05 bb |
| **default** | 19% | 0.05 bb |

The gadget pays off when the opponent does not have the range we expect: with a badly
wrong range, 0.11 bb given away instead of 0.42.

Part of that safety is a floor: at least 20% of each opponent hand always plays the
solved game. Without it, a generous blueprint leaves our strategy untrained.

The solver is CFR⁺ because it is far more accurate at an equal number of iterations:
0.0055 bb against 0.0294 bb for DCFR after 2,000 iterations on a small river.

### Flop and turn: blueprint or search

| Choice | For | Against |
|---|---|---|
| blueprint (default) | instant | bound by its buckets and bet sizes |
| **`--search`** | −6.8 ± 22.0 bb/100 against −19.6 ± 27.0 for the blueprint alone | 6 s per flop and 2 s per turn decision; the difference is within noise |
| `--search-unsafe` | none | lost two matches clearly: −32.2 ± 21.2 and −33.6 ± 24.1 |

The gadget guarantees the opponent's range as a whole no more than it gets under the
blueprint. A single hand can still gain if the blueprint itself is exploitable.

### Flop and turn re-solve (only off the blueprint's tree)

This runs when an opponent raise has no counterpart in the blueprint. It is not used
elsewhere because [it folds too much](architecture.md#why-ordinary-flop-and-turn-spots-are-not-re-solved).

- `--runout-sample=64` is what makes it
  [fast enough on the flop](results.md#boards-sampled-per-iteration---runout-sample):
  2.1 s per decision instead of 24.6 s with all 1176 boards. The turn has only 48, so it
  stays exact.
- `--continuations` needs all four values.
  [Two were about as exploitable as one.](results.md#leaf-continuations---continuations)
- Solving the real river betting from a turn decision is far more accurate but takes
  798 s. It exists for tests and benchmarks (`ResolveConfig::full_river`).

### Other settings

| Setting | Default | Trade-off |
|---|---|---|
| `--purify` | 0.1 | removes unlikely actions, which are often training noise; also removes some real mixing |
| `--river-cap` | 3 | lower is faster but misses raising wars |
| `--iters` | 1500 | too few leaves the river solve unfinished |
| `--opp-range-floor` | 0 | above 0, an unusual action narrows the opponent's range less |
| `POKER_AI_RESOLVE_THREADS` | 16 | river solves gain 7.7× at 16 threads and [10× at 32](results.md#threads-poker_ai_resolve_threads); the default leaves room on a shared server |

## Evaluation tools

| Tool | Measures | Watch out for |
|---|---|---|
| `play slumbot` | the real goal | noise: ±22 bb/100 at 20,000 hands |
| `play duel` | one version against another | flatters search against its own blueprint |
| `play expl` | the blueprint | not the live bot; biased slightly upwards by sampling |
| `play river` | the river solve, exactly | the river only |
| `play replay` | behaviour in chosen spots | matching Slumbot's frequencies is not the same as being right |
| `play lbr` | a lower bound for the live bot | says nothing when it loses |
| push/fold exploitability | the push/fold trainer | near zero it can read slightly negative |

Luck adjustment is always on in matches, duels and `lbr`. It is unbiased, and in the
first 10,000-hand match it narrowed the interval by a factor of 1.2.

In a duel, both hands of a pair restart the random numbers from the deal and the betting
so far. With independent draws instead, the two results of a pair correlated at −0.22
over 669 pairs, and 1300 hands gave ±70 bb/100: no better than unpaired hands.
