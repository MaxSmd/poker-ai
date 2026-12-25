# Options guide

What each setting costs, what it buys, and why the default is what it is. For the
flags themselves see [usage.md](usage.md).

Figures come from this repository: the examples and tests named beside them, or
matches in [summary.md](summary.md); more tables are in
[measurements.md](measurements.md). Unless noted, they were taken on an M1 MacBook
Air.

## Recommended settings

| Decision | Use | Because |
|---|---|---|
| Trainer | `--soa --atomic` | smallest table, and the only path that scales with cores |
| Discount | `1.5,0.5,2` for long runs, the default `1.5,0,2` for short ones | [§2](#2-discount-schedule) |
| Baseline | `--no-baseline` | a third less memory for no clear loss |
| Buckets | many on flop and turn, few on the river | [abstraction.md](abstraction.md#how-many-buckets) |
| River feature | `POKER_AI_RIVER_OCHS=1` | better buckets at every count tested |
| Raise caps | `3,3,2,1` | later streets cost the most memory, and the river is re-solved |
| At the table | river re-solve, plus `--search` | best measured combination, though not proven |

Before relying on a new solver feature, run it on Kuhn, Leduc and push/fold first.

## 1. Solvers

| Solver | Use it for | Limits |
|---|---|---|
| `SoaMccfr` (`--soa`) | blueprint training | needs a finite raise cap and bucket maps covering every board |
| `Mccfr` (hash map, default) | partial abstractions, experiments | about 350 bytes per information set; no atomic training |
| `LeanMccfr` (16-bit table) | when memory is the hard limit | Linear CFR only, serial only, not exposed as a flag |
| `VectorCfr` (CFR⁺) | river re-solves | heads-up; a flop or turn has to be cut at the next card |
| `vector_search` (Linear CFR) | flop and turn search | needs the blueprint's own game, and a trained blueprint |
| `validation::…::Cfr`, `PredictiveSolver` | reference answers | walks the full tree; toy games only |

CFR⁺ is used for re-solves because it is far more accurate at an equal number of
iterations: 0.0055 bb against 0.0294 bb for DCFR after 2,000 iterations on a small
river.

## 2. Discount schedule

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

A production run is a mix of both, and which average wins there is unmeasured.
`--also-average=1,0@1000000000` therefore keeps two more beside t², and
`scripts/retrain.sh` compares the three.

Linear CFR is still required by the 16-bit table. With β = 0 regrets stay small, and
16-bit rounding error drowns them; under Linear CFR they grow, and it does not.

## 3. Training refinements

| Option | Status | Evidence |
|---|---|---|
| Baseline (on unless `--no-baseline`) | off in production | makes sampled values less noisy (about 20% on Kuhn, 10% on Leduc), but at equal iterations exploitability changed only −6% to +11%, for a third of the table and about 20% of the speed. Unmeasured at 200 bb |
| `--optimistic` | not recommended | helps the last iterate, but the average is what gets played, and on push/fold that got worse: 130.7 against 111.5 mbb/hand |
| `--rbp` (push/fold only) | not recommended | saved 9% of the work on Kuhn. Does nothing at β = 0, and too shallow a threshold gives wrong strategies |
| `--prune=BB` | not recommended | on 12 bb hold'em, a 300 bb threshold did 58% of the work but was 8 times more exploitable; at 1000 bb, 89% and 1.4 times. Unmeasured at 200 bb |
| `--resume` | always use it | a serial or batched run continues exactly as if never interrupted |

## 4. Training speed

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

## 5. Betting tree

| Option | Effect |
|---|---|
| `--cap` | the largest lever on size; sizes for the production buckets are in [memory-budget.md](memory-budget.md#reference-points) |
| Bet menus in `betting.rs` | every size multiplies through all later streets |

A low river cap is cheap because the river is re-solved. It is not free: a blueprint
with one river raise bets hands it should not, which misled the older river solve
([summary.md](summary.md#the-safe-river-solve)).

## 6. Regret storage

| Table | Bytes per slot | Notes |
|---|---|---|
| hash map | about 350 per information set | supports every refinement |
| `RegretTable` (`--soa`) | 12, or 8 without the baseline | production |
| `LeanTable` | 6 | matched the `f32` table on push/fold over 1M iterations |

A 16-bit floating-point table under DCFR was tried and rejected: convergence was about
four times worse. Read the header of
[`lean_table.rs`](../crates/poker-ai/src/solver/lean_table.rs) before trying again.

## 7. At the table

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

- `--runout-sample=64` is what makes it fast enough on the flop: 2.1 s per decision
  instead of 24.6 s with all 1176 boards. The turn has only 48, so it stays exact.
- `--continuations` needs all four values. Two were about as exploitable as one.
- Solving the real river betting from a turn decision is far more accurate but takes
  798 s. It exists for tests and benchmarks (`ResolveConfig::full_river`).

### Other settings

| Setting | Default | Trade-off |
|---|---|---|
| `--purify` | 0.1 | removes unlikely actions, which are often training noise; also removes some real mixing |
| `--river-cap` | 3 | lower is faster but misses raising wars |
| `--iters` | 1500 | too few leaves the river solve unfinished |
| `--opp-range-floor` | 0 | above 0, an unusual action narrows the opponent's range less |
| `--threads`, `POKER_AI_RESOLVE_THREADS` | 16 | river solves gain 7.7× at 16 threads and 10× at 32; the default leaves room on a shared server |

## 8. Evaluation tools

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
