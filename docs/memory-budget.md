# Memory

**Ask the tool, not a formula.** It counts the exact betting tree in under a second:

```bash
POKER_AI_ESTIMATE_PLAYERS=2 POKER_AI_ESTIMATE_STACKS=200 \
POKER_AI_ESTIMATE_CAPS="3;3,3,2,1" \
    ./target/release/memory_estimate 12000 12000 1200
```

An early version that estimated instead of counting was wrong by a factor of 400.

## Reference points

Heads-up, 200 bb:

| Raise caps | Buckets (flop/turn/river) | Info sets | Slots | Table | Table, `--no-baseline` | Strategy file |
|---|---|---|---|---|---|---|
| **3,3,2,1** | **12000/12000/1200** | 416M | 1.11B | 13.4 GB | **8.9 GB** | 2.2 GB |

With the bet menu used until December 2026 ([action-abstraction.md](action-abstraction.md)):

| Raise caps | Buckets (flop/turn/river) | Info sets | Slots | Table | Table, `--no-baseline` | Strategy file |
|---|---|---|---|---|---|---|
| 3,3,2,1 | 12000/12000/1200 (`bp_fine`) | 892M | 2.43B | 29.2 GB | 19.5 GB | 4.9 GB |
| 3 | 12000/12000/1200 | 1.40B | 3.90B | 46.8 GB | 31.2 GB | 7.8 GB |
| 3 | 1500/1500/3000 (defaults) | 1.44B | 3.95B | 47.4 GB | 31.6 GB | 7.9 GB |
| 3 | 500/500/800 | 392M | 1.07B | 12.9 GB | 8.6 GB | 2.2 GB |

The bold row is production, which also keeps two extra averages (below): 17.8 GB. An *information set* is one bucket at one point in the
betting; a *slot* is one action there. Training also loads 0.3 GB of bucket maps. The
operating system hands out memory only when it is touched, so parts of the table that
training never reaches cost nothing.

## Training: 8 to 16 bytes per slot

| Number stored | Type | Bytes |
|---|---|---|
| Regret | `f32` | 4 |
| Average strategy | `f32`, randomly rounded | 4 |
| Baseline, unless `--no-baseline` | `f32` | 4 |
| Each average named by `--also-average` | `f32`, randomly rounded | 4 |

Nothing is stored per information set. They come in runs, one per point in the
betting tree, so a small list of runs
([`Layout`](../crates/poker-ai/src/games/layout.rs), a few megabytes) is enough to find
any slot.

The checkpoint is as large as the table, and the old one stays until the new one is
written. Leave room for two on disk.

A 6-byte table (`LeanTable`) exists too. It works only with Linear CFR and has no
parallel training, so it is worth it only when memory is the hard limit
([options.md](options.md#6-regret-storage)).

### Why the average strategy is rounded at random

The sum behind the average strategy grows so large that, in `f32`, a new contribution
is eventually smaller than the smallest step the number can take. Ordinary rounding
then drops every later contribution. The average silently freezes after about 17
million visits, which busy preflop decisions reach early in a long run.

The trainer rounds up or down at random instead, with probabilities that make the
result correct on average, so small contributions still add up. This is safe because
the sum is only ever added to, never read back into training. Doing the same to the
*regrets* was tried in 16-bit form and made convergence about four times worse.

[`regret_table.rs`](../crates/poker-ai/src/solver/regret_table.rs) has the full argument
and the tests.

## Playing: 2 bytes per slot

The finished strategy stores one `u16` probability per slot, on disk and in memory. It
is accurate to 0.000015, each decision still sums to exactly 1, and an action that was
never played stays at exactly 0.

Older strategies kept a key per information set and are about five times larger (16 GB
instead of 3.2 GB for 595M information sets). `play compact` converts them
([usage.md](usage.md#older-strategy-files)).
