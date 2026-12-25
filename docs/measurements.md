# Measurements

Raw numbers behind defaults that the code comments only summarise. The conclusions
are in [options.md](options.md); experiments that are a program of their own keep
their tables in that program's header (`crates/poker-ai/examples/`).

## Re-solving

Measured with `bench_resolve_cost` on a shared 128-core server: the minimum of five
batches of 100 iterations.

### Work splitting (`POKER_AI_PAR_DEPTH`)

Milliseconds per iteration, at 16 threads:

| Tree depth split into tasks | River | Turn |
|---|---|---|
| 2 | 2.7 | 5.0 |
| 3 | 1.4 | 4.2 |
| **4** (default) | 1.2 | 3.5 |
| 5 | 1.3 | 3.6 |
| 6 | 1.3 | 3.6 |

From depth 2 to 4, a 1500-iteration river decision drops from 4.0 s to 1.8 s.

### Threads (`POKER_AI_RESOLVE_THREADS`)

Milliseconds per iteration, at depth 4:

| Threads | River | Turn | Speed-up (river / turn) |
|---|---|---|---|
| 1 | 10.0 | 35.4 | |
| 8 | 1.7 | 5.1 | 5.9× / 6.9× |
| **16** (default) | 1.3 | 3.5 | 7.7× / 10.1× |
| 32 | 1.0 | 2.5 | 10× / 14.2× |

### Boards sampled per iteration (`--runout-sample`)

Seconds per decision at 500 iterations and 16 threads. The turn has only 48 boards, so
from 64 up it is exact.

| Boards | Turn | Flop |
|---|---|---|
| all | 2.1 | 24.6 |
| 16 | 0.9 | 1.1 |
| 32 | 1.4 | 1.6 |
| **64** (default) | 1.9 | 2.1 |
| 128 | 1.9 | 3.3 |
| 256 | 1.8 | 6.1 |

How far one iteration is from the exact value on a 48-board turn, as a share of the
value scale (root mean square):

| Boards | 4 | 8 | 12 | 16 | 24 | 48 |
|---|---|---|---|---|---|---|
| Error | 11.8% | 9.2% | 7.1% | 4.7% | 3.4% | 0% |

### Leaf continuations (`--continuations`)

Exploitability of a turn re-solve, scored against an opponent who may use all four
continuations:

| Continuations in the solve | Exploitability |
|---|---|
| all four | 0.00037 bb |
| 0, 1.5 | 1.13 bb |
| 0, 3.0 | 1.72 bb |
| one (check-down) | 1.37 bb |

### Folding to a turn lead

792 logged spots where Slumbot leads the turn into our small blind:

| Strategy | Folds |
|---|---|
| Slumbot itself | 43% |
| Blueprint | 40% |
| Re-solve, four continuations | 81% |
| Re-solve, check-down only | 20% |

Re-solving every flop with four continuations folded 66% of small-blind decisions
facing a bet, where Slumbot folds 33–37%.

### Tried without gain

- Visiting only the hands that can still be there, through an index list: 12.2 ms per
  river iteration against 11.6 for visiting all 1326. The indexed reads prevent
  vectorization.
- Removing divisions and repeated multiplications from the strategy and regret loops:
  no change on one thread, because those loops wait for memory.

## Search

- **One pair of hands per iteration**, an earlier version, lost −52 ± 31 bb/100 against
  Slumbot. Each of the roughly 1000 hands in a range got one or two noisy rollouts, and
  both players shoved 5–10% on every flop where the blueprint never does.
- **Exact leaf values against rollouts.** A flop range that converges to 96% check
  played 96% check after 57 iterations with exact values, and 50% with two rollouts per
  leaf.
- **Reading the opponent's replies with the blueprint** instead of the search's own
  strategy lost −32 ± 21 bb/100. After searched lines, 44% of the hands Slumbot called
  our river shoves with were weak, against 19% after blueprint lines.
- **Without the gadget** the search won +44 bb/100 against its own blueprint and lost
  −32 ± 21 against Slumbot.

## Training

### Pruning (`--prune`)

`bench_discount -- prune`: equal iterations, β = 0.5, mean of 6 seeds. Each cell is the
share of nodes visited and the exploitability (chips for Leduc, bb for hold'em).

| Threshold | Leduc | Hold'em, 4 bb | Hold'em, 12 bb |
|---|---|---|---|
| none | 100%, 0.0236 | 100%, 0.0182 | 100%, 0.0047 |
| 3000 | 100%, 0.0243 | 100%, 0.0182 | 100%, 0.0078 |
| 1000 | 97%, 0.0229 | 100%, 0.0182 | 89%, 0.0068 |
| 300 | 87%, 0.0365 | 97%, 0.0189 | 58%, 0.0363 |

### Random rounding of the average strategy

An estimate for a busy information set after 2 billion iterations: the sum is about
3e27, the smallest `f32` step there 2e20, and one contribution 4e18. Each contribution
is rounded up with probability 0.017, and the total ends up about 0.04% off. Ordinary
rounding would lose all of them.

## Comparing two bots (`play duel`)

Both hands of a pair restart the random numbers from the deal and the betting so far.
With independent draws instead, the two results of a pair correlated at −0.22 over 669
pairs, and 1300 hands gave ±70 bb/100: no better than unpaired hands.
