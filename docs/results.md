# Results

What has been measured, what it means, and what is still unknown. For how the
system works see [architecture.md](architecture.md); for what the figures mean for each
setting, [options.md](options.md).

- [Against Slumbot](#against-slumbot)
- [The safe river solve](#the-safe-river-solve)
- [The first full blueprint](#the-first-full-blueprint-july-2026)
- [Checks against known answers](#checks-against-known-answers)
- [Findings](#findings)
- [Limits](#limits)
- [Detailed measurements](#detailed-measurements): search and re-solving

**Units.** *bb/100* is big blinds won per 100 hands. *mbb/hand* is thousandths of a
big blind per hand. ± is a 95% confidence interval. *Luck-adjusted* results remove
card luck, and the luck of the bot's own random choices, without changing the
expected result.

## Against Slumbot

200 bb, luck-adjusted, late 2026. All rows use `data/bp_fine` (raise caps 3,3,2,1;
12000/12000/1200 buckets; DCFR 1.5, 0.5, 2; no baseline; the
[old bet menu](options.md#betting-tree)), after 10 or 20 billion training iterations.

| Agent | Hands | bb/100 |
|---|---|---|
| **20B blueprint + safe flop and turn search** | 20,000 | **−6.8 ± 22.0** |
| 20B blueprint, no search | 10,000 | −19.6 ± 27.0 |
| 20B blueprint + search without its safety gadget, match 1 | 20,000 | −32.2 ± 21.2 |
| the same, match 2 | — | −33.6 ± 24.1 |
| 10B blueprint, no search | 40,000 | −4.8 ± 14.1 |

What this supports:

- **The bot is close to Slumbot, probably slightly behind.** Only the unsafe search
  loses by more than its margin of error.
- **Safe search is not proven to help.** Every interval in the table overlaps the
  others. It was kept because it did at least as well as its own blueprint, a rule
  fixed before the match.
- **Training from 10B to 20B iterations showed no gain** within this noise.

All of these matches used the older river solve. The safe river solve described next
has no completed match yet. A 100,000-hand match started on 2026-12-24.

## The safe river solve

The leak: as small blind facing a river bet of 40–80% of the pot, the bot raised about
40% of the time and Slumbot about 15%. The fix solves from the opponent's decision
and holds it to its blueprint values
([architecture.md](architecture.md#river-re-solve)).

`scripts/river_check.sh`, trained blueprint, 2026-12-22:

| | Old solve | Safe solve | Slumbot |
|---|---|---|---|
| Raises | 42% | 17% | 14% |
| Folds | 23% | 29% | 46% |
| Won by a best-responding opponent, % of the pot (first 8 of 30 rivers) | 254 ± 222 | 1.1 ± 0.5 | — |

**By the rule fixed beforehand this is a fail.** The raise rate and the exact check
passed; the fold rate had to be within 10 points of Slumbot's and was not. A later
look at 4,368 logged spots suggests the fold gap costs about 1 bb/100 at most, so
matching Slumbot's fold rate was a poor criterion. The 100,000-hand match is a
deliberate exception to the rule.

## The first full blueprint (July 2026)

An older artifact with different settings: cap 3 on every street, 1500/1500/800
buckets, 3 billion iterations.

| Metric | Result |
|---|---|
| Slumbot, 10,000 hands, luck-adjusted | +7.9 ± 26.0 bb/100 (raw +11.0 ± 31.1) |
| Exploitability of the blueprint (`play expl`) | 2909.8 mbb/hand; the blueprint before it, 11207.0 |
| Size | 464M information sets, 517K betting sequences |
| Training | 3.15 × 10¹² nodes in 13.9 h on 32 threads (62.9M nodes/s) |

The positive result is not significant: the interval crosses zero, and 62 hands played
for whole stacks (0.6%) account for 194% of the winnings.

The exploitability figure looks large because the best response sees exact cards while
the blueprint sees only buckets, and because it covers the raw blueprint without any
solving at the table. Use it to compare blueprints, not to judge the live bot.
Production blueprints have no published figure yet.

## Checks against known answers

| Check | Result |
|---|---|
| Kuhn and Leduc poker | converge to the known values (−1/18, and −0.0856 with 288 information sets) |
| Best response to the blueprint | matches an independent scalar version to 1e-8 per hand |
| River, turn and flop re-solve | near-zero exploitability when scored by the reference that enumerates every deal |
| Re-solve on different thread counts | identical bit for bit |
| Turn re-solve including real river betting | 0.0014 bb exploitable, against about 1.4 bb when cut at the river |
| Four leaf continuations instead of one | 0.00037 bb against 1.37 bb, in the game with four continuations |
| CFR⁺ against DCFR on a river, equal iterations | 0.0055 bb against 0.0294 bb |
| Starting from the blueprint, 3 iterations | 0.0048 bb, against 3.27 bb from scratch |
| Safe search on a small turn | the opponent's best response gains no more than against the blueprint, within 0.02 bb |

`./check.sh all` runs these. The four rows giving two exploitability figures measure
small test games, not play against real opponents.

## Findings

- **Early streets matter more than their size suggests.** River buckets were 93% of
  the first blueprint's information sets. The retrain that made it 3.85 times less
  exploitable left them alone and tripled the flop and turn buckets. It also trained
  1.5 times longer and changed the smallest open from 2.5 to 2 bb, so the buckets are
  the likely main cause, not a proven one.
- **Coarse buckets cause recognisable mistakes.** The big blind used to fold about
  35% to the smallest open, and folded K3 offsuit more often than 65 offsuit. After
  that same retrain it folded about 21% in a sensible order, and its result in hands
  that ended before the flop went from about −30 to −11.0 ± 9.4 bb/100.
- **The leaf model decides whether a cut-off solve is usable.** Letting the opponent
  pick the river pot per hand [folds far too much](#folding-to-a-turn-lead). Letting
  both players continue with versions of the blueprint does not have that problem.
- **Safety mattered more than search.** Without its gadget the search won +44 bb/100
  against its own blueprint and lost −32 ± 21 against Slumbot. It had learned to exploit
  an opponent that plays like the blueprint.
- **Slumbot's size advantage is in bets, not cards.** By its published figures it has
  about 6 million betting sequences and 5.7 billion information sets. That is 11.6
  times the sequences of the first blueprint, with about the same number of buckets for
  each (roughly 950 against 900). Matching it by table size would take around 270 GB;
  solving at the table is the cheaper way to close the gap.

## Limits

- Match noise is large: about ±22 bb/100 at 20,000 hands and ±10 at 100,000. Most
  single improvements are smaller.
- `data/bp_fine` has two known gaps in its betting: no half-pot flop bet, which the
  December 2026 menu adds, and only one river raise, which production still has.
- In the first match the largest leak was the big blind once it saw a flop: −102.3 ±
  21.4 bb/100. That was before the finer blueprint and flop and turn search.
- The bot does not adapt to its opponent.
- Heads-up only.

## Detailed measurements

Raw numbers behind defaults that the code comments only summarise. Training
measurements are in [options.md](options.md). Experiments that are a program of their
own keep their tables in that program's header (`crates/poker-ai/examples/`).

### Search

- **One pair of hands per iteration**, an earlier version, lost −52 ± 31 bb/100 against
  Slumbot. Each of the roughly 1000 hands in a range got one or two noisy rollouts, and
  both players shoved 5–10% on every flop where the blueprint never does.
- **Exact leaf values against rollouts.** A flop range that converges to 96% check
  played 96% check after 57 iterations with exact values, and 50% with two rollouts per
  leaf.
- **Reading the opponent's replies with the blueprint** instead of the search's own
  strategy lost −32 ± 21 bb/100. After searched lines, 44% of the hands Slumbot called
  our river shoves with were weak, against 19% after blueprint lines.

### Re-solving

Timings are from `bench_resolve_cost` on a shared 128-core server: the minimum of five
batches of 100 iterations.

#### Work splitting (`POKER_AI_PAR_DEPTH`)

Milliseconds per iteration, at 16 threads:

| Tree depth split into tasks | River | Turn |
|---|---|---|
| 2 | 2.7 | 5.0 |
| 3 | 1.4 | 4.2 |
| **4** (default) | 1.2 | 3.5 |
| 5 | 1.3 | 3.6 |
| 6 | 1.3 | 3.6 |

From depth 2 to 4, a 1500-iteration river decision drops from 4.0 s to 1.8 s.

#### Threads (`POKER_AI_RESOLVE_THREADS`)

Milliseconds per iteration, at depth 4:

| Threads | River | Turn | Speed-up (river / turn) |
|---|---|---|---|
| 1 | 10.0 | 35.4 | |
| 8 | 1.7 | 5.1 | 5.9× / 6.9× |
| **16** (default) | 1.3 | 3.5 | 7.7× / 10.1× |
| 32 | 1.0 | 2.5 | 10× / 14.2× |

#### Boards sampled per iteration (`--runout-sample`)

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

#### Leaf continuations (`--continuations`)

Exploitability of a turn re-solve, scored against an opponent who may use all four
continuations:

| Continuations in the solve | Exploitability |
|---|---|
| all four | 0.00037 bb |
| 0, 1.5 | 1.13 bb |
| 0, 3.0 | 1.72 bb |
| one (check-down) | 1.37 bb |

#### Folding to a turn lead

792 logged spots where Slumbot leads the turn into our small blind:

| Strategy | Folds |
|---|---|
| Slumbot itself | 43% |
| Blueprint | 40% |
| Re-solve, four continuations | 81% |
| Re-solve, check-down only | 20% |

Re-solving every flop with four continuations folded 66% of small-blind decisions
facing a bet, where Slumbot folds 33–37%.

#### Tried without gain

- Visiting only the hands that can still be there, through an index list: 12.2 ms per
  river iteration against 11.6 for visiting all 1326. The indexed reads prevent
  vectorization.
- Removing divisions and repeated multiplications from the strategy and regret loops:
  no change on one thread, because those loops wait for memory.
