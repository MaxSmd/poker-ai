# Architecture

How the system fits together. For why each setting has its value see
[options.md](options.md), for results [summary.md](summary.md), and for commands
[usage.md](usage.md).

## The idea in one page

Heads-up no-limit hold'em at 200 bb is far too large to solve. The system solves a
smaller game offline, then solves small pieces of the real game while playing.

```
 offline, once                                       at the table, every decision
┌─────────────────────────────────────────────┐     ┌────────────────────────────┐
│ cluster          group similar hands        │     │ track the real hand and    │
│    │             into buckets               │     │ both players' ranges       │
│    ▼                                        │     │    │                       │
│ train blueprint  play the smaller game      │────▶│    ▼                       │
│    │             against itself, 10¹⁰ times │     │ look up the blueprint,     │
│    ▼                                        │     │ search, or re-solve        │
│ blueprint_holdem.bin + bucket maps          │     └────────────────────────────┘
└─────────────────────────────────────────────┘
```

The smaller game differs from the real one in two ways:

- **Cards.** Hands that play alike share a *bucket* and one strategy
  ([abstraction.md](abstraction.md)).
- **Bets.** Only a few bet sizes exist, and raises per street are capped
  ([action-abstraction.md](action-abstraction.md)).

Solving at the table wins back some of what those two simplifications lose.

## Crates

- **`poker-core`** is the game: state, legal actions, hand evaluation, bet sizing.
  It knows nothing about solvers. See the
  [deep dive](poker-core-deep-dive.md).
- **`poker-ai`** is everything else.

| Module | Job |
|---|---|
| `abstraction/` | equity features, a dense index of all distinct hands, clustering, bucket maps |
| `games/` | what a solver needs from a game (`Game`, `CursorGame`, `IndexedGame`), and the push/fold and blueprint games |
| `solver/` | Monte-Carlo CFR training, discount schedules, regret tables |
| `resolving/belief_state.rs` | one player's range: a probability for each of 1326 hands |
| `resolving/vector_cfr/` | re-solves a river, or a flop or turn the blueprint has no node for |
| `resolving/vector_search/` | depth-limited search on flop and turn |
| `resolving/blueprint_values.rs` | what each opponent hand is worth under the blueprint |
| `evaluation/` | push/fold exploitability, best response to the blueprint, local best response to the live bot |
| `play/` | the bot, bet translation, luck adjustment, the Slumbot client |
| `validation/` | reference implementations, never shipped |

## How the bot decides a move

The entry point is `Bot::act` in
[`play/bot/mod.rs`](../crates/poker-ai/src/play/bot/mod.rs).

**1. Catch up.** The real hand is mirrored inside the abstract game. An opponent
bet that is not on the menu is mapped at random to one of its two neighbouring
sizes, with probabilities that are hard to exploit (pseudo-harmonic mapping,
Ganzfried & Sandholm 2013). A bet is never mapped to a check, which would end the
abstract street while the real one goes on.

**2. Update the ranges.** Each observed action makes the hands that would take it
more likely (Bayes' rule). The likelihoods come from whatever strategy describes
that action best: the blueprint, or the search or solve that covered it. Hands that
clash with visible cards are removed.

**3. Pick a method.**

| Situation | Method |
|---|---|
| Preflop | blueprint |
| Flop or turn | blueprint; the search with `--search` |
| River | re-solve |
| Flop or turn after a raise the blueprint has no node for | re-solve, cut off at the next card |

**4. Play.** Actions below 10% probability are dropped (`--purify`), one of the
rest is drawn at random, and its size is translated back to the same fraction of
the real pot.

### River re-solve

`vector_cfr` solves the real pot and stacks with CFR⁺. It walks the betting tree
once per iteration and updates all 1326 hands of both players together, rather
than one pair of hands at a time.

After an opponent action, the solve starts at the **opponent's** decision, with its
actual bet added to the menu. The solve then works out for itself which hands
would bet. Starting at our own decision meant trusting the blueprint on that, and
the blueprint is a poor guide: production caps the river at one raise, so its only
reply to a bet is all-in, and it learned to bet hands that a normal raise punishes.

A **gadget** keeps the solve safe. Each opponent hand may refuse the solved
strategy and take a guaranteed value instead, so our strategy is trained not to
give any hand more than that. The guarantee is the blueprint's value on the first
solve of the river, and the value left by our previous solve after that. It is
dropped whenever a new card appears, because it averages over that card.

### Flop and turn search

`vector_search` runs in the blueprint's own abstract game. It solves the current
betting round, starting from the blueprint's strategy, using Linear CFR and all
hands of both players.

Where the round ends, both players choose how the rest of the hand is played: the
blueprint as it is, or leaning towards folding, calling or raising. This is the
method of Modicum (2018) and Pluribus (2019), and it stops the search from relying
on one predictable future. The same kind of gadget holds the opponent's range to
its blueprint value.

It falls back to the other methods when the mirror has lost the hand.

### Why ordinary flop and turn spots are not re-solved

Cut off at the next card, the re-solver lets the opponent pick the river pot size
separately for each hand. That is too pessimistic: facing a turn lead it folded 81%
of the time, where Slumbot folds 43% and the blueprint 40%. It is used only where
the alternative is a pot-odds rule that never raises.

## Production and validation

A bug in a sampled solver does not crash. It just converges to something slightly
wrong. So the fast code is checked against a slow version whose correctness is easy
to see.

| Production code | Is checked against |
|---|---|
| `solver/mccfr` | full-traversal CFR on Kuhn and Leduc poker, which have known solutions |
| `resolving/vector_cfr` | `validation/resolving/subgame`, which enumerates every pair of hands |
| `resolving/vector_search` | the same reference, with check-down leaves |
| `games/blueprint` rules | `validation/games/nlhe`, real betting over a handful of fixed deals |
| `evaluation/vector_br` | a scalar best response in its own tests |

Everything under `validation/` may be as slow as it likes and never ships.
Production code mentions it only in tests and documentation links. To check:

```bash
cargo build --release
nm -C target/release/train | grep -c 'poker_ai::validation::'   # expect 0
```

## Design decisions

- **Tables, not neural networks.** Every number in the strategy can be traced to
  an entry in a table.
- **Strength comes from training and search.** No hand-written strategy rules and
  no overrides at the table.
- **Exact features.** Equities are enumerated rather than sampled, so sampling
  noise does not limit bucket quality.
- **Raise caps are the main size control.** They belong to the blueprint game; the
  engine itself has no cap.
- **Reproducible by default.** Clustering, serial training and batched training
  repeat bit for bit for a given seed, and a river re-solve does so on any number of
  threads. The exceptions are `--atomic` training, which trades it for speed, and
  the search, which stops on a clock.
- **Heads-up only.** The engine supports six players. Nothing above it does, apart
  from `memory_estimate`, which can size a six-player tree.
