# Architecture

How the system works, from grouping hands to choosing a move. For why each setting
has its value see [options.md](options.md), for results [results.md](results.md), and
for commands [usage.md](usage.md).

- [The idea in one page](#the-idea-in-one-page)
- [Crates](#crates)
- [Card abstraction](#card-abstraction)
- [Bet sizes](#bet-sizes)
- [Solvers](#solvers)
- [How the bot decides a move](#how-the-bot-decides-a-move)
- [Production and validation](#production-and-validation)
- [Design decisions](#design-decisions)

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
  ([Card abstraction](#card-abstraction)).
- **Bets.** Only a few bet sizes exist, and raises per street are capped
  ([Bet sizes](#bet-sizes)).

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
| `play/` | the bot, bet translation, luck adjustment, the Slumbot client, several stack depths and Chipzen's rules |
| `validation/` | reference implementations, never shipped |

## Card abstraction

There are 123 million distinct river situations. The blueprint groups them into
buckets and learns one strategy per bucket. The
[`cluster`](../crates/poker-ai/src/bin/cluster.rs) binary builds the groups offline.

| Street | Distinct situations | Described by | Grouped by |
|---|---|---|---|
| Preflop | 169 hand classes | — | not grouped |
| Flop | 1.29 million | histogram of river equities, 50 bins | k-means++ |
| Turn | 13.96 million | the same | k-means++ |
| River | 123.16 million | equity against 8 opponent groups (OCHS), or one equity | k-means++, or an exact 1-D split |

"Distinct" means after merging situations that differ only by swapping suits.

- **Why a histogram on the flop and turn?** A flush draw and a middle pair can have
  the same average equity and play completely differently. The histogram keeps the
  shape: the draw is mostly near 0 or 1, the pair mostly in the middle.
- **Why OCHS on the river?** Two hands with equal equity against a random hand can
  be opposites against a strong range. OCHS measures equity against each of eight
  strength groups instead.
- **Each street is grouped on its own.** The turn does not depend on the flop bucket.
- **Equities are exact.** Every one is a full enumeration, not a sample. All 1081
  possible hands on a board are ranked once and swept in order, O(n log n), instead of
  being compared pair by pair
  ([`features/sweep.rs`](../crates/poker-ai/src/abstraction/features/sweep.rs)).
- **Lookups are cheap.** `HandIndexer` turns a hand and board into a number with no
  gaps, so finding a bucket is one calculation and one array read.

A street without a bucket map uses its exact situations. Training still runs, but on
a table many times larger that never fills up.

## Bet sizes

The real game allows any bet from the minimum to all-in. The blueprint knows only
these sizes, as fractions of the pot after a call:

| Street | Sizes | Notes |
|---|---|---|
| Preflop | 0.4, 0.75, 2.0 | opening to 2, 3 or 6 bb; 3-betting a 2 bb open to 4, 6 or 12 bb |
| Flop, first bet | 0.33, 0.5, 1.0 | |
| Flop, raise | 0.5, 1.0 | |
| Turn | 0.5, 1.0 | |
| River | 0.5, 0.75, 1.0, 1.5 | includes an overbet |

All-in is always available as well, provided it is at least a minimum raise or a
call. A size below the minimum raise is lifted to it, and sizes that come out equal
are merged. Everything is computed in integers, so the tree is the same on every
machine. [options.md](options.md#betting-tree) explains the choice of sizes.

The menus are constants in
[`betting.rs`](../crates/poker-core/src/betting.rs). **Changing one changes the
betting tree, and existing blueprints stop working.**

**Raise caps.** The blueprint also limits the raises on each street, and the first bet
counts as one. At the cap, sized raises disappear but all-in stays. Without it, a real
shove past the cap would have no counterpart in the abstract game.

**Bets that are not on the menu:**

- **While tracking a hand**, an opponent bet is mapped at random to one of its two
  neighbouring sizes, with probabilities that are hard to exploit (pseudo-harmonic
  mapping, Ganzfried & Sandholm 2013). A bet is never mapped to a check, which would
  end the abstract street while the real one goes on.
- **In a river re-solve**, the opponent's actual bet joins the menu, so nothing is
  rounded. Menu sizes within 5% of the pot of it are dropped.
- **A sized raise past the cap** maps to all-in. If the hand then continues, the
  blueprint has no node for it, and later decisions are re-solved from the real
  state.

## Solvers

Every solver here is a form of **counterfactual regret minimization** (CFR). At each
decision it records how much better each action would have done ("regret"), and plays
actions in proportion to their positive regret. In a two-player zero-sum game the
*average* strategy converges to an equilibrium.

| Job | Variant | What is used | Code |
|---|---|---|---|
| Blueprint training | external-sampling MCCFR with DCFR discounting | average strategy | `solver/mccfr/` |
| River re-solve | CFR⁺, both whole ranges at once | average strategy | `resolving/vector_cfr/` |
| Flop and turn search | Linear CFR with sampled boards | average strategy | `resolving/vector_search/` |
| Reference solver | plain or discounted CFR over the full tree | average strategy | `validation/solver/full_cfr.rs` |
| Reference re-solver | CFR⁺ over every pair of hands | last iterate | `validation/solver/predictive.rs` |

Blueprint training combines three ideas:

1. **External sampling** (Lanctot et al. 2009). One player tries every action;
   the cards and the opponent's actions are sampled. This makes an iteration cheap
   enough for a tree that cannot be walked in full.
2. **Discounting** (DCFR, Brown & Sandholm 2019). Early iterations are mostly
   noise, so they count for less. Three numbers control it: α for positive regret, β
   for negative regret, γ for the average strategy
   ([options.md](options.md#discount-schedule)).
3. **Baseline** (VR-MCCFR, Schmid et al. 2019), optional. It subtracts a running
   estimate from sampled values to reduce noise, at the cost of a third number per
   action. Production leaves it off and spends the memory on more buckets.

Lessons from building them:

- **DCFR's advantage is noise suppression.** Without sampling, its average is no
  better than plain CFR's.
- **CFR⁺ needs alternating updates.** Updating both players at once converges far
  more slowly.
- **Predictive CFR⁺ diverged on Leduc** in its simple form, so despite its file name
  `predictive.rs` runs plain CFR⁺.
- **CFR⁺ and sampled boards do not mix well.** In the search's reference test it
  converged several times slower than Linear CFR.
- **A baseline must be stored per action.** One number per decision cancels out and
  does nothing.

## How the bot decides a move

The entry point is `Bot::act` in
[`play/bot/mod.rs`](../crates/poker-ai/src/play/bot/mod.rs).

**1. Catch up.** The real hand is mirrored inside the abstract game. Opponent bets
that are not on the menu are translated as described under [Bet sizes](#bet-sizes).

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
separately for each hand. That is too pessimistic: facing a turn lead it folds
[about twice as often](results.md#folding-to-a-turn-lead) as Slumbot or the blueprint.
It is used only where the alternative is a pot-odds rule that never raises.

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

A new solver feature has to pass each step before the next:

1. **Kuhn poker**: known value −1/18.
2. **Leduc poker**: 288 information sets, value −0.0856.
3. **Push/fold hold'em**: real rules, 338 information sets, converges in a minute.
4. **The full game**, measured by `play expl` and then by a match.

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
- **Raise caps are the main size control.** They belong to the blueprint game; the
  engine itself has no cap.
- **Reproducible by default.** Clustering, serial training and batched training
  repeat bit for bit for a given seed, and a river re-solve does so on any number of
  threads. The exceptions are `--atomic` training, which trades it for speed, and
  the search, which stops on a clock.
- **Heads-up only.** The engine supports six players. Nothing above it does, apart
  from `memory_estimate`, which can size a six-player tree.
