# Card abstraction

There are 123 million distinct river situations. The blueprint groups them into
buckets and learns one strategy per bucket. The
[`cluster`](../crates/poker-ai/src/bin/cluster.rs) binary builds the groups offline;
see [usage.md](usage.md#2-build-the-card-abstraction-cluster) for how to run it.

## What is grouped, and how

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
  strength groups instead. It gave better buckets at every count tested: 12% lower
  error at 8 buckets, 38% at 50 (`examples/bench_ochs.rs`). Production uses it. It is
  off by default because its cache is 8 times larger (3.9 GB).
- Each street is grouped on its own. The turn does not depend on the flop bucket.

A street without a bucket map uses its exact situations. Training still runs, but on
a table many times larger that never fills up.

## How many buckets

| | Flop | Turn | River |
|---|---|---|---|
| Production (`scripts/retrain.sh`) | 12000 | 12000 | 1200 |
| Default of `cluster` and `memory_estimate` | 1500 | 1500 | 3000 |

**Spend on the flop and turn.** The river holds most of the information sets, so it
looks like the place for more buckets. The evidence points the other way: a retrain
that went from 500/500/800 to 1500/1500/800 buckets made the blueprint 3.85 times less
exploitable without touching the river. (It also trained longer and changed the
smallest preflop open, so not all of that is due to buckets.) Mistakes on early streets
are reached more often and carry into every later one, and the river is re-solved at
the table anyway.

Check a new count with `memory_estimate` before building it.

## How the features are computed

- **Exactly.** Every equity is a full enumeration, not a sample.
- **One board at a time.** All 1081 possible hands on a board are ranked once and
  swept in order, O(n log n), instead of being compared pair by pair
  ([`features/sweep.rs`](../crates/poker-ai/src/abstraction/features/sweep.rs)).
- **Stored flat.** `HandIndexer` turns a hand and board into a number with no gaps,
  so finding a bucket is one calculation and one array read.
