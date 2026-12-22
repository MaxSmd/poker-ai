# Options Guide

Every configurable choice in this repository, what it's for, and what it costs.
Numbers marked **[measured]** come from benchmarks in this repo (M1 Air, 4P+4E
cores, unless noted); everything else is the literature default. Fully-qualified
paths are given once per section.

The one-paragraph version: **train blueprints with `SoaMccfr` + DCFR + baseline
on the atomic path; validate anything new on Kuhn/Leduc/push-fold with the
exact solvers first; resolve subgames with CFR+ warm-started from the
blueprint; switch to the lean store only when RAM is the binding constraint.**

---

## 1. Solver families

| Solver | Use when | Benefits | Drawbacks |
|---|---|---|---|
| `validation::solver::full_cfr::Cfr` (full traversal) | Toy/validation games with enumerable chance (Kuhn, Leduc, curated-deal NLHE) | Exact, zero variance — the correctness oracle every sampled result is validated against | Visits the whole tree every iteration; intractable beyond toy games |
| `solver::mccfr::Mccfr` (external-sampling, HashMap store) | Sampled games without a dense index: uncapped betting trees, partial-coverage abstractions, quick experiments | No precomputed layout needed (mints keys on first visit); carries every refinement (baseline / optimistic / RBP) | ~350 B per info set (5 heap `Vec`s per node) — ~15× the SoA store; HashMap lookups on the hot path |
| `solver::mccfr::SoaMccfr` (flat store) | Production blueprint training on an `IndexedGame` (finite raise cap + full-coverage bucket maps) | 24 B/info set for 2 actions (all-`f32`; the **strategy sum is stochastically rounded**, which is what lets it be f32 without the average freezing past ~1.7e7 visits); array indexing instead of hashing; checkpoint = contiguous arrays; the only path with atomic training | Requires the dense index up front (full-coverage abstraction); no optimistic/RBP (inert on the games it targets) |
| `solver::mccfr::LeanMccfr` (quantized store) | RAM-bound runs only (deep-stack 6-max, very fine abstractions) | **2× fewer accumulator bytes** (12 vs 24 B/info set for 2 actions) at equal wall time and equal convergence **[measured: push/fold 1M iters — lean −0.006 bb vs f32 0.051 bb exploitability]** | Must pair with `Discount::LINEAR` (see §2); serial-only so far (no parallel/atomic path); fixed-point ranges sized for bb-scale utilities |
| `validation::solver::predictive::PredictiveSolver` (CFR+) | Subgame re-solving under a per-decision time budget | Strong **last-iterate** (the deployable output in a 2–5 s resolve) **[measured: Leduc 2k iters — CFR+ last-iterate 0.007 beats vanilla average 0.011; subgame @2k: 0.0055 vs DCFR 0.0294 bb]** | Full-traversal only (subgames are small enough); alternating updates required — simultaneous RM+ converges far worse |
| `validation::solver::best_response` | Measuring, not training | Exact exploitability (NashConv/2) on enumerable games | Enumerable chance only; use `validation::evaluation::local_br` otherwise |

## 2. Discount schedules (`Variant` / `Discount`)

All three run through the same solvers; a schedule is one constant.

| Schedule | Use when | Benefits | Drawbacks |
|---|---|---|---|
| `Variant::Vanilla` | Baseline comparisons, theory sanity checks | Simplest; textbook guarantees; under sampling the best of the three at small budgets **[measured: `bench_discount`]** | Early-iteration noise never decays; falls behind at large budgets |
| `Discount::RECOMMENDED` (DCFR 1.5/0/2) — **default** | Everything, unless quantizing | Never the worst at any budget measured; β=0 lets actions crushed by early noise recover instantly | β=0 keeps regrets **bounded** ⇒ fundamentally incompatible with 16-bit storage (quantization noise swamps a non-growing signal — proven by the rejected bf16 experiment) |
| `Discount::LINEAR` (LCFR 1/1/1) | Required companion of the lean store | Regrets **grow** with t ⇒ fixed-point error becomes relatively negligible (the Pluribus int-storage regime) | With this solver's lazy (per-visit) discount it converges 3–25× worse than DCFR on Leduc and curated NLHE **[measured: `bench_discount`]** — pay that only for the lean store's memory |

These were measured under sampling by `examples/bench_discount.rs` (exact
exploitability, equal iterations, Leduc and curated NLHE up to 20 bb; the
tables are in its header):

- `(1.5, 1, 2)` — once floated here as a quantization-friendly middle ground —
  is the worst schedule tried, 4–25× behind the default.
- `(1.5, 0.5, 2)`, the DCFR paper's own alternative, starts slower than the
  default and then overtakes it by 2.6× (12 bb) to 13× (20 bb) at 1.6M
  iterations.  The crossover moves out with game size and the 200 bb blueprint
  sits near it, so this is a candidate for one `play expl` A/B on a longer
  run, not a new default.

## 3. MCCFR refinements (builder flags)

| Flag | Use when | Benefits | Drawbacks |
|---|---|---|---|
| `.with_baseline()` (VR-MCCFR control variate) | On by default; `train blueprint --no-baseline` turns it off | Unbiased variance reduction **[measured: Kuhn ~20% / Leduc ~10% lower sd]** | Third accumulator (+4 B/action f32 = **a third of the table**, +2 B lean) and ~20% fewer nodes per second on the atomic path, for an exploitability change of −6%…+11% at equal iterations **[measured: `bench_discount baseline`, Leduc + curated NLHE ≤ 12 bb]** — on those games it does not pay at equal memory and time; unmeasured at 200 bb. Baselines must be **per-action** — a per-info-set scalar cancels out algebraically and does nothing |
| `.with_optimistic()` (predictive updates, `R += 2rₜ − r_{t−1}`) | Last-iterate experiments only | Accelerates the last iterate | We deploy the γ-averaged strategy, where it **regressed** on push/fold **[measured: 130.7 vs 111.5 mbb/g]**; extra `prev_inst` array; no multiplayer guarantee |
| `.with_pruning()` (Regret-Based Pruning) | Deep trees under Vanilla/CFR+ where negative regret accumulates | Skips hopeless branches **[measured: Kuhn converged at ~91% of node visits]** | Partly conflicts with DCFR (β=0 keeps regrets above θ ⇒ no-op); θ must be deep relative to the game's regret scale or it breaks *mixed* equilibria (shallow θ on Kuhn: 0.1 expl) |
| `.with_atomic_pruning()` (`train blueprint --prune=BB`) | Atomic training with β > 0 | Pluribus-style: 95% of iterations skip actions with regret below −BB that regret matching would not play, unless they end the hand; no per-action memory | **Does not pay on small exact games [measured, `bench_discount prune`, equal iterations, 6 seeds: at θ = 300 bb curated 12 bb NLHE visits 58% of the nodes but is 8× more exploitable, Leduc 87% and 1.5×; at 1000, 89% and 1.4×, Leduc 97% and equal]**. Unmeasured at 200 bb, where far more branches are hopeless; refused at β = 0, where it cannot fire |
| `save_checkpoint` / `load_checkpoint` | Any run longer than a coffee | Atomic write (tmp+rename); resume is **bit-identical** to an uninterrupted run; interruption costs ≤ one chunk | None — always checkpoint |

## 4. Training execution paths

| Path | Determinism | Scaling | Use when |
|---|---|---|---|
| `train` / `train_fast` (serial; clone / zero-alloc cursor) | Bit-reproducible per seed; clone and cursor are **bit-identical** to each other | 1 core (~6.8M nodes/s on the cap-2 blueprint) **[measured]** | Debugging, validation, anything needing exact reproducibility |
| `train_parallel` / `train_parallel_fast` (deterministic mini-batch) | Bit-reproducible per (seed, batch) | Merge-bound: 1.09× on the blueprint locally, ~7 effective cores on a 64-core server **[measured]** | Reproducible parallel runs where the ceiling is acceptable |
| `train_atomic` (lock-free CAS, `SoaMccfr` only) | **Not** bit-reproducible (thread interleaving races float order) | Near-linear: 4.5× on 4 P-cores, 5.05× with E-cores **[measured: 34.3M nodes/s vs 7.4M batched]** | **Production blueprint training** — the many-core default (`--atomic`) |

The absolute figures above predate the per-deal cursor caches (card buckets
and showdown ranks computed once per deal, table slots taken from the tree
node rather than per-info-set arrays).  Same-session A/B of those, atomic ×4
on an M1: **12.9M → 23.1M nodes/s** on the in-cache 20 bb tree and
**9.6M → 17.7M** on a 100 bb tree with a 340 MB table (`bench_train_paths
big`, the regime the blueprint trains in); serial results are bit-identical.

Convergence of the atomic path is gated by exploitability against the serial
reference (per-hand strategy diffs are the wrong gate — two *serial* seeds
differ by the same Monte-Carlo noise, ~0.05 mean at 1M iterations).

## 5. Games (validation ladder)

| Game | Role |
|---|---|
| `validation::games::kuhn` / `validation::games::leduc` | Known-solution gates (value −1/18; 288 info sets, −0.0856) — every solver feature must converge here first |
| `validation::games::nlhe` (curated 4-deal HU) | Proves solver-over-real-engine wiring with enumerable chance |
| `games::push_fold` | First *converging* real-mechanics blueprint (338 info sets, known Nash shove charts) — the standing benchmark game for store/path experiments |
| `games::blueprint::BlueprintHoldem` | The real target: sampled deals, per-street card buckets, raise-capped betting, optional dense indexing |

Trait tiers: `Game` (clone-based, clarity) → `CursorGame` (zero-alloc
apply/undo — 1.31× **[measured]**) → `IndexedGame` (dense info-set index ⇒ SoA
stores). Implement the deepest tier the game can support.

## 6. Card abstraction (offline `cluster` build)

| Option | Use when | Benefits | Drawbacks |
|---|---|---|---|
| Pre-flop: 169 canonical classes | Always (exact, free) | Lossless under suit isomorphism | — |
| Flop/turn: equity-distribution histograms → K-means++ | Always | Exact features via the O(n log n) board sweep (~45× the old MC build **and** noise-free) | K-means is a local optimum (seeded, deterministic) |
| River default: scalar equity → exact 1-D DP (`cluster_1d`) | RAM-constrained builds | Globally optimal buckets for the scalar feature; cheap (river full build in seconds) | Equity-vs-uniform is a lossy 1-D projection — a hard fidelity ceiling no bucket count fixes (99 vs AA conflated on wet boards) |
| River OCHS: 8-dim equity-vs-hand-class (`POKER_AI_RIVER_OCHS=1`) | Server builds (the production choice) | Strictly dominates scalar at every bucket count **[measured: +12% @k=8 → +38% @k=50 held-out RMSE; scalar@50 never reaches OCHS@8]**; solver-side RAM unchanged | Offline equity cache is 8× (≈3.9 GB river full); k-means instead of exact DP |
| `POKER_AI_CLUSTER_MEM_GB` | Sizing the build to the machine | Skips any street whose flat cache exceeds the budget (default 1.5 GB) | Skipped street = unabstracted at train time (info sets won't plateau — that's the signal) |

Bucket counts (positional args to `cluster`, defaults 1500/1500/3000). Coarse
is a *feature* in this architecture — the resolver re-solves at play time, so
blueprint buckets are a prior, not the ceiling. Decide on measured `play expl`
numbers, not a priori.

## 7. Betting abstraction (`BlueprintHoldem` policy, not engine)

| Option | Effect | Trade-off |
|---|---|---|
| `with_raise_cap(n)` | Dominant tree-size lever **[measured: HU 20bb — cap-1 1.35M info sets / cap-2 4.63M / cap-3 5.84M; 6-max 20bb — 2.4B / 6.8B / 8.6B]** | Off-tree opponent raises are handled by the resolver (subgame rooted at the actual state), so a low cap costs less than it looks |
| Bet-size menus (`poker-core/betting.rs`) | 3 flop / 3 turn / 4 river pot fractions | Each size multiplies through every later street; trimming `TURN_BET_FRACS` 3→2 is the cheapest standing memory win |
| `abstract_bet_size` (nearest-size mapping) | Maps raw opponent bets onto the abstraction | Nearest-size; pseudo-harmonic mapping (Ganzfried & Sandholm) is the known upgrade, unimplemented |

The engine itself (`poker-core`) is deliberately uncapped and faithful; all
abstraction lives in the game layer. `memory_estimate` prints the exact
footprint for any stack × cap × bucket configuration (2-player and 6-max)
before you commit a server to it.

## 8. Regret storage

| Store | B/info set (2 actions) | Use when | Notes |
|---|---|---|---|
| HashMap `Node` (f64) | ~350 | Toy games, non-indexed games | Correctness-first; carries all refinements |
| `RegretTable` (SoA) — **default** | 24 + 5 index | All current blueprint training | f64 math, f32 storage throughout; strategy sums stochastically rounded (RTN freezes them past ~1.7e7 visits); only store with parallel/atomic/checkpoint paths |
| `LeanTable` (i16/u16 quantized) | 12 + 5 index | RAM-bound only | Requires LCFR; RTN regrets + stochastic-rounded strategy sums + quantized-EMA baselines; saturation halves an info set (strategy-preserving). Rejected sibling: bf16+SR under DCFR (~4× convergence regression — do not revisit without re-reading `lean_table.rs`'s doc) |

Long-run averaging: float sums (of any width) lose sub-ulp increments once the
accumulated total dwarfs the per-visit contribution — in f32 the deployed
average silently froze after ~25M visits per info set. Fixed by storing the
strategy sum in **f64** (exact past 10^15 visits; +4 B/slot). The lean store is
naturally immune: integer sums never drop an increment, and saturation halving
resets the magnitude.

## 9. Re-solving (play-time) options

| Option | Use when | Benefits | Drawbacks |
|---|---|---|---|
| `SubgameSolver` + `SolverKind::Predictive` (CFR+) — **default** | Heads-up subgame resolves | Best strategy per unit of time budget (last-iterate) | Heads-up semantics |
| `SolverKind::Dcfr` (average) | The designated multiway fallback | Average-strategy safety when CFR+'s guarantees lapse | Slower to the same quality **[measured: 0.0294 vs 0.0055 bb @2k iters]** |
| `with_warm_start` (blueprint-seeded regrets) | Every resolve | Enormous head start **[measured: 3 iters — cold 3.27 bb vs warm 0.0048 bb]** | Warm-start `scale` must track pot size or it washes out |
| `CheckdownLeafEval` | Local testing; fallback | Exact all-in-equity leaves, no artifacts needed | Assumes check-down — blind to future betting leverage |
| `MultiContinuationLeaf` (K=4 pot-scale continuations) | Depth-limited resolves | The depth-limited-solving fix: opponent picks among K continuations **[measured: K-aware resolve 0.003 bb vs 1.31 bb exploitable in the K=4 game — ~400×]** | Constructed continuations, not blueprint-derived (a blueprint-value-table backend was tried and dropped: those values don't factorize inside vectorized CFR — production instead deals the river as explicit chance, §9b) |
| `validation::resolving::gadget` + `continual` (CFV re-solving) | Multi-street play | Provable safety (opponent held to carried CFVs); warm re-entry **[measured: ~2× fewer iters from a coarse carry, up to ~1000× on re-entry]** | Explicit-deal enumeration — fine for narrowed ranges |
| `resolving::vector_cfr` | Full-range (1326×1326) river resolves | Public-tree vectorization **[measured: ~1.1M-deal equivalent in ~1.3 s; agrees with the explicit oracle to 0.0001 bb]** | Complete-board subgames only; depth-limit leaves panic rather than mis-score |

## 9b. Live play (`play slumbot`, `src/play/`)

| Option | Use when | Benefits | Drawbacks |
|---|---|---|---|
| River re-solve (**default**) | Every river decision | Full-range vectorized CFR⁺ from the *real* public state — real pot/stacks, so bet-translation error vanishes on the deepest street; ~1–2 s/decision | — |
| Safe river solve (**default**; `--river-trusting` for the old one, `--no-river-gadget`) | The river re-solve above | Rooted at the *opponent's* last decision with its actual bet in the menu, so the solve works out which hands bet; the opponent is held to its blueprint values (min. 20% of its range always plays on). Trusting the blueprint instead raised 47% into a half-pot bet and gave a best response 1.21 bb of a 4 bb pot; this 19% and 0.05 bb **[measured on one river with a solved one-raise blueprint; not yet on the trained blueprint or against Slumbot — `scripts/river_check.sh`]** | The tree also covers the opponent's other actions, so a solve costs more (`play river` prints s/solve) |
| `--resolve-turn` (**off by default**) | Turn decisions | Re-solves the turn with the K-continuation leaf. Off because it over-folds: on 792 replayed Slumbot turn leads it folds 81% (Slumbot 43%, blueprint 40%) — the leaf lets the opponent choose the river pot size per hand | `--turn-full-river` solves the real river betting instead (exact; 798 s/decision, offline only) |
| `--search` (off by default) | Flop and turn decisions where the abstraction is in sync | Depth-limited search in the blueprint's own game, vectorized over both whole ranges (Linear CFR, warm-started at the blueprint); at each leaf both players pick one of four blueprint continuations (unbiased / fold- / call- / raise-biased), valued exactly on a sampled runout (Modicum, Pluribus). Safe by default: a gadget lets each opponent hand take its blueprint value instead. **[measured vs Slumbot: safe −6.8 ± 22.0 over 20k hands; blueprint alone −19.6 ± 27 over 10k; `--search-unsafe` −32.2 ± 21.2 and −33.6 ± 24.1]** | 6 s per flop, 2 s per turn decision (`--search-flop-ms`, `--search-ms`); quality bounded by the blueprint it continues with |
| `--turn-checkdown` | Speed A/Bs | Turn resolves fall back to the K-continuation check-down cut | Reintroduces the leaf model the full-river mode removes |
| `--resolve-flop` | Flop decisions (experimental) | K-continuation cut at the undealt turn | Slowest; leaf model on the turn boundary |
| Continual re-solving (**default**) | Multiple resolves per hand | Carries the opponent's CFVs **at the child our action reached** and gadget-constrains the next resolve **within the street** (opponent actions leave the carry as a safe upper bound); dropped at each board reveal, where it would average over the new card; our own range is updated with the resolve's played (purified) strategy, never the blueprint's. Before 2026-09 the bot carried root CFVs across streets and used blueprint likelihoods | `--no-continual` for independent per-decision resolves |
| `--no-resolve` (blueprint throughout) | Debugging; latency-sensitive runs | Instant decisions, pure blueprint quality | Off-tree river bets only handled by translation, not by solving |
| Pseudo-harmonic bet mapping (always on) | Opponent uses off-tree sizes | Randomized, boundary-indifferent mapping — much harder to exploit than nearest-size | Bets are never mapped to passive actions (desync-safe), so a min-bet reads as the smallest abstract size |
| `--purify=X` (default 0.1) | Live play | Drops low-probability noise actions (trembling-hand cleanup) | Slightly narrows the mixed strategy; `0` to sample raw |
| `--river-cap=N` / `--iters=N` | Tuning resolve depth vs latency | Bounds the resolve tree at deep stacks | Cap too low misses raise wars; iters too low leaves the resolve unconverged |
| Bayes range tracking (always on) | Feeds the river resolve | `P(action｜hand)` blueprint updates + card removal each decision | Ranges are blueprint-consistent, not opponent-adaptive |

## 10. Evaluation toolkit

| Tool | Use when | Caveat |
|---|---|---|
| `best_response::exploitability` | Enumerable games — the exact gate | Doesn't exist for sampled games |
| `evaluation::exploitability::push_fold_exploitability` | Push/fold benchmarks | Decoupled estimator (removes max-over-noise bias); reads slightly negative within noise near Nash |
| `validation::evaluation::local_br` (sampled BR) | Non-enumerable games `vector_br` can't drive (it is `BlueprintHoldem`-specific) — e.g. future multiway | Lower bound; needs large sample counts to be meaningful (its in-loop `--expl` trainer flag was removed for exactly that reason); commit argmax per *info set*, never per node (clairvoyance trap) |
| `evaluation::vector_br` (`play expl`) | **The blueprint quality metric**: abstract-game BR — betting/ranges exact, flops + turn/river Monte-Carlo (`--board-samples`, default 2). Exact turn/river enumeration (`--board-samples=0`) is refused above 6 bb: the deep tree × 48 × 44 runouts does not finish | Sampling makes the BR-max mildly upward-biased; use a fixed seed so old-vs-new A/Bs share the bias. Abstract-game number, not full-NLHE exploitability |
| `play::luck` + action luck (luck-adjusted scoring, always on in `play slumbot` and `play lbr`) | Match A/Bs | Unbiased AIVAT-style corrections: card luck at each reveal, plus `v(chosen) − Σπ·v` at each of our re-solved decisions (values from the resolve); adjusted bb/100 CIs shrink with both removed |
| `validation::evaluation::aivat` | Conceptual oracle for `play::luck` (validated on enumerable games) | ~3× tighter stderr **[measured on Leduc: 0.0080 vs 0.0247]**, unbiased |

## 11. CLI & environment quick reference

```
train [iters] [stack_bb] [seed]            push/fold trainer (HashMap path)
      --soa                                flat-store path
      --atomic[=N]                         lock-free training, N threads (default: all)
      --parallel[=BATCH]                   deterministic mini-batch
      --optimistic --rbp                   Phase-3 refinements (serial HashMap path)
      --resume                             continue from checkpoint
      --chunk=N --expl-every=N             progress/checkpoint/eval cadence
      --data=DIR                           artifact directory (default data/)
train blueprint [iters] [stack] [seed]     full HU blueprint
      --cap=N|P,F,T,R --soa --atomic --prune=BB --data=DIR    (see README §3; measure with play expl)
train compare                              before/after table of the refinements
cluster [cap] [seed] [flop turn river]     card abstraction build
      --data=DIR                           output directory (default data/)
      POKER_AI_CLUSTER_MEM_GB=8            per-street cache budget
      POKER_AI_RIVER_OCHS=1                OCHS river feature
memory_estimate [flop turn river]          exact footprint matrix (2p + 6-max)
      POKER_AI_ESTIMATE_STATES=N           betting-tree memo cap
      POKER_AI_ESTIMATE_CAPS="2;3;3,2,2,1" cap rows (per-street specs allowed)
play slumbot [hands]                       live match vs slumbot.com (raw + luck-adjusted bb/100 ± CI)
      --cap=N|P,F,T,R --no-resolve --resolve-turn --resolve-flop
      --search --search-ms=N --search-flop-ms=N --no-search-flop --search-unsafe --search-k=K --search-bias=X
      --turn-full-river --runout-sample=N --no-continual
      --iters=N --turn-iters=N --river-cap=N --continuations=L --purify=X --seed=N
      --log-hands=PATH --token=T | --username=U --password=P
play expl                                  abstract-game exploitability (vectorized BR)
      --flops=N|all --board-samples=N --seed=N [--data --stack-bb --cap --policy]
      # default: 16 flops, 2 turn/river samples/reveal; progress on stderr
play chart                                 preflop strategy grids + SB size mix
play compact                               rewrite a hashed-key blueprint strategy in the dense format
      --out=PATH [--data --stack-bb --cap --policy]   # ~1/5 the size; verified against the original
scripts/train_wandb.py -- <train args>     W&B tracking wrapper
POKER_AI_METRICS=1                         emit @wandb metric lines (no-op otherwise)
```
