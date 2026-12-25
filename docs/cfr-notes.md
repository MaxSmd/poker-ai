# Solver notes

Every solver here is a form of **counterfactual regret minimization** (CFR). At each
decision it records how much better each action would have done ("regret"), and plays
actions in proportion to their positive regret. In a two-player zero-sum game the
*average* strategy converges to an equilibrium.

This page says which variant runs where. Costs and measurements are in
[options.md](options.md).

| Job | Variant | What is used | Code |
|---|---|---|---|
| Blueprint training | external-sampling MCCFR with DCFR discounting | average strategy | `solver/mccfr/` |
| River re-solve | CFR⁺, both whole ranges at once | average strategy | `resolving/vector_cfr/` |
| Flop and turn search | Linear CFR with sampled boards | average strategy | `resolving/vector_search/` |
| Reference solver | plain or discounted CFR over the full tree | average strategy | `validation/solver/full_cfr.rs` |
| Reference re-solver | CFR⁺ over every pair of hands | last iterate | `validation/solver/predictive.rs` |

## Blueprint training

1. **External sampling** (Lanctot et al. 2009). One player tries every action;
   the cards and the opponent's actions are sampled. This makes an iteration cheap
   enough for a tree that cannot be walked in full.
2. **Discounting** (DCFR, Brown & Sandholm 2019). Early iterations are mostly
   noise, so they count for less. Three numbers control it: α for positive regret, β
   for negative regret, γ for the average strategy. The code's default is
   (1.5, 0, 2); production trains with (1.5, 0.5, 2).
3. **Baseline** (VR-MCCFR, Schmid et al. 2019), optional. It subtracts a running
   estimate from sampled values to reduce noise, at the cost of a third number per
   action. Production leaves it off and spends the memory on more buckets.

Two refinements work only with the hash-map solver and are not used in production:
optimistic updates (Farina et al. 2021) and regret-based pruning (Brown & Sandholm
2015). A Pluribus-style pruning exists for the atomic trainer and has not paid off so
far.

Regret and average strategy are stored as `f32`, with the arithmetic done in `f64`.
The average needs a special kind of rounding; see
[memory-budget.md](memory-budget.md#why-the-average-strategy-is-rounded-at-random).

## Lessons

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

## Validation order

A new solver feature has to pass each step before the next:

1. **Kuhn poker**: known value −1/18.
2. **Leduc poker**: 288 information sets, value −0.0856.
3. **Push/fold hold'em**: real rules, 338 information sets, converges in a minute.
4. **The full game**, measured by `play expl` and then by a match.

There is no six-player step, because there is no six-player blueprint or solver.
