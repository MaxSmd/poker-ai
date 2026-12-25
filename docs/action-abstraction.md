# Bet sizes

The real game allows any bet from the minimum to all-in. The blueprint knows only
these sizes, as fractions of the pot after a call:

| Street | Sizes | Notes |
|---|---|---|
| Preflop | 0.4, 1.0, 2.0 | opening to 2, 3.5 or 6 bb |
| Flop | 0.33, 0.67, 1.0 | |
| Turn | 0.5, 0.75, 1.0 | |
| River | 0.5, 0.75, 1.0, 1.5 | includes an overbet |

All-in is always available as well, provided it is at least a minimum raise or a
call. A size below the minimum raise is lifted to it, and sizes that come out equal
are merged.

- **Raises use the same fractions as bets.** There is no separate raise menu.
- **0.4 preflop is exactly a minimum raise.** It was 0.5 (2.5 bb) until July 2026;
  a real minimum open now matches a menu size instead of being rounded up.
- **The flop has no half-pot size**, although Slumbot's first flop bet is half
  the pot more than 90% of the time. Adding it means retraining.
- **All sizes are computed in integers**, so the tree is the same on every machine.

The menus are constants in
[`betting.rs`](../crates/poker-core/src/betting.rs). Changing one changes the betting
tree, and existing blueprints stop working.

## Raise caps

The blueprint also limits the raises on each street, and the first bet counts as
one. This is the largest lever on memory: at 200 bb with the production buckets, a
cap of 3 everywhere needs 3.90 billion table slots, and the production caps of
3,3,2,1 need 2.43 billion.

At the cap, sized raises disappear but **all-in stays**. Without it, a real shove
past the cap would have no counterpart in the abstract game.

## Bets that are not on the menu

- **While tracking a hand**, an opponent bet is mapped at random to one of the two
  nearest sizes ([architecture.md](architecture.md#how-the-bot-decides-a-move)).
- **In a river re-solve**, the opponent's actual bet joins the menu, so nothing is
  rounded. Menu sizes within 5% of the pot of it are dropped.
- **A sized raise past the cap** maps to all-in. If the hand then continues, the
  blueprint has no node for it, and later decisions are re-solved from the real
  state.
