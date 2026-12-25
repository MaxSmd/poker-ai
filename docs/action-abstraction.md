# Bet sizes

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
are merged.

- **Raises use the same fractions as bets, except on the flop.** What lies behind a
  flop raise was 71% of the table and happened on 6% of flops, so raises there get
  two sizes.
- **0.4 preflop is exactly a minimum raise.** It was 0.5 (2.5 bb) until July 2026;
  a real minimum open now matches a menu size instead of being rounded up.
- **Slumbot's commonest sizes are on the menu**: its first flop bet is half the pot
  94% of the time, and it 3-bets a 2 bb open to 6 bb every time.
- **The menu changed in December 2026.** Before that it was preflop 0.4, 1.0, 2.0;
  flop 0.33, 0.67, 1.0; turn 0.5, 0.75, 1.0. `data/bp_fine` was trained on that one
  and needs a build from before the change. What the new menu gains against Slumbot
  is unmeasured.
- **All sizes are computed in integers**, so the tree is the same on every machine.

The menus are constants in
[`betting.rs`](../crates/poker-core/src/betting.rs). Changing one changes the betting
tree, and existing blueprints stop working.

## Raise caps

The blueprint also limits the raises on each street, and the first bet counts as
one. This is the largest lever on memory: at 200 bb with the production buckets, a
cap of 3 everywhere needed 3.90 billion table slots on the old menu, and the
production caps of 3,3,2,1 needed 2.43 billion. On today's menu they need 1.11 billion.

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
