//! Tests for the vectorized public-tree solver.
//!
//! The load-bearing ones cross-check against the explicit-deal `Subgame`
//! oracle — the whole reason that slower solver is kept.

use super::keys::MARKER_CONTINUATION;
use super::node::{valid_reach, NodeKind};
use super::*;
use crate::validation::resolving::leaf_eval::CheckdownLeafEval;
use crate::validation::resolving::subgame::Subgame;
use crate::validation::solver::best_response::{best_response_value, exploitability, profile_value};
use crate::resolving::belief_state::combo_index;
use poker_core::{legal_actions, make_card};
use poker_core::state::MAX_PLAYERS;

fn river_board() -> [u8; 5] {
    // A♣ K♦ 9♥ 4♠ 2♣
    [make_card(12, 0), make_card(11, 1), make_card(7, 2), make_card(2, 3), make_card(0, 0)]
}

fn turn_board() -> [u8; 5] {
    // A♣ K♦ 9♥ 4♠ + (river undealt)
    [make_card(12, 0), make_card(11, 1), make_card(7, 2), make_card(2, 3), NO_CARD]
}

fn flop_board() -> [u8; 5] {
    // A♣ K♦ 9♥ + (turn, river undealt)
    [make_card(12, 0), make_card(11, 1), make_card(7, 2), NO_CARD, NO_CARD]
}

/// A clean heads-up public root reached by checking/calling to `target_street`
/// (no extra money); holes are placeholders overwritten per hand.
fn public_root_at(board: [u8; 5], stack: u32, target_street: u8) -> GameState {
    let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
    let mut used = 0u64;
    for &c in &board {
        if c != NO_CARD {
            used |= 1 << c;
        }
    }
    let mut spare = (0u8..52).filter(|&c| used & (1 << c) == 0);
    holes[0] = [spare.next().unwrap(), spare.next().unwrap()];
    holes[1] = [spare.next().unwrap(), spare.next().unwrap()];
    let mut gs = GameState::new(2, 2, 1, [stack; MAX_PLAYERS], holes, board, 0);
    while gs.street < target_street && !gs.is_terminal() {
        let acts = legal_actions(&gs);
        let act = if acts.contains(&Action::Check) { Action::Check } else { Action::Call };
        gs.apply_action(act);
    }
    gs
}

/// A clean heads-up river public root (check/call to the river).
fn public_root(board: [u8; 5], stack: u32) -> GameState {
    public_root_at(board, stack, 3)
}

/// The default resolve with a multi-valued depth-limit leaf over `scales`.
fn with_continuations(scales: Vec<f64>) -> ResolveConfig {
    ResolveConfig { continuations: scales, ..ResolveConfig::default() }
}

/// A full-river turn resolve capped at `raise_cap` raises.
fn full_river_cfg(raise_cap: u32) -> ResolveConfig {
    ResolveConfig { full_river: true, ..ResolveConfig::capped(raise_cap) }
}

fn duel_ranges() -> [BeliefState; 2] {
    [
        BeliefState::from_hands(&[
            [make_card(12, 1), make_card(12, 2)], // trips (nuts-ish)
            [make_card(6, 0), make_card(5, 0)],   // air
        ]),
        BeliefState::from_hands(&[
            [make_card(8, 0), make_card(8, 1)],   // bluff-catcher
            [make_card(10, 0), make_card(9, 1)],  // weak
        ]),
    ]
}

#[test]
fn vectorized_resolve_agrees_with_explicit_oracle() {
    // The main cross-check: the vectorized public-tree solver and the
    // explicit-deal Subgame solve the SAME river game.  The vectorized
    // strategy, scored inside the explicit oracle by exact best response,
    // must reach the same near-optimal exploitability.
    let beliefs = duel_ranges();
    let resolved = solve_vectorized(
        &public_root(river_board(), 20),
        &beliefs,
        &ResolveConfig::default(),
        1_200,
    );
    assert!(resolved.info_sets > 0, "must emit strategy");

    let leaf = CheckdownLeafEval::new(); // unused on a complete board
    let oracle = Subgame::new(public_root(river_board(), 20), &beliefs, &leaf);
    let expl = exploitability(&oracle, &resolved.strategy);
    println!("vectorized river resolve exploitability (in the explicit oracle): {expl:.5} bb");
    assert!(expl < 0.05, "vectorized resolve should be near-optimal in the oracle game, got {expl}");
}

#[test]
fn vectorized_turn_resolve_agrees_with_explicit_oracle() {
    // Turn resolving: the vectorized public-tree solver cuts at the undealt
    // river and scores each turn leaf by the runout-averaged check-down
    // showdown (`RunoutShowdown`).  The explicit-deal `Subgame` with the
    // `CheckdownLeafEval` cuts the SAME tree at the river with the SAME
    // check-down value, so the vectorized strategy, scored by exact best
    // response inside that oracle, must reach the same near-optimal
    // exploitability — exactly the river cross-check, one street earlier.
    let beliefs = duel_ranges();
    let root = public_root_at(turn_board(), 20, 2);
    assert_eq!(root.street, 2, "root should be on the turn");

    let resolved = solve_vectorized(&root, &beliefs, &ResolveConfig::default(), 1_500);
    assert!(resolved.info_sets > 0, "must emit strategy");

    let leaf = CheckdownLeafEval::new();
    let oracle = Subgame::new(public_root_at(turn_board(), 20, 2), &beliefs, &leaf);
    let expl = exploitability(&oracle, &resolved.strategy);
    println!("vectorized turn resolve exploitability (in the explicit oracle): {expl:.5} bb");
    assert!(expl < 0.05, "vectorized turn resolve should be near-optimal in the oracle game, got {expl}");
}

#[test]
fn k_continuation_inserts_a_chooser_node_owned_by_the_opponent() {
    // Fast structural guard for the continuation wiring (the exploitability
    // cross-check below proves the semantics but is minutes-slow): a K > 1
    // turn resolve must insert, at its depth-limit leaf, a continuation-choice
    // Decision owned by the chooser with one `RunoutShowdown` child per scale
    // at a non-decreasing (inflated) pot — and a K = 1 resolve must not.
    let beliefs = duel_ranges();
    let root = public_root_at(turn_board(), 20, 2);
    let chooser = 1 - root.current_player();
    let scales = vec![0.0, 0.75, 1.5, 3.0];

    let solver = VectorCfr::new(&root, &beliefs, &with_continuations(scales.clone()));
    let mut choosers = 0;
    for k in &solver.kinds {
        let NodeKind::Decision { player, children, marker: MARKER_CONTINUATION, .. } = k else {
            continue;
        };
        choosers += 1;
        assert_eq!(*player, chooser, "the opponent chooses the continuation");
        assert_eq!(children.len(), scales.len(), "one action per continuation");
        let pots: Vec<f64> = children
            .iter()
            .map(|&c| match solver.kinds[c] {
                NodeKind::RunoutShowdown { half_pot } => half_pot,
                _ => panic!("a continuation child must be a runout showdown"),
            })
            .collect();
        for w in pots.windows(2) {
            assert!(w[1] > w[0], "each later continuation inflates the pot: {pots:?}");
        }
    }
    assert!(choosers > 0, "a K > 1 turn resolve must contain a continuation-choice node");

    // K = 1 stays a plain leaf — no chooser nodes.
    let single = VectorCfr::new(&root, &beliefs, &ResolveConfig::default());
    assert!(
        !single.kinds.iter().any(|k| matches!(k, NodeKind::Decision { marker: MARKER_CONTINUATION, .. })),
        "a single-continuation resolve must not insert chooser nodes"
    );

    // The emitted strategy (chooser nodes included) is valid — a handful of
    // iterations suffices, the strategy-sum normalizes at any count.
    let resolved = solve_vectorized(&root, &beliefs, &with_continuations(scales), 20);
    for probs in resolved.strategy.values() {
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "strategy must be a distribution, got {sum}");
    }
}

#[test]
#[ignore = "K-aware turn resolve + two exact-BR passes over the multi-valued \
            oracle is minutes-slow; k_continuation_inserts_a_chooser_node guards the wiring"]
fn vectorized_multi_continuation_is_more_robust_than_single() {
    // A turn resolve that lets the opponent pick among
    // K continuations at the depth-limit leaf is less exploitable — measured
    // IN the explicit K-continuation oracle by exact BR (which may choose
    // continuations adversarially) — than one resolved assuming a single
    // check-down.  This is the depth-limited-solving headline, and it also
    // proves the vectorized chooser nodes key-match the oracle's (else the K=4
    // resolve's continuation policy would be ignored and buy nothing).
    use crate::validation::resolving::leaf_eval::MultiContinuationLeaf;
    let beliefs = duel_ranges();
    let scales = vec![0.0, 0.75, 1.5, 3.0]; // == MultiContinuationLeaf default
    let root = || public_root_at(turn_board(), 20, 2);

    // A: resolved aware of the K = 4 choice.  B: resolved assuming one.
    let a = solve_vectorized(&root(), &beliefs, &with_continuations(scales.clone()), 2_000);
    let b = solve_vectorized(&root(), &beliefs, &ResolveConfig::default(), 2_000);

    // Both scored in the SAME multi-valued oracle (the adapting opponent).
    let leaf = MultiContinuationLeaf::with_scales(scales);
    let game = Subgame::new(root(), &beliefs, &leaf);
    let expl_a = exploitability(&game, &a.strategy);
    let expl_b = exploitability(&game, &b.strategy);
    println!(
        "vectorized multi-valued-leaf robustness — K=4-resolved: {expl_a:.5} bb, single-resolved: {expl_b:.5} bb"
    );
    assert!(
        expl_a < expl_b,
        "the continuation-aware resolve ({expl_a}) must be less exploitable than the naive one ({expl_b})"
    );
}

#[test]
fn resolve_is_bit_identical_across_thread_counts() {
    // The traversal runs sibling subtrees concurrently.  That is only sound to
    // ship because siblings touch disjoint stores and every combination back
    // into a parent happens serially in child order — so no float addition is
    // ever re-associated by the thread schedule, and a resolve is bit-exactly
    // reproducible whatever box it lands on.  This is the gate for that claim;
    // without it the repo's "deterministic per seed" property would quietly
    // depend on core count.
    let beliefs = duel_ranges();
    let scales = vec![0.0, 0.75, 1.5, 3.0];
    let solve = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        pool.install(|| {
            solve_vectorized(
                &public_root_at(turn_board(), 20, 2),
                &beliefs,
                &with_continuations(scales.clone()),
                200,
            )
        })
    };

    let serial = solve(1);
    let parallel = solve(8);
    assert_eq!(
        serial.strategy.len(),
        parallel.strategy.len(),
        "thread count changed the emitted info-set count"
    );
    for (key, probs) in &serial.strategy {
        let other = parallel.strategy.get(key).expect("info set missing under 8 threads");
        assert_eq!(probs, other, "thread count changed a strategy, bit for bit");
    }
}

#[test]
#[ignore = "four K-aware turn resolves + four exact-BR passes; run by hand when \
            re-tuning the continuation set"]
fn continuation_count_robustness_sweep() {
    // How much of K = 4's robustness does K = 2 buy?  K multiplies the leaf
    // count, so halving it halves the dominant cost of a turn/flop resolve.
    // Every candidate is scored in the SAME K = 4 oracle, where the opponent
    // may still adapt among all four continuations.
    //
    // Almost none: K = 2 is about as exploitable as K = 1, or worse
    // (`docs/measurements.md`).  So K is not a knob for buying back
    // turn/flop resolve cost; leaf-evaluation throughput is.
    use crate::validation::resolving::leaf_eval::MultiContinuationLeaf;
    let beliefs = duel_ranges();
    let oracle_scales = vec![0.0, 0.75, 1.5, 3.0]; // == MultiContinuationLeaf default
    let root = || public_root_at(turn_board(), 20, 2);

    let leaf = MultiContinuationLeaf::with_scales(oracle_scales.clone());
    let game = Subgame::new(root(), &beliefs, &leaf);

    // K = 2 candidates: the midpoint pair, and the bracketing pair (widest
    // spread — the hypothesis being that covering the extremes matters more
    // than resolution between them).
    let candidates: Vec<(&str, Vec<f64>)> = vec![
        ("K=4 [0, .75, 1.5, 3]", oracle_scales.clone()),
        ("K=2 [0, 1.5]", vec![0.0, 1.5]),
        ("K=2 [0, 3.0]", vec![0.0, 3.0]),
    ];

    let mut results = Vec::new();
    for (label, scales) in candidates {
        let solved = solve_vectorized(&root(), &beliefs, &with_continuations(scales), 2_000);
        let expl = exploitability(&game, &solved.strategy);
        println!("continuation sweep — {label:<22} {expl:.5} bb");
        results.push((label, expl));
    }

    let single = solve_vectorized(&root(), &beliefs, &ResolveConfig::default(), 2_000);
    let expl_single = exploitability(&game, &single.strategy);
    println!("continuation sweep — {:<22} {expl_single:.5} bb", "K=1 (check-down)");

    let expl_k4 = results[0].1;
    let best_k2 = results[1..].iter().fold(f64::INFINITY, |m, &(_, e)| m.min(e));
    println!(
        "continuation sweep — best K=2 costs {:.5} bb over K=4, and saves {:.5} bb over K=1",
        best_k2 - expl_k4,
        expl_single - best_k2
    );
    assert!(expl_k4 < expl_single, "K=4 ({expl_k4}) must beat K=1 ({expl_single})");
    assert!(best_k2 < expl_single, "the best K=2 ({best_k2}) must beat K=1 ({expl_single})");
}

#[test]
#[ignore = "flop's two-card runout + exact-BR oracle is minutes-slow; \
            the 990-divisor is guarded fast by flop_runout_cfvs_matches_hand_vs_hand_equity"]
fn vectorized_flop_resolve_agrees_with_explicit_oracle() {
    // Flop resolving: the vectorized solver cuts at the undealt turn and
    // scores each flop leaf by the two-card runout average (`RunoutShowdown`
    // over C(45,2)=990 turn+river completions).  The explicit-deal `Subgame`
    // with `CheckdownLeafEval` cuts the SAME tree at the turn with the SAME
    // check-down-over-runout value, so the vectorized strategy scored by exact
    // best response in that oracle must be near-optimal.  A small stack keeps
    // the uncapped betting tree (and thus the count of expensive runout
    // leaves) modest so the two-card runout stays affordable in a unit test.
    let beliefs = duel_ranges();
    let root = public_root_at(flop_board(), 6, 1);
    assert_eq!(root.street, 1, "root should be on the flop");

    let resolved = solve_vectorized(&root, &beliefs, &ResolveConfig::default(), 600);
    assert!(resolved.info_sets > 0, "must emit strategy");

    let leaf = CheckdownLeafEval::new();
    let oracle = Subgame::new(public_root_at(flop_board(), 6, 1), &beliefs, &leaf);
    let expl = exploitability(&oracle, &resolved.strategy);
    println!("vectorized flop resolve exploitability (in the explicit oracle): {expl:.5} bb");
    assert!(expl < 0.05, "vectorized flop resolve should be near-optimal in the oracle game, got {expl}");
}

#[test]
fn single_hand_each_is_solved() {
    // One hand per player ⇒ no reach mixing; a clean check of the core
    // recursion against the explicit oracle (which solves this trivially).
    let beliefs = [
        BeliefState::from_hands(&[[make_card(12, 1), make_card(12, 2)]]), // trips
        BeliefState::from_hands(&[[make_card(8, 0), make_card(8, 1)]]),   // pair
    ];
    let resolved = solve_vectorized(
        &public_root(river_board(), 20),
        &beliefs,
        &ResolveConfig::default(),
        1_000,
    );
    let leaf = CheckdownLeafEval::new();
    let oracle = Subgame::new(public_root(river_board(), 20), &beliefs, &leaf);
    let expl = exploitability(&oracle, &resolved.strategy);
    assert!(expl < 0.05, "single-hand-each should solve cleanly, got {expl}");
}

#[test]
#[ignore = "throughput demonstration over full 1326-combo ranges; run with --ignored"]
fn vectorized_solves_full_ranges_the_explicit_solver_cannot() {
    // Throughput deliverable: full uniform ranges = ~1081×1081 ≈ 1.1 M deals,
    // which the explicit-deal Subgame cannot enumerate, are solved by walking
    // a tiny PUBLIC tree once with a per-hand value vector.  The public node
    // count is independent of range breadth — the whole point.
    use std::time::Instant;
    let mut b0 = BeliefState::uniform();
    let mut b1 = BeliefState::uniform();
    b0.remove_board(&river_board());
    b1.remove_board(&river_board());

    let start = Instant::now();
    let resolved = solve_vectorized(
        &public_root(river_board(), 20),
        &[b0, b1],
        &ResolveConfig::default(),
        200,
    );
    let elapsed = start.elapsed();
    println!(
        "vectorized full-range river: {} public nodes, {} info sets, 200 iters in {:?}",
        resolved.public_nodes, resolved.info_sets, elapsed
    );
    // Tiny public tree, but thousands of per-hand info sets emitted.
    assert!(resolved.public_nodes < 100, "betting tree is small regardless of range breadth");
    assert!(resolved.info_sets > 1000, "full ranges yield many per-hand info sets");
}

#[test]
#[ignore = "iteration-budget sweep: several resolves plus exact-BR passes; run by \
            hand when tuning `play --iters`"]
fn river_resolve_iteration_budget_sweep() {
    // Does the strategy stop moving before `play`'s default `--iters=1500`?
    // If so, the rest is pure latency on every river decision.  Two views:
    //
    //  A. **Quality** — a 20 bb duel river scored by exact best response in the
    //     `Subgame` oracle: real exploitability, but a far smaller tree.
    //  B. **Settling** — a 200 bb full-range river, capped like the bot's own
    //     resolve, comparing each budget's average strategy with a
    //     high-iteration reference.  No oracle exists at this size.
    //
    // A tuning tool: the curve is printed, and only its two ends are asserted.
    use std::time::Instant;

    const BUDGETS: [u64; 6] = [50, 100, 200, 400, 800, 1500];

    // ── A. oracle-scored quality on the small duel river ────────────────────
    let beliefs = duel_ranges();
    let leaf = CheckdownLeafEval::new(); // unused on a complete board
    let oracle = Subgame::new(public_root(river_board(), 20), &beliefs, &leaf);
    println!("\n== A. 20bb duel river, exploitability in the explicit oracle ==");
    let mut expl_at = Vec::new();
    for &iters in &BUDGETS {
        let t0 = Instant::now();
        let resolved = solve_vectorized(
            &public_root(river_board(), 20),
            &beliefs,
            &ResolveConfig::default(),
            iters,
        );
        let solve_s = t0.elapsed().as_secs_f64();
        let expl = exploitability(&oracle, &resolved.strategy);
        println!("  {iters:>5} iters   expl {expl:>8.5} bb   ({solve_s:>5.2}s)");
        expl_at.push((iters, expl));
    }

    // ── B. production-shaped settling on a 200bb full-range river ───────────
    // Uniform 1326-combo ranges and raise cap 3 mirror what `play` builds for
    // a river decision (`BotConfig::river_cap`), so the iteration counts here
    // are the ones that transfer.
    let mut b0 = BeliefState::uniform();
    let mut b1 = BeliefState::uniform();
    b0.remove_board(&river_board());
    b1.remove_board(&river_board());
    let ranges = [b0, b1];
    let root = public_root(river_board(), 400); // 200 bb at the 2-chip big blind

    println!("\n== B. 200bb full-range river (cap 3), drift from the 3000-iter reference ==");
    let t0 = Instant::now();
    let reference = solve_vectorized(&root, &ranges, &ResolveConfig::capped(3), 3_000);
    println!(
        "  reference: 3000 iters, {} public nodes, {} info sets ({:.1}s)",
        reference.public_nodes,
        reference.info_sets,
        t0.elapsed().as_secs_f64()
    );

    let mut drift_at = Vec::new();
    for &iters in &BUDGETS {
        let t0 = Instant::now();
        let resolved = solve_vectorized(&root, &ranges, &ResolveConfig::capped(3), iters);
        let solve_s = t0.elapsed().as_secs_f64();

        // Mean/max total-variation distance per info set against the reference.
        // Info sets the reference never reached carry no strategy to compare.
        let (mut sum_tv, mut max_tv, mut n) = (0.0f64, 0.0f64, 0usize);
        for (key, ref_probs) in &reference.strategy {
            let Some(probs) = resolved.strategy.get(key) else { continue };
            if probs.len() != ref_probs.len() {
                continue;
            }
            let tv: f64 =
                probs.iter().zip(ref_probs).map(|(a, b)| (a - b).abs()).sum::<f64>() / 2.0;
            sum_tv += tv;
            max_tv = max_tv.max(tv);
            n += 1;
        }
        let mean_tv = if n > 0 { sum_tv / n as f64 } else { f64::NAN };
        println!(
            "  {iters:>5} iters   mean TV {mean_tv:>7.4}   max TV {max_tv:>7.4}   \
             ({n} info sets, {solve_s:>5.2}s)"
        );
        drift_at.push((iters, mean_tv));
    }

    println!(
        "\n  Pick the knee: the smallest budget whose oracle exploitability (A) and\n  \
         drift (B) are both flat.  At 3.8 ms/iter that budget × 3.8 ms is the\n  \
         per-river-decision latency the deployed bot pays.\n"
    );

    // The only hard claims: the sweep ran, and more iterations is not worse.
    let (_, expl_lo) = expl_at[0];
    let (_, expl_hi) = *expl_at.last().unwrap();
    assert!(expl_hi <= expl_lo, "more iterations must not increase oracle exploitability");
    let (_, drift_hi) = *drift_at.last().unwrap();
    assert!(drift_hi < 0.05, "1500 iters should sit close to the 3000-iter reference");
}

#[test]
fn raise_cap_bounds_the_public_tree() {
    // Deep-ish stacks with a small pot: the raise chain is what the cap
    // prunes.  The capped tree must be strictly smaller, still solve to
    // valid distributions, and a generous cap must reproduce the uncapped
    // tree exactly.
    let beliefs = duel_ranges();
    let root = public_root(river_board(), 200);
    let capped = {
        let mut s = VectorCfr::new(&root, &beliefs, &ResolveConfig::capped(1));
        s.run(200);
        s.into_resolved()
    };
    let uncapped = solve_vectorized(&root, &beliefs, &ResolveConfig::default(), 200);
    assert!(
        capped.public_nodes < uncapped.public_nodes,
        "cap-1 tree ({}) must be smaller than uncapped ({})",
        capped.public_nodes,
        uncapped.public_nodes
    );
    for probs in capped.strategy.values() {
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9);
    }
    let generous = VectorCfr::new(&root, &beliefs, &ResolveConfig::capped(1_000));
    assert_eq!(
        generous.kinds.len(),
        VectorCfr::new(&root, &beliefs, &ResolveConfig::default()).kinds.len(),
        "a cap the tree never reaches changes nothing"
    );
    // The root menu helper is index-aligned with the built tree's root.
    let capped = VectorCfr::new(&root, &beliefs, &ResolveConfig::capped(1));
    let acts = capped.decision_actions();
    let NodeKind::Decision { children, .. } = &capped.kinds[capped.root] else {
        panic!("root is a decision node");
    };
    assert_eq!(acts.len(), children.len(), "root menu width matches the tree");
}

#[test]
fn strategies_are_valid_distributions() {
    let beliefs = duel_ranges();
    let resolved = solve_vectorized(
        &public_root(river_board(), 20),
        &beliefs,
        &ResolveConfig::default(),
        500,
    );
    for probs in resolved.strategy.values() {
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "strategy must be a distribution, got {sum}");
        assert!(probs.iter().all(|&p| p >= 0.0), "no negative probabilities");
    }
}

// ------------------------------------------------------------------
// Full-river turn resolving (real river betting inside the subgame).
// ------------------------------------------------------------------

/// Exact best response in the TRUE turn+river game (real river betting,
/// no leaf model), over small explicit supports — the independent gate
/// for the full-river mode.  Support-vector BR: per-BR-hand values, the
/// profile seat's reach weighted by the resolved strategy (uniform where
/// it stored nothing), explicit per-pair collision skips at terminals,
/// direct 7-card rank comparison at showdowns, per-pair river divisor.
struct TrueBr<'a> {
    strategy: &'a HashMap<u64, Vec<f64>>,
    cap: u32,
    br: usize,
    hands: [&'a [[u8; 2]]; 2],
    big_blind: f64,
}

impl TrueBr<'_> {
    /// `(br₀ + br₁)/2` in bb — exploitability of `strategy` in the true
    /// game, deals uniform over non-colliding support pairs.
    fn exploitability(
        root: &GameState,
        hands: [&[[u8; 2]]; 2],
        strategy: &HashMap<u64, Vec<f64>>,
        cap: u32,
    ) -> f64 {
        let mut sum = 0.0;
        for br in 0..2 {
            let me = TrueBr { strategy, cap, br, hands, big_blind: root.big_blind as f64 };
            let opp = 1 - br;
            let reach = vec![1.0f64; hands[opp].len()];
            let v = me.node(&mut root.clone(), &mut Vec::new(), 0, &reach);
            // Normalize by the number of consistent (h, j) pairs.
            let pairs: usize = hands[br]
                .iter()
                .map(|h| {
                    hands[opp].iter().filter(|j| !collide(h, j, &root.board)).count()
                })
                .sum();
            sum += v.iter().sum::<f64>() / pairs as f64 / me.big_blind;
        }
        sum / 2.0
    }

    fn node(&self, gs: &mut GameState, hist: &mut Vec<u8>, raises: u32, reach: &[f64]) -> Vec<f64> {
        let acts = build::capped_legal(gs, raises, self.cap);
        let actor = gs.current_player();
        let n = acts.len();
        if actor == self.br {
            let mut out = vec![f64::NEG_INFINITY; self.hands[self.br].len()];
            for (i, &a) in acts.iter().enumerate() {
                let child = self.descend(gs, hist, raises, reach, a, i);
                for (o, c) in out.iter_mut().zip(&child) {
                    *o = o.max(*c);
                }
            }
            out
        } else {
            let mut out = vec![0.0f64; self.hands[self.br].len()];
            for (i, &a) in acts.iter().enumerate() {
                let mut child_reach = vec![0.0f64; reach.len()];
                for (j, cr) in child_reach.iter_mut().enumerate() {
                    if reach[j] == 0.0 {
                        continue;
                    }
                    let mut hole = self.hands[actor][j];
                    hole.sort_unstable();
                    let key = subgame_info_key(actor, hole, &gs.board, hist);
                    let sigma = match self.strategy.get(&key) {
                        Some(p) if p.len() == n => p[i],
                        _ => 1.0 / n as f64,
                    };
                    *cr = reach[j] * sigma;
                }
                let child = self.descend(gs, hist, raises, &child_reach, a, i);
                for (o, c) in out.iter_mut().zip(&child) {
                    *o += c;
                }
            }
            out
        }
    }

    fn descend(&self, gs: &mut GameState, hist: &mut Vec<u8>, raises: u32, reach: &[f64], act: Action, i: usize) -> Vec<f64> {
        let (old_street, old_bet) = (gs.street, gs.current_bet);
        gs.apply_action(act);
        hist.push(i as u8);
        let new_raises = if gs.street != old_street {
            0
        } else if gs.current_bet > old_bet {
            raises + 1
        } else {
            raises
        };
        let undealt = gs.board[..gs.board_cards_count()].contains(&NO_CARD);
        let out = if gs.is_terminal() {
            if gs.folded != 0 {
                self.fold_value(gs, reach)
            } else if undealt {
                self.deal_river(gs, hist, new_raises, reach)
            } else {
                self.showdown(gs, reach)
            }
        } else if undealt {
            self.deal_river(gs, hist, new_raises, reach)
        } else {
            self.node(gs, hist, new_raises, reach)
        };
        hist.pop();
        gs.undo_action();
        out
    }

    fn deal_river(&self, gs: &mut GameState, hist: &mut Vec<u8>, raises: u32, reach: &[f64]) -> Vec<f64> {
        let opp = 1 - self.br;
        let mut used = 0u64;
        for &c in &gs.board[..4] {
            used |= 1 << c;
        }
        let mut out = vec![0.0f64; self.hands[self.br].len()];
        for c in 0..52u8 {
            if used & (1 << c) != 0 {
                continue;
            }
            gs.board[4] = c;
            let mut child_reach = reach.to_vec();
            for (j, cr) in child_reach.iter_mut().enumerate() {
                let h = self.hands[opp][j];
                if h[0] == c || h[1] == c {
                    *cr = 0.0;
                }
            }
            let child = if gs.is_terminal() {
                self.showdown(gs, &child_reach)
            } else {
                self.node(gs, hist, raises, &child_reach)
            };
            for (h, (o, cv)) in out.iter_mut().zip(&child).enumerate() {
                let hb = self.hands[self.br][h];
                if hb[0] != c && hb[1] != c {
                    *o += cv;
                }
            }
        }
        gs.board[4] = NO_CARD;
        for o in &mut out {
            *o /= 44.0;
        }
        out
    }

    fn fold_value(&self, gs: &GameState, reach: &[f64]) -> Vec<f64> {
        let folder = if gs.folded & 1 != 0 { 0usize } else { 1 };
        let sign = if folder == self.br { -1.0 } else { 1.0 };
        let amount = gs.total_committed[folder] as f64;
        let opp = 1 - self.br;
        self.hands[self.br]
            .iter()
            .map(|h| {
                let mut v = 0.0;
                for (j, &r) in reach.iter().enumerate() {
                    if r != 0.0 && !collide(h, &self.hands[opp][j], &gs.board) {
                        v += sign * amount * r;
                    }
                }
                v
            })
            .collect()
    }

    fn showdown(&self, gs: &GameState, reach: &[f64]) -> Vec<f64> {
        use poker_core::lut_eval::evaluate_7_lut;
        let matched = gs.total_committed[0].min(gs.total_committed[1]) as f64;
        let b = &gs.board;
        let opp = 1 - self.br;
        self.hands[self.br]
            .iter()
            .map(|h| {
                let hr = evaluate_7_lut(&[h[0], h[1], b[0], b[1], b[2], b[3], b[4]]);
                let mut v = 0.0;
                for (j, &r) in reach.iter().enumerate() {
                    let jh = self.hands[opp][j];
                    if r == 0.0 || collide(h, &jh, b) {
                        continue;
                    }
                    let jr = evaluate_7_lut(&[jh[0], jh[1], b[0], b[1], b[2], b[3], b[4]]);
                    v += r * matched
                        * if hr > jr {
                            1.0
                        } else if hr < jr {
                            -1.0
                        } else {
                            0.0
                        };
                }
                v
            })
            .collect()
    }
}

/// Two holdings collide with each other or the visible board.
fn collide(h: &[u8; 2], j: &[u8; 2], board: &[u8; 5]) -> bool {
    let mut used = 0u64;
    for &c in board {
        if c != NO_CARD {
            used |= 1 << c;
        }
    }
    for &c in h {
        if used & (1 << c) != 0 {
            return true;
        }
        used |= 1 << c;
    }
    j.iter().any(|&c| used & (1 << c) != 0)
}

/// Richer-than-duel supports on the turn board (sets, pairs, draws, air)
/// so the river betting actually matters.
fn turn_supports() -> ([[u8; 2]; 3], [[u8; 2]; 3]) {
    (
        [
            [make_card(12, 1), make_card(12, 2)], // A♦A♥: top set
            [make_card(11, 2), make_card(10, 2)], // K♥Q♥: top-ish pair
            [make_card(4, 0), make_card(3, 0)],   // 6♣5♣: air
        ],
        [
            [make_card(6, 0), make_card(6, 1)],   // 8♣8♦: bluff-catcher
            [make_card(12, 3), make_card(2, 0)],  // A♠4♣: two pair
            [make_card(9, 0), make_card(8, 1)],   // J♣T♦: gutshot air
        ],
    )
}

/// The headline gate for full-river turn resolving: solved WITH the real
/// river betting, the strategy is near-equilibrium in the TRUE turn+river
/// game (measured by the independent support-vector exact BR above).  The
/// leaf-cut resolves cannot even express river play (their keys stop at
/// the reveal → uniform river in the true game), which is exactly the gap
/// this mode closes — their true-game exploitability must be clearly worse.
#[test]
fn full_river_turn_resolve_is_near_equilibrium_in_the_true_game() {
    let (s0, s1) = turn_supports();
    let beliefs = [BeliefState::from_hands(&s0), BeliefState::from_hands(&s1)];
    let root = public_root_at(turn_board(), 16, 2);
    let cap = 1;

    // 150 iterations already lands well under the bound (600 → 0.0014 bb,
    // bound 0.05 — huge slack); the cut arm only needs to be *worse*,
    // which it is by three orders of magnitude (~1.4 bb: it cannot
    // express river play at all).
    let full = solve_vectorized(&root, &beliefs, &full_river_cfg(cap), 150);
    let cut = solve_vectorized(&root, &beliefs, &ResolveConfig::capped(cap), 150);
    assert!(
        full.public_nodes > cut.public_nodes,
        "full-river tree must contain the river betting ({} vs {})",
        full.public_nodes,
        cut.public_nodes
    );

    let expl_full = TrueBr::exploitability(&root, [&s0, &s1], &full.strategy, cap);
    let expl_cut = TrueBr::exploitability(&root, [&s0, &s1], &cut.strategy, cap);
    println!("true-game exploitability: full-river {expl_full:.4} bb, leaf-cut {expl_cut:.4} bb");
    assert!(
        expl_full < 0.05,
        "full-river resolve should be near-optimal in the true game, got {expl_full}"
    );
    assert!(
        expl_full < expl_cut,
        "solving the real river betting must beat the leaf cut in the true game \
         ({expl_full} vs {expl_cut})"
    );
}

// ------------------------------------------------------------------
// Continual re-solving: the vectorized CFV gadget.
// ------------------------------------------------------------------

/// The safety + no-distortion gate for the vectorized gadget:
///
/// 1. extracted CFVs are consistent — their reach-weighted mean equals the
///    profile's value for the opponent in the explicit oracle;
/// 2. re-solving the same spot constrained by those CFVs leaves the
///    opponent's exact best response vs our deployed strategy no better
///    than it was against the bootstrap (re-entry stays safe);
/// 3. our own deployed strategy stays near-optimal (feeding
///    near-equilibrium CFVs does not distort the resolve).
#[test]
fn gadget_resolve_is_safe_and_true_cfvs_do_not_distort() {
    let beliefs = duel_ranges();
    let root = public_root(river_board(), 20);

    let mut boot = VectorCfr::new(&root, &beliefs, &ResolveConfig::default());
    boot.run(1_000);
    let cfvs = boot.opponent_cfvs();
    let me = root.current_player();
    let opp = 1 - me;
    let strat_a = boot.into_resolved().strategy;

    // (1) CFV consistency against the explicit oracle's profile value.
    let leaf = CheckdownLeafEval::new();
    let oracle = Subgame::new(root.clone(), &beliefs, &leaf);
    let opp_reach = if opp == 0 { &beliefs[0] } else { &beliefs[1] };
    let mut prior = [0.0f64; NUM_COMBOS];
    for (i, p) in prior.iter_mut().enumerate() {
        let [a, b] = combo_cards(i);
        *p = opp_reach.prob(a, b);
    }
    let me_reach = if me == 0 { &beliefs[0] } else { &beliefs[1] };
    let mut me_prior = [0.0f64; NUM_COMBOS];
    for (i, p) in me_prior.iter_mut().enumerate() {
        let [a, b] = combo_cards(i);
        *p = me_reach.prob(a, b);
    }
    let mass = valid_reach(&root.board, &me_prior);
    let (mut num, mut den) = (0.0, 0.0);
    for j in 0..NUM_COMBOS {
        let w = prior[j] * mass[j];
        num += w * cfvs[j];
        den += w;
    }
    let mean_cfv = num / den;
    let pv = profile_value(&oracle, &strat_a, opp);
    assert!(
        (mean_cfv - pv).abs() < 0.02,
        "reach-weighted mean CFV {mean_cfv:.4} should match the oracle profile value {pv:.4}"
    );

    // (2)+(3) Gadget re-solve constrained by the carried values.
    let mut gadget = VectorCfr::new(
        &root,
        &beliefs,
        &ResolveConfig::default()).with_opponent_gadget(cfvs,
    );
    gadget.run(1_000);
    let strat_b = gadget.into_resolved().strategy;

    // Safety AND no-distortion are both measured by the opponent's exact
    // BR against OUR deployed strategy (full-profile exploitability is
    // spuriously high here, because the opponent's own emitted betting
    // strategy is untrained on hands the gadget would Terminate — junk we
    // never deploy).  No better than the bootstrap =
    // safe; no more than ε worse = the near-equilibrium CFVs did not
    // distort our side of the resolve.
    let br_vs_boot = best_response_value(&oracle, opp, &strat_a);
    let br_vs_gadget = best_response_value(&oracle, opp, &strat_b);
    assert!(
        br_vs_gadget <= br_vs_boot + 0.02,
        "opponent BR vs the gadget re-solve ({br_vs_gadget:.4}) must not beat \
         its value vs the bootstrap ({br_vs_boot:.4})"
    );
    assert!(
        br_vs_gadget >= br_vs_boot - 0.05,
        "gadget resolve distorted our strategy: opp BR collapsed from \
         {br_vs_boot:.4} to {br_vs_gadget:.4} (untrained lines would show here)"
    );
}

/// Full-river resolves must emit valid distributions on river betting
/// nodes too (keys distinguished by each node's own board card).
#[test]
fn full_river_strategies_are_valid_distributions() {
    let (s0, s1) = turn_supports();
    let beliefs = [BeliefState::from_hands(&s0), BeliefState::from_hands(&s1)];
    let root = public_root_at(turn_board(), 20, 2);
    let resolved = solve_vectorized(&root, &beliefs, &full_river_cfg(1), 50);
    assert!(resolved.info_sets > 0);
    for probs in resolved.strategy.values() {
        let sum: f64 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-9, "strategy must be a distribution, got {sum}");
        assert!(probs.iter().all(|&p| p >= 0.0), "no negative probabilities");
    }
}

/// The carry after our action is the opponent's value at the chosen child,
/// and the children partition the root: for every opponent hand, the root
/// CFV times our reach mass equals the sum over our actions of each child's
/// CFV times the mass of our hands taking that action.  Pins
/// `opponent_cfvs_after` to the same extraction as `opponent_cfvs`, and
/// shows the child values really differ from the root's — carrying the root
/// forward would constrain the next resolve with the wrong numbers.
#[test]
fn child_carries_decompose_the_root_carry() {
    let beliefs = duel_ranges();
    let root = public_root(river_board(), 20);
    let me = root.current_player();
    let mut solver = VectorCfr::new(&root, &beliefs, &ResolveConfig::default());
    solver.run(1_000);
    let root_cfvs = solver.opponent_cfvs();
    let resolved = solver.resolved();

    let board = root.board;
    let my_reach = &beliefs[me];
    let mut reach_me = [0.0f64; NUM_COMBOS];
    for (i, r) in reach_me.iter_mut().enumerate() {
        let [a, b] = combo_cards(i);
        *r = my_reach.prob(a, b);
    }
    let n_actions = resolved
        .strategy
        .get(&subgame_info_key(me, combo_cards(reach_me.iter().position(|&r| r > 0.0).unwrap()), &board, &[]))
        .expect("our root info set is emitted")
        .len();
    assert!(n_actions >= 2);

    let mut sum = [0.0f64; NUM_COMBOS];
    let mut any_differs = false;
    for a in 0..n_actions {
        let mut played = [0.0f64; NUM_COMBOS];
        for (h, p) in played.iter_mut().enumerate() {
            if let Some(probs) = resolved.strategy.get(&subgame_info_key(me, combo_cards(h), &board, &[])) {
                *p = probs[a];
            }
        }
        let Some(child) = solver.opponent_cfvs_after(a, &played) else { continue };
        let mut weighted = reach_me;
        for (w, &p) in weighted.iter_mut().zip(&played) {
            *w *= p;
        }
        let mass_a = valid_reach(&board, &weighted);
        for o in 0..NUM_COMBOS {
            sum[o] += child[o] * mass_a[o];
            if mass_a[o] > 1e-9 && (child[o] - root_cfvs[o]).abs() > 1e-3 {
                any_differs = true;
            }
        }
    }
    let mass = valid_reach(&board, &reach_me);
    let opp_reach = &beliefs[1 - me];
    for o in 0..NUM_COMBOS {
        let [a, b] = combo_cards(o);
        if opp_reach.prob(a, b) <= 0.0 || mass[o] <= 0.0 {
            continue;
        }
        let whole = root_cfvs[o] * mass[o];
        assert!((whole - sum[o]).abs() < 1e-6, "hand {o}: root {whole} vs children {}", sum[o]);
    }
    assert!(any_differs, "child values should differ from the root's somewhere");
}

/// The AIVAT value function: our per-action values, weighted by the emitted
/// strategy and by our range (times card-compatible opponent mass), must
/// reproduce the explicit oracle's profile value for our seat.  Pins the
/// action indexing and the bb units the action-luck term relies on.
#[test]
fn root_action_values_reproduce_the_oracle_profile_value() {
    let beliefs = duel_ranges();
    let root = public_root(river_board(), 20);
    let me = root.current_player();
    let opp = 1 - me;
    let mut solver = VectorCfr::new(&root, &beliefs, &ResolveConfig::default());
    solver.run(1_000);
    let resolved = solver.resolved();
    let board = root.board;

    let mut opp_prior = [0.0f64; NUM_COMBOS];
    for (i, p) in opp_prior.iter_mut().enumerate() {
        let [a, b] = combo_cards(i);
        *p = beliefs[opp].prob(a, b);
    }
    let opp_mass = valid_reach(&board, &opp_prior);
    let (mut num, mut den) = (0.0, 0.0);
    for (h, &om) in opp_mass.iter().enumerate() {
        let [a, b] = combo_cards(h);
        let p = beliefs[me].prob(a, b);
        if p <= 0.0 {
            continue;
        }
        let values = solver.root_action_values(h).expect("in-range hand has values");
        let sigma = resolved.strategy.get(&subgame_info_key(me, [a, b], &board, &[])).expect("emitted");
        assert_eq!(values.len(), sigma.len(), "one value per root action");
        let v: f64 = sigma.iter().zip(&values).map(|(s, x)| s * x).sum();
        num += p * om * v;
        den += p * om;
    }
    let mean = num / den;

    let leaf = CheckdownLeafEval::new();
    let oracle = Subgame::new(root.clone(), &beliefs, &leaf);
    let pv = profile_value(&oracle, &resolved.strategy, me);
    assert!((mean - pv).abs() < 0.02, "value-weighted mean {mean:.4} vs oracle profile value {pv:.4}");
}

/// Two overlapping mid-strength ranges on `river_board`, wide enough that
/// both players mix.
fn mixed_ranges() -> [BeliefState; 2] {
    let hands = |ranks: &[(u8, u8)]| {
        let combos: Vec<[u8; 2]> =
            ranks.iter().flat_map(|&(a, b)| [(1, 3), (3, 1), (2, 0)].map(|(s, t)| [make_card(a, s), make_card(b, t)])).collect();
        BeliefState::from_hands(&combos)
    };
    [hands(&[(12, 10), (11, 9), (7, 6), (8, 5), (4, 3)]), hands(&[(12, 5), (10, 10), (7, 8), (6, 5), (3, 1)])]
}

/// Solving our decision from the opponent's: with an action already in the
/// menu the tree is the plain solve's, so strategy, values and best response
/// must be that solve's below the action — and the opponent's range there is
/// its prior times how often it was solved to act that way.
#[test]
fn a_solve_after_the_opponents_action_is_the_plain_solve_below_it() {
    let beliefs = mixed_ranges();
    let root = public_root(river_board(), 30);
    let (opp, me) = (root.current_player(), 1 - root.current_player());
    // Uncapped: a cap does not count the observed action (see below), which
    // the plain solve cannot know.
    let cfg = ResolveConfig::default();
    let mut plain = VectorCfr::new(&root, &beliefs, &cfg);
    plain.run(300);
    let menu = plain.decision_actions().to_vec();
    let i = menu.iter().position(|a| matches!(a, Action::Raise(_))).unwrap();
    let mut after = VectorCfr::after_opponent(&root, &beliefs, &cfg, menu[i]);
    after.run(300);

    let (a, b) = (plain.resolved().strategy, after.resolved().strategy);
    assert_eq!(a, b, "the same tree, solved the same way");
    assert_eq!(after.decision_path(), &[i as u8]);
    assert_eq!(after.decision_actions()[..2], [Action::Fold, Action::Call]);
    let range = after.opponent_range();
    let mut bets = 0;
    for (h, &r) in range.iter().enumerate() {
        let hand = combo_cards(h);
        let solved = a.get(&subgame_info_key(opp, hand, &root.board, &[])).map_or(0.0, |s| s[i]);
        assert!((r - beliefs[opp].prob(hand[0], hand[1]) * solved).abs() < 1e-7);
        bets += (r > 0.0) as u32;
    }
    assert!(bets > 0, "the opponent bets something");
    // Its best response is worth at least its own average strategy.
    let ours: [f64; NUM_COMBOS] = beliefs[me].probs.as_slice().try_into().unwrap();
    let follow = after.opponent_cfvs_at_decision(&ours);
    let best = after.opponent_best_response(&ours);
    assert!(best.iter().zip(&follow).all(|(b, f)| b >= &(f - 1e-9)));
}

/// A bet outside the menu joins it at its exact size; one that nearly matches
/// a menu size replaces that size.
#[test]
fn an_observed_bet_joins_the_menu_in_order() {
    let beliefs = duel_ranges();
    let mut root = public_root(river_board(), 600);
    for i in 0..2 {
        root.total_committed[i] += 98;
        root.stacks[i] -= 98;
    }
    root.pot = 200;
    let cfg = ResolveConfig::capped(1);
    let menu = |observed| {
        let s = VectorCfr::after_opponent(&root, &beliefs, &cfg, observed);
        let i = s.decision_path()[0] as usize;
        let menu = s.menu(&root, 0, &[]);
        assert_eq!(menu[i], observed);
        menu
    };
    let plain = VectorCfr::new(&root, &beliefs, &cfg).decision_actions().to_vec();
    assert_eq!(plain[1..], [100, 150, 200, 300].map(Action::Raise).into_iter().chain([Action::AllIn]).collect::<Vec<_>>());
    assert_eq!(menu(Action::Raise(72))[1..3], [Action::Raise(72), Action::Raise(100)]);
    assert_eq!(menu(Action::Raise(104)).len(), plain.len(), "104 stands in for 100");
    assert_eq!(menu(Action::Raise(250))[4..6], [Action::Raise(250), Action::Raise(300)]);
    assert_eq!(menu(Action::Raise(380))[5..], [Action::Raise(380), Action::AllIn]);
    assert_eq!(menu(Action::Check), plain);
}

/// The raise cap bounds what may follow the observed action, not the action
/// itself: after a bet we choose from the same menu, over the same tree, as a
/// solve rooted at our own decision.
#[test]
fn the_observed_bet_does_not_count_against_the_raise_cap() {
    let beliefs = duel_ranges();
    let root = public_root(river_board(), 600);
    let bet = Action::Raise(legal_raise(&root));
    let mut ours = root.clone();
    ours.apply_action(bet);
    for cap in 0..=3 {
        let cfg = ResolveConfig::capped(cap);
        let after = VectorCfr::after_opponent(&root, &beliefs, &cfg, bet);
        let direct = VectorCfr::new(&ours, &beliefs, &cfg);
        assert_eq!(after.decision_actions(), direct.decision_actions(), "cap {cap}");
        assert_eq!(subtree(&after, after.decision), subtree(&direct, direct.root), "cap {cap}");
        let raises = after.decision_actions().iter().any(|a| matches!(a, Action::Raise(_)));
        assert_eq!(raises, cap > 0, "cap {cap}");
    }
}

/// The smallest bet the engine offers at `gs`.
fn legal_raise(gs: &GameState) -> u32 {
    let to = |a: &Action| match a {
        Action::Raise(to) => Some(*to),
        _ => None,
    };
    poker_core::legal_actions(gs).iter().find_map(to).expect("a sized bet")
}

/// Nodes in the tree below and including `node`.
fn subtree(s: &VectorCfr, node: usize) -> usize {
    match &s.kinds[node] {
        NodeKind::Decision { children, .. } => 1 + children.iter().map(|&c| subtree(s, c)).sum::<usize>(),
        _ => 1,
    }
}

/// Cap 0 drops the voluntary all-in from the menu, but an opponent can still
/// shove: the solve must take it and answer with a fold or a call.
#[test]
fn an_observed_shove_joins_a_menu_the_cap_dropped_it_from() {
    let beliefs = duel_ranges();
    let root = public_root(river_board(), 600);
    let cfg = ResolveConfig::capped(0);
    assert_eq!(VectorCfr::new(&root, &beliefs, &cfg).decision_actions(), [Action::Check]);
    let mut s = VectorCfr::after_opponent(&root, &beliefs, &cfg, Action::AllIn);
    s.run(5);
    assert_eq!(s.decision_actions(), [Action::Fold, Action::AllIn], "all-in is the call here");
}

/// The blueprint's river values against this solver's own evaluator: before
/// any iteration the solver's average strategy is uniform, and an empty
/// policy is the uniform blueprint, so on the same (uncapped) tree the two
/// must give every opponent hand the same value.
#[test]
fn blueprint_values_match_the_solver_on_the_same_profile() {
    use crate::games::blueprint::BlueprintHoldem;
    use crate::games::Game;
    use crate::play::policy::CompactPolicy;
    use crate::resolving::blueprint_values::blueprint_values;

    let game = BlueprintHoldem::new(30, 2, 1, 0);
    let policy = CompactPolicy::from_entries(vec![]);
    let holes = [[make_card(3, 0), make_card(3, 1)], [make_card(4, 0), make_card(4, 1)]];
    let mut node = game.play_state(holes, river_board());
    while game.game_state(&node).street < 3 {
        let acts = game.actions(&node);
        let passive = acts.iter().position(|a| matches!(a, Action::Check | Action::Call)).unwrap();
        node = game.apply(&node, passive);
    }
    let beliefs = mixed_ranges();
    // At the river's start, and facing a bet.
    for steps in [&[][..], &[1][..]] {
        let node = steps.iter().fold(node.clone(), |n, &a| game.apply(&n, a));
        let root = game.game_state(&node).clone();
        let (me, opp) = (root.current_player(), 1 - root.current_player());
        let ours: [f64; NUM_COMBOS] = beliefs[me].probs.as_slice().try_into().unwrap();
        let values = blueprint_values(&game, &policy, &node, opp, &ours).expect("a live river node");
        let expected = VectorCfr::new(&root, &beliefs, &ResolveConfig::default()).opponent_cfvs();
        for (h, p) in beliefs[opp].iter_nonzero() {
            let h = combo_index(h[0], h[1]);
            assert!((values[h] - expected[h]).abs() < 1e-9, "{} vs {} ({p})", values[h], expected[h]);
        }
        assert!(expected.iter().any(|v| v.abs() > 0.1));
    }
}
