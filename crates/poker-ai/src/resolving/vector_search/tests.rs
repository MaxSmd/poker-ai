use super::walk::choose;
use super::*;
use poker_core::action::Action;
use crate::resolving::belief_state::BeliefState;
use crate::validation::resolving::leaf_eval::CheckdownLeafEval;
use crate::validation::resolving::subgame::Subgame;
use crate::validation::solver::best_response::{best_response_value, exploitability};
use poker_core::make_card;
use poker_core::state::MAX_PLAYERS;

/// Always check, else call: the continuation of a check-down.
struct Passive;
impl ContinuationPolicy for Passive {
    fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
        let i = actions
            .iter()
            .position(|a| matches!(a, Action::Check))
            .or_else(|| actions.iter().position(|a| matches!(a, Action::Call)))
            .unwrap_or(0);
        let mut p = vec![0.0; actions.len()];
        p[i] = 1.0;
        p
    }
}

struct Uniform;
impl ContinuationPolicy for Uniform {
    fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
        vec![1.0 / actions.len() as f64; actions.len()]
    }
}

fn public_root(board: [u8; 5], stack: u32, street: u8) -> GameState {
    let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
    holes[0] = [make_card(0, 1), make_card(1, 1)];
    holes[1] = [make_card(0, 2), make_card(1, 2)];
    let mut gs = GameState::new(2, 2, 1, [stack; MAX_PLAYERS], holes, board, 0);
    while gs.street < street && !gs.is_terminal() {
        let acts = poker_core::legal_actions(&gs);
        gs.apply_action(if acts.contains(&Action::Check) {
            Action::Check
        } else {
            Action::Call
        });
    }
    gs
}

fn turn_board() -> [u8; 5] {
    [
        make_card(12, 0),
        make_card(11, 1),
        make_card(7, 2),
        make_card(2, 3),
        NO_CARD,
    ]
}

#[test]
fn choose_counts_runouts() {
    assert_eq!(choose(48, 1), 48.0);
    assert_eq!(choose(49, 2), 1176.0);
    assert_eq!(choose(45, 2), 990.0);
}

#[test]
fn fold_values_remove_blockers() {
    let mut opp = vec![0.0; NUM_COMBOS];
    let (a, b, c) = (make_card(12, 0), make_card(12, 1), make_card(3, 2));
    opp[combo_index(a, b)] = 1.0; // shares card a with hero (a, c)
    opp[combo_index(make_card(5, 0), make_card(5, 1))] = 2.0;
    let v = fold_values(1.5, &opp);
    assert!((v[combo_index(a, c)] - 1.5 * 2.0).abs() < 1e-12);
    assert!((v[combo_index(make_card(9, 0), make_card(9, 1))] - 1.5 * 3.0).abs() < 1e-12);
}

/// The correctness gate: with a check-down continuation each leaf is
/// worth the oracle's check-down leaf, so both solve the same turn game,
/// and the search's strategy must be near-unexploitable there — with
/// every hand of both ranges in play, not a two-hand duel.
#[test]
fn vector_search_with_a_checkdown_continuation_matches_the_oracle() {
    let board = turn_board();
    let root = public_root(board, 20, 2);
    let me = root.current_player();
    let hands0 = [
        [make_card(12, 1), make_card(12, 2)],
        [make_card(6, 0), make_card(5, 0)],
        [make_card(10, 2), make_card(9, 2)],
    ];
    let hands1 = [
        [make_card(8, 0), make_card(8, 1)],
        [make_card(10, 0), make_card(9, 1)],
        [make_card(11, 3), make_card(4, 3)],
    ];
    let beliefs = [
        BeliefState::from_hands(&hands0),
        BeliefState::from_hands(&hands1),
    ];
    let game = BlueprintHoldem::new(20, 2, 1, 0).with_raise_cap(10);
    let hero_hole = beliefs[me].iter_nonzero().next().unwrap().0;
    let input = SearchRoot {
        game: &game,
        root: root.clone(),
        street_raises: 0,
        history: Vec::new(),
        ranges: beliefs.clone(),
        hero_hole,
    };
    let cfg = VectorSearchConfig {
        iterations: 4_000,
        time_limit: None,
        continuations: 1,
        safe: false,
        ..Default::default()
    };
    let res = vector_search(&input, &Passive, &cfg);

    let leaf = CheckdownLeafEval::new();
    let oracle = Subgame::new(root.clone(), &beliefs, &leaf);
    let expl = exploitability(&oracle, &res.strategy);
    println!("vector search, check-down continuation: {expl:.4} bb exploitable in the oracle");
    assert!(
        expl < 0.05,
        "vector search should be near-optimal in the oracle game, got {expl}"
    );
    assert!((res.hero.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    // Safe: the opponent's best response gains nothing against the
    // searched strategy that it did not gain against the blueprint (here
    // a passive one, so exploitable), and the search still improves on
    // it.
    let opp = 1 - me;
    let blueprint = vector_search(
        &input,
        &Passive,
        &VectorSearchConfig { iterations: 0, min_iterations: 0, time_limit: None, continuations: 1, ..Default::default() },
    );
    let safe = vector_search(&input, &Passive, &VectorSearchConfig { safe: true, ..cfg });
    let br = |strategy: &HashMap<u64, Vec<f64>>| best_response_value(&oracle, opp, strategy);
    let (br_bp, br_safe, br_unsafe) = (br(&blueprint.strategy), br(&safe.strategy), br(&res.strategy));
    println!("opponent best response: vs blueprint {br_bp:.4}, vs safe search {br_safe:.4}, vs unsafe {br_unsafe:.4}");
    assert!(br_safe <= br_bp + 0.02, "safe search conceded {br_safe:.4} > blueprint's {br_bp:.4}");
    assert!(br_safe < br_bp - 0.05, "safe search should still improve on a passive blueprint");
}

/// A deep flop with full ranges and K = 4: valid distributions for every
/// hand, and no hand is left untrained — the property the sampled search
/// lacked.  The report renders.
#[test]
fn four_continuation_flop_search_trains_every_hand() {
    let board = [
        make_card(12, 0),
        make_card(11, 1),
        make_card(7, 2),
        NO_CARD,
        NO_CARD,
    ];
    let root = public_root(board, 40, 1);
    let game = BlueprintHoldem::new(40, 2, 1, 0).with_raise_cap(1);
    let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
    for r in &mut ranges {
        r.remove_board(&board[..3]);
    }
    let hero_hole = [make_card(10, 3), make_card(10, 2)];
    let input = SearchRoot {
        game: &game,
        root,
        street_raises: 0,
        history: Vec::new(),
        ranges: ranges.clone(),
        hero_hole,
    };
    let cfg = VectorSearchConfig {
        iterations: 3,
        time_limit: None,
        min_iterations: 0,
        debug: true,
        ..Default::default()
    };
    let res = vector_search(&input, &Uniform, &cfg);
    let in_range = ranges[input.root.current_player()]
        .probs
        .iter()
        .filter(|&&r| r > 0.0)
        .count();
    let trained = res.root_strategies.iter().flatten().count();
    assert_eq!(
        trained, in_range,
        "every hand in range is trained every iteration"
    );
    for s in res.root_strategies.iter().flatten() {
        assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
    let report = res.report.expect("asked for a report");
    assert!(
        report.contains("our range:") && report.contains("after our"),
        "{report}"
    );
}

/// Leans one way per action, so the biased continuations differ.
struct Skewed;
impl ContinuationPolicy for Skewed {
    fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
        let raw: Vec<f64> = (0..actions.len()).map(|i| 1.0 + i as f64).collect();
        let total: f64 = raw.iter().sum();
        raw.into_iter().map(|x| x / total).collect()
    }
}

/// The leaf walk is zero-sum: seat 0's expected value against
/// seat 1's reach plus seat 1's against seat 0's is exactly 0 — with
/// K = 4 uneven continuation choices, blockers and the runout scale.
#[test]
fn leaf_values_of_both_seats_are_zero_sum() {
    let board = [make_card(12, 0), make_card(11, 1), make_card(7, 2), NO_CARD, NO_CARD];
    let root = public_root(board, 20, 1);
    let game = BlueprintHoldem::new(20, 2, 1, 0).with_raise_cap(1);
    let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
    for r in &mut ranges {
        r.remove_board(&board[..3]);
    }
    let hero_hole = [make_card(10, 3), make_card(10, 2)];
    let input = SearchRoot { game: &game, root, street_raises: 0, history: Vec::new(), ranges, hero_hole };
    let cfg = VectorSearchConfig { warm: 0, prune: 0.0, ..Default::default() };
    let mut s = Search::new(&input, &Skewed, &cfg);
    for (i, r) in s.regrets.iter_mut().enumerate() {
        *r = (i % 7) as f64 - 2.0;
    }
    s.refresh_sigma();
    let chance = s.deal();
    let k = s.k();
    for (id, node) in s.nodes.iter().enumerate() {
        let Kind::Leaf { choice, .. } = &node.kind else { continue };
        let reach = s.ranges.clone();
        let vals = [s.leaf_values(id, 0, &reach, &chance), s.leaf_values(id, 1, &reach, &chance)];
        let mut total = 0.0;
        let mut size = 0.0;
        for seat in 0..2 {
            for h in 0..NUM_COMBOS {
                let sigma = s.current(choice[seat] + h * k, k);
                for c in 0..k {
                    let x = reach[seat][h] * sigma[c] * vals[seat][c][h];
                    total += x;
                    size += x.abs();
                }
            }
        }
        assert!(size > 0.0, "leaf {id} has no value");
        assert!(total.abs() < 1e-9 * size.max(1.0), "leaf {id}: values sum to {total} (scale {size})");
    }
}

/// A stand-in blueprint as concentrated as a trained one: per key a
/// pseudo-random distribution with a few dominant actions, quantized
/// like `CompactPolicy` (so the smallest come out exactly zero).
pub(super) struct Concentrated;
impl ContinuationPolicy for Concentrated {
    fn probs(&self, key: u64, actions: &[Action]) -> Vec<f64> {
        let mut out = vec![0.0; actions.len()];
        self.probs_into(key, actions, &mut out);
        out
    }
    fn probs_into(&self, key: u64, _actions: &[Action], out: &mut [f64]) {
        let mut x = key ^ 0x9E37_79B9_7F4A_7C15;
        for o in out.iter_mut() {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (z >> 11) as f64 / (1u64 << 53) as f64;
            *o = u.powi(8);
        }
        let total: f64 = out.iter().sum();
        for o in out.iter_mut() {
            *o = (*o / total * 65535.0).round() / 65535.0;
        }
        if out.iter().all(|&o| o == 0.0) {
            out[0] = 1.0;
        }
    }
}

/// The default walk pruning stays close to the exact walk: on a deep
/// flop under a concentrated blueprint, every leaf's reach-weighted
/// values move by under 1% of their size.
#[test]
fn walk_pruning_is_close_to_exact() {
    use crate::games::blueprint::RaiseCaps;
    let board = [make_card(12, 0), make_card(7, 1), make_card(2, 2), NO_CARD, NO_CARD];
    let root = public_root(board, 400, 1);
    let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
    let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
    for r in &mut ranges {
        r.remove_board(&board[..3]);
    }
    let hero_hole = [make_card(10, 3), make_card(10, 2)];
    let input = SearchRoot { game: &game, root, street_raises: 0, history: Vec::new(), ranges, hero_hole };
    let exact = Search::new(&input, &Concentrated, &VectorSearchConfig { prune: 0.0, ..Default::default() });
    let pruned = Search::new(&input, &Concentrated, &VectorSearchConfig::default());
    let mut exact = exact;
    exact.refresh_sigma();
    let chance = exact.deal();
    let mut pruned = pruned;
    pruned.refresh_sigma();
    let (mut err, mut size, mut worst) = (0.0, 0.0, 0.0f64);
    for (id, node) in exact.nodes.iter().enumerate() {
        if !matches!(node.kind, Kind::Leaf { .. }) {
            continue;
        }
        let reach = exact.ranges.clone();
        for p in 0..2 {
            let a = &exact.leaf_values(id, p, &reach, &chance);
            let b = &pruned.leaf_values(id, p, &reach, &chance);
            let (mut e, mut z) = (0.0, 0.0);
            for (va, vb) in a.iter().zip(b) {
                for h in 0..NUM_COMBOS {
                    e += reach[p][h] * (va[h] - vb[h]).abs();
                    z += reach[p][h] * va[h].abs();
                }
            }
            err += e;
            size += z;
            if z > 0.0 {
                worst = worst.max(e / z);
            }
        }
    }
    println!("pruning error: {:.5} overall, worst leaf {worst:.5}", err / size);
    assert!(err / size < 0.01, "pruned walk is off by {:.4} of the values", err / size);
}

/// The safe search's reference walk carries one continuation, not K: every
/// leaf choice there is the blueprint, so the single-lane walk must give
/// exactly the K-lane values.
#[test]
fn the_reference_walk_needs_only_the_blueprint_continuation() {
    let board = [make_card(12, 0), make_card(11, 1), make_card(7, 2), NO_CARD, NO_CARD];
    let root = public_root(board, 20, 1);
    let game = BlueprintHoldem::new(20, 2, 1, 0).with_raise_cap(1);
    let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
    for r in &mut ranges {
        r.remove_board(&board[..3]);
    }
    let hero_hole = [make_card(10, 3), make_card(10, 2)];
    let input = SearchRoot { game: &game, root, street_raises: 0, history: Vec::new(), ranges, hero_hole };
    let cfg = VectorSearchConfig { prune: 0.0, safe: true, ..Default::default() };
    let mut s = Search::new(&input, &Concentrated, &cfg);
    s.sigma = s.bp_sigma.clone();
    let chance = s.deal();
    for p in 0..2 {
        s.walk_k = s.k();
        let all = s.traverse(p, None, &chance, None);
        s.walk_k = 1;
        let one = s.traverse(p, None, &chance, None);
        assert!(all.iter().any(|&v| v != 0.0));
        assert_eq!(all, one, "seat {p}");
    }
}
