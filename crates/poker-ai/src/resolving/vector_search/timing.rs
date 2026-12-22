//! Timing and convergence probes: `#[ignore]`d, printed, not gates.

use super::*;
use poker_core::action::Action;
use crate::games::blueprint::RaiseCaps;
use crate::resolving::belief_state::BeliefState;
use poker_core::make_card;
use poker_core::state::MAX_PLAYERS;

/// Mostly check/call, the rest spread: a stand-in blueprint.
struct MostlyPassive;
impl ContinuationPolicy for MostlyPassive {
    fn probs(&self, _key: u64, actions: &[Action]) -> Vec<f64> {
        let passive = actions.iter().position(|a| matches!(a, Action::Check | Action::Call));
        let n = actions.len() as f64;
        match passive {
            Some(i) if actions.len() > 1 => {
                (0..actions.len()).map(|j| if j == i { 0.8 } else { 0.2 / (n - 1.0) }).collect()
            }
            _ => vec![1.0 / n; actions.len()],
        }
    }
}

/// How the range-wide root mix moves with iterations, cold and warm.
#[test]
#[ignore]
fn vector_search_convergence_probe() {
    let board = [make_card(12, 0), make_card(7, 1), make_card(2, 2), NO_CARD, NO_CARD];
    let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
    holes[0] = [make_card(0, 1), make_card(1, 1)];
    holes[1] = [make_card(0, 2), make_card(1, 2)];
    let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
    let mut root = GameState::new(2, 2, 1, [400; MAX_PLAYERS], holes, board, 0);
    root.apply_action(Action::Raise(4));
    root.apply_action(Action::Call);
    let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
    for r in &mut ranges {
        r.remove_board(&board[..3]);
    }
    let runs = [(0u64, 20u64), (20, 5), (20, 20), (20, 57)];
    for (warm, iters) in runs {
        let input = SearchRoot {
            game: &game,
            root: root.clone(),
            street_raises: 0,
            history: Vec::new(),
            ranges: ranges.clone(),
            hero_hole: [make_card(10, 3), make_card(10, 2)],
        };
        let cfg = VectorSearchConfig {
            iterations: iters,
            time_limit: None,
            min_iterations: 0,
            debug: true,
            warm,
            ..Default::default()
        };
        let res = vector_search(&input, &MostlyPassive, &cfg);
        let rep = res.report.unwrap();
        println!("warm {warm:3} {iters:5}: {}", rep.lines().find(|l| l.contains("our range")).unwrap());
    }
}

/// Iteration cost on a 200bb single-raised pot, flop and turn:
/// `cargo test --release -p poker-ai --lib vector_search_speed -- --ignored --nocapture`
#[test]
#[ignore]
fn vector_search_speed() {
    let board = [
        make_card(12, 0),
        make_card(7, 1),
        make_card(2, 2),
        make_card(9, 3),
        NO_CARD,
    ];
    let mut holes = [[NO_CARD; 2]; MAX_PLAYERS];
    holes[0] = [make_card(0, 1), make_card(1, 1)];
    holes[1] = [make_card(0, 2), make_card(1, 2)];
    let game = BlueprintHoldem::new(400, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
    for (street, k, prune) in [(1u8, 4usize, 0.0), (1, 4, 1e-3), (2, 4, 0.0), (2, 4, 1e-3)] {
        let mut root = GameState::new(2, 2, 1, [400; MAX_PLAYERS], holes, board, 0);
        root.apply_action(Action::Raise(4)); // 2bb open, called
        root.apply_action(Action::Call);
        while root.street < street {
            root.apply_action(Action::Check);
        }
        let visible = root.board_cards_count();
        let mut ranges = [BeliefState::uniform(), BeliefState::uniform()];
        for r in &mut ranges {
            r.remove_board(&board[..visible]);
        }
        let input = SearchRoot {
            game: &game,
            root,
            street_raises: 0,
            history: Vec::new(),
            ranges,
            hero_hole: [make_card(10, 3), make_card(10, 2)],
        };
        let cfg = VectorSearchConfig {
            iterations: 6,
            time_limit: None,
            min_iterations: 0,
            continuations: k,
            prune,
            debug: true,
            ..Default::default()
        };
        let res = vector_search(&input, &super::tests::Concentrated, &cfg);
        let rep = res.report.unwrap();
        println!("street {street} K={k} prune {prune}: {}", rep.lines().next().unwrap());
        let walk = rep.lines().find(|l| l.trim_start().starts_with("walk per iteration")).unwrap();
        println!("  {}", walk.trim());
    }
}
