use super::*;
use poker_ai::games::blueprint::BlueprintHoldem;
use poker_ai::play::CompactPolicy;
use serde_json::json;

/// A player without a blueprint (uniform), searching nothing.
fn player() -> Player {
    let bots = [10, 100]
        .map(|bb| {
            let game = BlueprintHoldem::new(bb * 2, 2, 1, 0).with_raise_caps(RaiseCaps([3, 3, 2, 1]));
            let cfg = BotConfig { river_iters: 5, turn_iters: 2, exact_shoves: true, ..Default::default() };
            (bb, poker_ai::play::Bot::new(game, CompactPolicy::from_entries(vec![]), cfg))
        })
        .into();
    Player::new(Arc::new(Shared::new(DepthBots::new(bots), None)))
}

/// A `turn_request` as the server sends it, through the SDK's own parser.
fn request(history: Value, phase: &str, board: Value, chips: [i64; 5], valid: Value) -> GameState {
    let [mine, theirs, to_call, min_raise, max_raise] = chips;
    chipzen_bot::parse_game_state(&json!({
        "type": "turn_request", "match_id": "m", "seq": 9, "seat": 0, "request_id": "q", "round_id": "r1",
        "valid_actions": valid,
        "state": {
            "hand_number": 7, "phase": phase, "board": board, "your_hole_cards": ["Ah", "Kd"],
            "pot": 0, "your_stack": mine, "opponent_stacks": [theirs], "to_call": to_call,
            "min_raise": min_raise, "max_raise": max_raise, "action_history": history,
            "your_seat": 0, "dealer_seat": 0,
        },
    }))
}

fn act(seat: u8, action: &str, amount: u32, phase: &str) -> Value {
    json!({"seat": seat, "action": action, "amount": amount, "phase": phase, "is_timeout": false})
}

#[test]
fn passes_the_sdks_offline_checks() {
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    assert!(runtime.block_on(conformance(player())));
}

/// Decisions that come due together are all done by 70% of the clock.
#[test]
fn matches_share_the_clock() {
    let ms = Duration::from_millis;
    assert_eq!(time_to_think(ms(5_000), ms(0), 1), ms(2_500));
    let mut waited = ms(0);
    for due in [3, 2, 1] {
        waited += time_to_think(ms(5_000), waited, due);
    }
    assert!(waited > ms(3_490) && waited <= ms(3_500), "{waited:?}");
    assert_eq!(time_to_think(ms(5_000), ms(4_000), 1), ms(250));

    let p = player();
    let due = Due::new(&p.shared.due);
    assert_eq!(p.shared.due.load(Ordering::SeqCst), 1);
    drop(due);
    assert_eq!(p.shared.due.load(Ordering::SeqCst), 0);
}

#[test]
fn a_server_message_becomes_a_legal_answer() {
    let mut p = player();
    let history = json!([
        act(0, "post_small_blind", 75, "preflop"),
        act(1, "post_big_blind", 150, "preflop"),
        act(0, "raise", 400, "preflop"),
        act(1, "call", 250, "preflop"),
        act(1, "raise", 300, "flop"),
    ]);
    let state = request(history, "flop", json!(["Ts", "7h", "2d"]), [9_000, 10_000, 300, 600, 9_000], json!(["fold", "call", "raise"]));
    let turn = turn(&state).unwrap();
    let spot = turn.spot().unwrap().unwrap();
    assert_eq!((spot.action.as_str(), spot.stakes.big_blind, spot.stakes.stack), ("b400c/b300", 150, 9_400));
    assert!(matches!(p.answer(&state).unwrap(), Answer::Fold | Answer::Call | Answer::Raise(600..=9_000)));
}

/// If the server acted for us, the next turn does not continue our answer:
/// the hand is read again instead of being played from a wrong history.
#[test]
fn a_move_the_server_made_for_us_restarts_the_hand() {
    let mut p = player();
    let blinds = [act(0, "post_small_blind", 50, "preflop"), act(1, "post_big_blind", 100, "preflop")];
    let state = request(json!(blinds), "preflop", json!([]), [9_950, 9_900, 50, 200, 10_000], json!(["fold", "call", "raise"]));
    p.answer(&state).unwrap();
    // Pretend we had answered with a raise that never arrived.
    p.hand.as_mut().unwrap().2 = "b300".into();
    let mut later = blinds.to_vec();
    later.extend([act(0, "call", 50, "preflop"), act(1, "check", 0, "preflop"), act(1, "raise", 100, "flop")]);
    let state = request(json!(later), "flop", json!(["Ts", "7h", "2d"]), [9_900, 9_800, 100, 200, 9_900], json!(["fold", "call", "raise"]));
    p.answer(&state).unwrap();
    assert!(p.hand.as_ref().unwrap().2.starts_with("ck/b100"));
}

#[test]
fn a_table_it_cannot_read_is_checked_or_folded() {
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    let _inside = runtime.enter();
    let state = |valid| request(json!([]), "preflop", json!([]), [9_950, 9_900, 50, 200, 10_000], valid);
    let mut p = player();
    assert!(matches!(p.decide(&state(json!(["fold", "call"]))), Action::Fold));
    assert!(matches!(p.decide(&state(json!(["check", "raise"]))), Action::Check));
}

/// The heads-up hand the SDK's package check plays, as recorded from the
/// server (chipzen-sdk, `package_check/recordings.json`, Apache-2.0): four
/// decisions, one per street.  The turn state names no seats; the client of the
/// SDK adds ours, 0 here.
#[test]
fn the_recorded_hand_is_read_on_every_street() {
    let turns: Vec<Value> = serde_json::from_str(include_str!("recorded_turns.json")).unwrap();
    let read: Vec<String> = turns
        .iter()
        .map(|t| turn(&chipzen_bot::parse_game_state(t)).unwrap().spot().unwrap().unwrap().action)
        .collect();
    assert_eq!(read, ["", "ck/k", "ck/kk/b10", "ck/kk/b10c/k"]);

    // With the wrong seat it is an error, never a hand played backwards.
    let mut state = chipzen_bot::parse_game_state(&turns[0]);
    state.your_seat = 1;
    assert!(turn(&state).unwrap().spot().is_err());
}
