#!/usr/bin/env bash
#
# Why does --search lead the flop so often as the big blind?
#
#   ~/poker-ai/scripts/debug_search.sh
#
# The 10k match with --search on data/bp_fine led the flop 52% as BB (the
# blueprint alone 8%, Slumbot 15%) and raised 53% facing a bet (blueprint
# 9%), and lost −51.9 ± 31.2 bb/100.  This replays 40 of those BB flop
# decisions with --search-debug, which prints, for each:
#
#   * our hand's value (bb) for every action, and how often the search and
#     the blueprint play each;
#   * our whole range's mix, search vs blueprint;
#   * after each of our actions, the opponent's range-averaged reply in the
#     search next to the blueprint's.
#
# If the search's opponent folds to our lead far more than the blueprint's,
# the opponent model inside the search is the problem; if it folds about as
# often but our leads still show higher values, the leaf rollouts are.
# Takes a few minutes (most of it loading the blueprint).
set -u

cd "$(dirname "$0")/.." || exit 1
DIR=${DIR:-data/bp_fine}
LOG=${LOG:-$DIR/hands_search.jsonl}
OUT=${OUT:-$DIR/search_debug}
N=${N:-40}

[ -x ./target/release/play ] || { echo "missing ./target/release/play — run: cargo build --release"; exit 1; }
mkdir -p "$OUT" || exit 1
python3 scripts/replay_spots.py select "$LOG" --street=flop --seat=BB --spot=unopened \
    --max="$N" --out="$OUT/spots.jsonl" || exit 1
nice -n 19 ./target/release/play replay --spots="$OUT/spots.jsonl" --out="$OUT/trace.jsonl" \
    --cap=3,3,2,1 --data="$DIR" --search --search-debug > "$OUT/replay.log" 2> "$OUT/debug.txt"
echo "exit $? — $(grep -c '^--- search' "$OUT/debug.txt") searches in $OUT/debug.txt"
