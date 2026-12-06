#!/usr/bin/env bash
#
# Replay big-blind flop decisions with the vectorized search and print what
# it thinks.
#
#   ~/poker-ai/scripts/debug_search.sh
#
# The old per-hand sampled search led the flop 52% as BB (blueprint 8%,
# Slumbot 15%) and lost -51.9 ± 31.2 bb/100: with ~2 rollouts per hand its
# range-wide strategy was noise (both players shoving 5-12% everywhere).
# --search now runs the range-vectorized search (resolving::vector_search,
# 3 s per decision).  This replays N logged BB flop spots with
# --search-debug, which prints for each search: iterations, our hand's mix,
# our whole range's mix next to the blueprint's, and the opponent's replies.
#
# Pass before playing a match: range-wide Check stays the bulk (BB lead
# within ~10 points of Slumbot's 15%), AllIn near 0 for both players.
# SEARCH_FLAGS adds flags (e.g. "--search-rollouts=4" or "--search-sampled").
set -u

cd "$(dirname "$0")/.." || exit 1
DIR=${DIR:-data/bp_fine}
LOG=${LOG:-$DIR/hands_search.jsonl}
OUT=${OUT:-$DIR/search_debug}
N=${N:-40}
SEARCH_FLAGS=${SEARCH_FLAGS:-}

[ -x ./target/release/play ] || { echo "missing ./target/release/play — run: cargo build --release"; exit 1; }
mkdir -p "$OUT" || exit 1
python3 scripts/replay_spots.py select "$LOG" --street=flop --seat=BB --spot=unopened \
    --max="$N" --out="$OUT/spots.jsonl" || exit 1
# shellcheck disable=SC2086  # SEARCH_FLAGS is a word list
nice -n 19 ./target/release/play replay --spots="$OUT/spots.jsonl" --out="$OUT/trace.jsonl" \
    --cap=3,3,2,1 --data="$DIR" --search --search-debug $SEARCH_FLAGS > "$OUT/replay.log" 2> "$OUT/debug.txt"
echo "exit $? — $(grep -c '^--- search' "$OUT/debug.txt") searches in $OUT/debug.txt"
python3 scripts/search_summary.py "$OUT/debug.txt"
