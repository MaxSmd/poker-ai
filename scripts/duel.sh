#!/usr/bin/env bash
#
# Bot A against bot B locally, on mirrored deals (play duel).
#
#   tmux new-session -d -s duel '~/poker-ai/scripts/duel.sh; exec bash'
#
# Default: the vectorized search (flop + turn, 3 s) against the blueprint it
# searches from — does the search help at all?  A 10k Slumbot match can only
# see ±30 bb/100; mirrored deals cancel the cards' luck, so a few thousand
# pairs should resolve a few bb/100.
#
#   A_FLAGS  bot A's flags beyond the shared ones   (default --search)
#   VS       flags bot B adds (B = A minus search flags), e.g.
#            VS="--data=data/bp_3321" for blueprint against blueprint
#   PAIRS    mirrored deal pairs                    (default 3000)
#
# Caveat: the search assumes the blueprint plays on beyond its leaves, which
# against the blueprint holds exactly and flatters it — a loss here is
# strong evidence, a win still wants Slumbot or `play expl` behind it.
# Result: $OUT.log (last lines) and a spot report of A's play.
set -u

cd "$(dirname "$0")/.." || exit 1
DIR=${DIR:-data/bp_fine}
CAPS=${CAPS:-3,3,2,1}
PAIRS=${PAIRS:-3000}
A_FLAGS=${A_FLAGS:---search}
VS=${VS:-}
OUT=${OUT:-$DIR/duel_search}
BIN=${BIN:-./target/release}

[ -x "$BIN/play" ] || { echo "missing $BIN/play — run: cargo build --release"; exit 1; }
# shellcheck disable=SC2086  # A_FLAGS is a word list
nice -n 19 "$BIN/play" duel "$PAIRS" --cap="$CAPS" --data="$DIR" $A_FLAGS --vs="$VS" \
    --log-hands="$OUT.jsonl" > "$OUT.log" 2>&1
echo "exit $?"
python3 scripts/spot_report.py "$OUT.jsonl" >> "$OUT.log"
grep -E "^Done:|^Bot " "$OUT.log"
