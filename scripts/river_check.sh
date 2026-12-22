#!/usr/bin/env bash
#
# Does the safe river solve fix the river, before spending days on a match?
# For halle (needs the trained blueprint):
#
#   tmux new-session -d -s river '~/poker-ai/scripts/river_check.sh; exec bash'
#
# The leak: as small blind facing a 40-80% river bet we raise 40%, Slumbot
# 15% (80k logged hands).  Two checks, neither plays Slumbot:
#
#   1. replay  the logged spots with the old solve (`default`, which must
#              reproduce the log) and the safe one.
#   2. exact   what a best response wins against each solve (`play river`).
#
# The rule, fixed before the run.  PASS needs all of:
#   * the replay is faithful, and the safe solve is judged FIXES by
#     scripts/replay_spots.py: fold and raise rates within 10 points of
#     Slumbot's, top pair or better folded at most 10%;
#   * it gives a best response less than half of what the old solve does.
# Then play the match.  Otherwise do not.
#
#   LOG   the hand log; must come from the blueprint in DIR, played without
#         --search (default $DIR/hands_10k.jsonl)
set -u

cd "$(dirname "$0")/.." || exit 1
DIR=${DIR:-data/bp_fine}
CAPS=${CAPS:-3,3,2,1}
LOG=${LOG:-$DIR/hands_10k.jsonl}
SPOTS=${SPOTS:-300}
RIVERS=${RIVERS:-30}
THREADS=${THREADS:-16}
OUT=${OUT:-$DIR/river_check_$(date +%Y%m%d_%H%M)}
PLAY=./target/release/play
export POKER_AI_RESOLVE_THREADS=$THREADS

[ -x "$PLAY" ] || { echo "missing $PLAY — run: cargo build --release"; exit 1; }
[ -f "$LOG" ] || { echo "no hand log at $LOG (set LOG=...)"; exit 1; }
mkdir -p "$OUT" || exit 1
play() { nice -n 19 "$PLAY" "$@" --threads="$THREADS" --cap="$CAPS" --data="$DIR"; }

python3 scripts/replay_spots.py select "$LOG" --street=river --seat=SB --spot="vs bet" \
    --size=40-80% --max="$SPOTS" --out="$OUT/spots.jsonl" || exit 1
play replay --spots="$OUT/spots.jsonl" --out="$OUT/default.jsonl" --river-trusting > "$OUT/default.log" 2>&1 \
    || { echo "replay failed — see $OUT/default.log"; exit 1; }
play replay --spots="$OUT/spots.jsonl" --out="$OUT/safe.jsonl" > "$OUT/safe.log" 2>&1 \
    || { echo "replay failed — see $OUT/safe.log"; exit 1; }
play river --log="$LOG" --rivers="$RIVERS" --out="$OUT/rivers.jsonl" > "$OUT/rivers.log" 2>&1 \
    || { echo "river check failed — see $OUT/rivers.log"; exit 1; }

{
    python3 scripts/replay_spots.py summarize "$OUT/spots.jsonl" default="$OUT/default.jsonl" safe="$OUT/safe.jsonl"
    echo
    grep -A5 "^Given to a best-responding" "$OUT/rivers.log"
} | tee "$OUT/summary.txt"
python3 - "$OUT" <<'PY' | tee -a "$OUT/summary.txt"
import json, re, sys
out = sys.argv[1]
fixes = re.search(r"^  safe +FIXES the leak", open(f"{out}/summary.txt").read(), re.M) is not None
rivers = [json.loads(ln) for ln in open(f"{out}/rivers.jsonl") if ln.strip()]
def given(arm):
    return sum(r["arms"][arm]["loss_bb"] / r["pot_bb"] for r in rivers) / len(rivers)
half = bool(rivers) and given("safe") < 0.5 * given("trusting")
print(f"\nreplay {'passes' if fixes else 'FAILS'}, exact check {'passes' if half else 'FAILS'}: "
      + ("PASS — play the match" if fixes and half else "FAIL — do not play the match yet"))
PY
