#!/usr/bin/env bash
#
# Train a blueprint and measure the averages it kept.
#
#   tmux new-session -d -s retrain '~/poker-ai/scripts/retrain.sh; exec bash'
#
# Two changes against data/bp_fine, in one run:
#
#   * thinner menu   Slumbot's half-pot flop bet and 6 bb 3-bet are on it, and
#                    fewer raise sizes make the table 8.9 GB instead of 19.5
#                    (docs/options.md).  A blueprint only fits the
#                    code it was trained with, so bp_fine needs the old build.
#   * three averages the deployed strategy is a weighted mean over the run.  The
#                    schedule weighs iteration t by t^2; AVERAGES are kept beside
#                    it (4 more bytes per slot each), because on small games a
#                    flatter one is far better where hands are rarely visited
#                    (docs/options.md).  Training is identical for all of them,
#                    so step 4 compares only the averaging.
#
# Each step is skipped if its output exists, and training resumes from its
# checkpoint, so re-running after an interruption continues where it stopped.
# Re-running with a larger ITERS extends the run.
#
#   1. buckets  linked from BUCKETS_FROM, or built with `cluster`  (5-8 h)
#   2. train    ITERS iterations, once the machine has room        (1-2 days)
#   3. chart    preflop strategy -> $DIR/chart.txt                 (seconds)
#   4. expl     each average's exploitability on the same flops    (hours)
#   5. match    MATCH_HANDS hands against Slumbot, off by default: never run
#               one beside another match
#
# STACK is the depth in big blinds (scripts/train_depths.sh trains several).  An
# empty AVERAGES keeps only the main average, an empty EXPL_SEEDS skips step 4.
#
# WAIT_LOAD: training starts once the load average has been below this for three
# checks, five minutes apart.  0 starts at once.
#
# Result: $DIR/summary.txt.  Rule, fixed beforehand: another average replaces
# t^2 only if it is at least 10% less exploitable under BOTH seeds; then
# confirm it with `play duel` before a match.
set -u

cd "$(dirname "$0")/.." || exit 1
DIR=${DIR:-data/bp_menu}
CAPS=${CAPS:-3,3,2,1}
STACK=${STACK:-200}
BUCKETS=${BUCKETS:-"12000 12000 1200"}
BUCKETS_FROM=${BUCKETS_FROM:-data/bp_fine}
ITERS=${ITERS:-10000000000}
AVERAGES=${AVERAGES-1,0@1000000000}
TRAIN_FLAGS=${TRAIN_FLAGS:-"--no-baseline --discount=1.5,0.5,2"}
CHUNK=${CHUNK:-200000000}
THREADS=${THREADS:-32}
WAIT_LOAD=${WAIT_LOAD:-70}
FREE_GB=${FREE_GB:-45}
EXPL_FLOPS=${EXPL_FLOPS:-32}
EXPL_SEEDS=${EXPL_SEEDS-1 2}
MATCH_HANDS=${MATCH_HANDS:-0}
BIN=${BIN:-./target/release}

for b in cluster train play; do
    [ -x "$BIN/$b" ] || { echo "missing $BIN/$b — run: cargo build --release"; exit 1; }
done
mkdir -p "$DIR" || exit 1
step() { printf '=== %s  %s\n' "$(date '+%m-%d %H:%M')" "$*"; }

have_buckets() { [ -f "$1/flop_buckets.bin" ] && [ -f "$1/turn_buckets.bin" ] && [ -f "$1/river_buckets.bin" ]; }

# All three or none, so `cluster` never finds a link to write through.
if ! have_buckets "$DIR" && have_buckets "$BUCKETS_FROM"; then
    step "using the buckets of $BUCKETS_FROM"
    for street in flop turn river; do
        ln -s "$(realpath "$BUCKETS_FROM/${street}_buckets.bin")" "$DIR/" || exit 1
    done
fi
if ! have_buckets "$DIR"; then
    step "cluster $BUCKETS -> $DIR"
    # shellcheck disable=SC2086  # BUCKETS is a word list
    POKER_AI_CLUSTER_MEM_GB=8 POKER_AI_RIVER_OCHS=1 RAYON_NUM_THREADS=$THREADS \
        nice -n 19 "$BIN/cluster" 0 1 $BUCKETS --data="$DIR" > "$DIR/cluster.log" 2>&1 \
        || { step "cluster FAILED — see $DIR/cluster.log"; exit 1; }
fi

# Wait until the 1-minute load is below WAIT_LOAD three times in a row.
wait_for_room() {
    [ "$WAIT_LOAD" -gt 0 ] || return 0
    local calm=0 load
    step "waiting for a load below $WAIT_LOAD"
    while :; do
        load=$(cut -d. -f1 /proc/loadavg)
        if [ "$load" -lt "$WAIT_LOAD" ]; then calm=$((calm + 1)); else calm=0; fi
        [ "$calm" -lt 3 ] || return 0
        sleep 300
    done
}

CKPT="$DIR/blueprint_holdem_soa.ckpt"
DONE=$(cat "$DIR/trained_iters" 2>/dev/null || echo 0)
if [ "$DONE" -lt "$ITERS" ]; then
    # Without the checkpoint `--resume` would silently start over from
    # iteration 0 and overwrite the blueprint.
    if [ "$DONE" -gt 0 ] && [ ! -f "$CKPT" ]; then
        step "cannot extend $DONE -> $ITERS: $CKPT was deleted"
        exit 1
    fi
    wait_for_room
    # Two checkpoints exist while one is being written.
    free=$(df -Pk "$DIR" | awk 'NR == 2 { print int($4 / 1000000) }')
    [ "$free" -ge "$FREE_GB" ] || { step "only $free GB free under $DIR, need $FREE_GB"; exit 1; }
    step "train $ITERS iterations, $STACK bb, caps $CAPS, $TRAIN_FLAGS, averages ${AVERAGES:-none}"
    # shellcheck disable=SC2086  # TRAIN_FLAGS is a word list
    nice -n 19 "$BIN/train" blueprint "$ITERS" "$STACK" 1 --cap="$CAPS" --soa --atomic="$THREADS" \
        $TRAIN_FLAGS ${AVERAGES:+--also-average="$AVERAGES"} --chunk="$CHUNK" --resume --data="$DIR" \
        >> "$DIR/train.log" 2>&1 \
        || { step "train FAILED — see $DIR/train.log"; exit 1; }
    # Results of a shorter run are not results of this one.
    if [ "$DONE" -gt 0 ]; then
        mkdir -p "$DIR/at_$DONE"
        for f in "$DIR"/chart.txt "$DIR"/expl_*.txt "$DIR"/hands.jsonl "$DIR"/slumbot.log; do
            [ ! -f "$f" ] || mv "$f" "$DIR/at_$DONE/"
        done
    fi
    echo "$ITERS" > "$DIR/trained_iters"
    DONE=$ITERS
fi

if [ ! -f "$DIR/chart.txt" ]; then
    step "preflop chart -> $DIR/chart.txt"
    # Via a temp file, so a failure is retried next run rather than kept.
    "$BIN/play" chart --cap="$CAPS" --stack-bb="$STACK" --data="$DIR" > "$DIR/chart.tmp" 2>&1 \
        && mv "$DIR/chart.tmp" "$DIR/chart.txt" \
        || { step "chart FAILED — see $DIR/chart.tmp"; exit 1; }
fi

# Same flops, samples and seed for every average, so the differences are paired.
for seed in $EXPL_SEEDS; do
    for policy in "$DIR"/blueprint_holdem.bin "$DIR"/blueprint_holdem.avg-*.bin; do
        [ -f "$policy" ] || continue
        name=$(basename "$policy" .bin)
        name=${name#blueprint_holdem}
        name=${name#.}
        out="$DIR/expl_${name:-main}_seed$seed"
        [ ! -f "$out.txt" ] || continue
        step "exploitability of ${name:-the main average}, seed $seed"
        RAYON_NUM_THREADS=$THREADS nice -n 19 "$BIN/play" expl --cap="$CAPS" --stack-bb="$STACK" --data="$DIR" \
            --policy="$policy" --flops="$EXPL_FLOPS" --seed="$seed" > "$out.tmp" 2> "$out.err" \
            && mv "$out.tmp" "$out.txt" \
            || { step "expl FAILED — see $out.err"; exit 1; }
    done
done

if [ "$MATCH_HANDS" -gt 0 ] && [ ! -f "$DIR/slumbot.log" ]; then
    step "slumbot $MATCH_HANDS hands"
    nice -n 19 "$BIN/play" slumbot "$MATCH_HANDS" --search --cap="$CAPS" --stack-bb="$STACK" --data="$DIR" \
        --log-hands="$DIR/hands.jsonl" > "$DIR/slumbot.tmp" 2>&1 \
        && mv "$DIR/slumbot.tmp" "$DIR/slumbot.log" \
        || { step "match FAILED — see $DIR/slumbot.tmp"; exit 1; }
fi

{
    echo "Blueprint $STACK bb, caps $CAPS, buckets $BUCKETS, $DONE iterations, $TRAIN_FLAGS ($DIR)"
    grep -E "info sets|Saved" "$DIR/train.log" | tail -4
    if [ -n "$EXPL_SEEDS" ]; then
        echo
        echo "Exploitability (main is t^2; another average needs 10% less under both seeds):"
        grep -H "Abstract-game exploitability" "$DIR"/expl_*_seed?.txt | sed "s|^$DIR/||"
    fi
    if [ -f "$DIR/slumbot.log" ]; then
        echo
        grep -E "^Done:|^Blueprint lookups|^Abstraction tracking" "$DIR/slumbot.log"
        python3 scripts/spot_report.py "$DIR/hands.jsonl"
    fi
} | tee "$DIR/summary.txt"
step "done — $DIR/summary.txt"
