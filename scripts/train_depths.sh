#!/usr/bin/env bash
#
# Train one blueprint per stack depth, for tables where stacks and blinds change
# (Chipzen: 100 bb deep, blinds up every 20 hands, until one player has it all).
#
#   tmux new-session -d -s depths './scripts/train_depths.sh; exec bash'
#
# Writes $OUT/<N>bb/, which the `chipzen` client loads, using the buckets of
# BUCKETS_FROM (card buckets do not depend on the stack).  Each depth is a
# retrain.sh run without a match, so an interrupted run continues where it
# stopped, and finished depths are skipped.
#
# Every depth keeps two averages: the schedule's own, and the uniform one after the
# first tenth of the run, which was 15% less exploitable at 200 bb.  Both are
# measured (<N>bb/summary.txt); `chipzen --average=0` plays the second.
#
# The iterations give every table entry the training the 200 bb blueprint gets
# from 10 billion: entries (`memory_estimate`) over nodes per iteration.  Below
# 17 bb that would be under a billion, so those get a billion.  Together the work
# is about 1.45 times that 200 bb run, and the largest table is 4.6 GB,
# 6.9 GB with the second average.
#
# The short depths come first: they take a few hours together, and with them and
# 100 bb the bot can already play test matches.
set -u

cd "$(dirname "$0")/.." || exit 1
OUT=${OUT:-data/depths}
# depth in bb : millions of iterations
DEPTHS=${DEPTHS:-"12:1000 8:1000 5:1000 3:1000 2:1000 100:6500 67:5000 50:4000 33:3000 25:2200 17:1500"}

for d in $DEPTHS; do
    STACK=${d%:*} ITERS=${d#*:}000000 DIR="$OUT/${d%:*}bb" \
        AVERAGES="0@${d#*:}00000" MATCH_HANDS=0 FREE_GB=${FREE_GB:-20} ./scripts/retrain.sh || exit 1
done
echo "all depths are in $OUT"
