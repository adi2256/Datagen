#!/bin/bash
# Run a job list (one line = "PART SPLIT ARM...") with N parallel workers (each ~3 GB RAM).
# usage: bash experiments/queue.sh JOBFILE N LOGDIR      (runs from $HOME: the project mount can drop its cwd)
EVAL=$(cd "$(dirname "$0")/.." && pwd)
JOBS=$1; N=${2:-4}; LOG=${3:-$HOME/logs}; mkdir -p $LOG
DATA=${DATA:-$EVAL/../c3a_generator/data/wt5_board5.npz}
cd "$HOME"
grep -v '^#' "$JOBS" | xargs -P "$N" -L 1 bash -c 'cd "$HOME"; OMP_NUM_THREADS=1 python -W ignore '"$EVAL"'/experiments/run_eval.py '"$DATA"' '"$EVAL"'/results --part "$0" --splits "$1" --arms "${@:2}" --threads 1 >> '"$LOG"'/"$0".log 2>&1'
