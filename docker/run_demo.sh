#!/usr/bin/env bash
# Repeats the simulations in parallel workers, then compares (see Dockerfile).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stride=${PHRI_STRIDE:-10}
procs=${PHRI_PROCS:-2}
out=${PHRI_OUT:-/out}
rm -f "$out"/replay_*.csv

# Gtk, loaded by src/experiments.jl, refuses to load without a display.
Xvfb :77 -screen 0 1024x768x24 -nolisten tcp >/dev/null 2>&1 &
trap 'kill %1 2>/dev/null || true' EXIT
export DISPLAY=:77 OPENBLAS_NUM_THREADS=1
sleep 2

pids=()
for worker in $(seq "$procs"); do
    julia "$here/replay.jl" "$worker" "$procs" "$stride" "$out/replay_$worker.csv" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
julia "$here/check.jl" "$out"
