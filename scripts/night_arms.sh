#!/usr/bin/env bash
# Runs a night's T1 trainer arms one after another.
#
# human_fly.runtime holds an exclusive GPU lock, so arms cannot overlap; each arm is one
# scripts.night_orchestrator run (smoke stage, main run, tripwire and rollbacks, native evaluation) in
# its own folder. A failed arm is reported and the next one still runs.
#
# usage: scripts/night_arms.sh <night-folder> '<name>|<main-end hh:mm>|<gpu_tracker flags>' ...
# env:   ORCH_ARGS  extra night_orchestrator flags shared by all arms
# Every arm but the last passes --eval-join-seconds 0: the next arm must not wait for its evaluation
# (the confined evaluation job keeps running; the wrapper, the unit's main process, outlives it).
set -euo pipefail

root=${1:?usage: night_arms.sh <night-folder> <arm>...}
shift
cd "$(dirname "$0")/.."
mkdir -p "$root"
read -r -a shared <<<"${ORCH_ARGS:-}"
count=$#
i=0
for spec in "$@"; do
  i=$((i + 1))
  IFS='|' read -r name end extra <<<"$spec"
  join=()
  if [ "$i" -lt "$count" ]; then join=(--eval-join-seconds 0); fi
  echo "$(date -Is) arm $name: main-end $end, flags: $extra" | tee -a "$root/arms.log"
  rc=0
  .venv/bin/python -m scripts.night_orchestrator --tier T1 --skip-gates 512 --ref-mode error \
    --out "$root/$name" --main-end "$end" "--tracker-extra=$extra" "${join[@]}" "${shared[@]}" || rc=$?
  echo "$(date -Is) arm $name: orchestrator returned $rc" | tee -a "$root/arms.log"
done
