#!/usr/bin/env bash
# Runs a night's T1 trainer arms one after another.
#
# human_fly.runtime holds an exclusive GPU lock, so arms cannot overlap; each arm is one
# scripts.night_orchestrator run (smoke stage, main run, tripwire and rollbacks, native evaluation) in
# its own folder. A failed arm is reported and the next one still runs.
#
# usage: scripts/night_arms.sh <night-folder> '<name>|<main-end hh:mm>|<gpu_tracker flags>[|<seed ppo.pt>]' ...
# env:   ORCH_ARGS  extra night_orchestrator flags shared by all arms
# Every arm but the last passes --eval-join-seconds 0 so the next arm does not wait for the
# evaluator; the wrapper then evaluates that arm's newest save itself (confined, in the background),
# unless the evaluator already did (16 Nov: the last save of the first arm went unevaluated).
set -euo pipefail

root=${1:?usage: night_arms.sh <night-folder> <arm>...}
shift
cd "$(dirname "$0")/.."
mkdir -p "$root"
read -r -a shared <<<"${ORCH_ARGS:-}"
starts=3
for ((k = 0; k < ${#shared[@]}; k++)); do
  if [ "${shared[$k]}" = "--eval-starts" ]; then starts=${shared[$((k + 1))]}; fi
done
bank=/home/mark/tmp/human-fly/claude/clip-bank

final_eval() { # <arm folder>
  local newest stem split b
  newest=$(ls "$1"/main-t1/tracker-*.pt 2>/dev/null | sort | tail -1 || true)
  [ -n "$newest" ] || return 0
  stem=$(basename "$newest" .pt)
  for split in train dev; do
    [ -f "$1/native-eval/$stem/$split/report.json" ] && continue
    b=$bank/bank.npz; [ "$split" = dev ] && b=$bank/dev-bank.npz
    aira confine --memory-reserve 2560M --name "hf-final-eval-$(basename "$1")-$stem-$split" --timeout 2h -- \
      .venv/bin/python -m scripts.eval_tracker --tracker "$newest" --bank "$b" --starts "$starts" \
      --out "$1/native-eval/$stem/$split" >>"$1/final-eval.log" 2>&1 &
  done
}

count=$#
i=0
for spec in "$@"; do
  i=$((i + 1))
  IFS='|' read -r name end extra seed <<<"$spec"
  join=() seeding=()
  if [ "$i" -lt "$count" ]; then join=(--eval-join-seconds 0); fi
  if [ -n "${seed:-}" ]; then seeding=("--seed-ppo=$seed"); fi
  echo "$(date -Is) arm $name: main-end $end, flags: $extra, seed: ${seed:-none}" | tee -a "$root/arms.log"
  rc=0
  .venv/bin/python -m scripts.night_orchestrator --tier T1 --skip-gates 512 --ref-mode error \
    --out "$root/$name" --main-end "$end" "--tracker-extra=$extra" "${seeding[@]}" "${join[@]}" "${shared[@]}" || rc=$?
  echo "$(date -Is) arm $name: orchestrator returned $rc" | tee -a "$root/arms.log"
  if [ "$i" -lt "$count" ]; then final_eval "$root/$name"; fi
done
wait
