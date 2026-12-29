#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/run_confined.sh <profile> [-- <command...>]

Profiles (overridable via MEM_RESERVE, MEM_MAX, VRAM, CPUS, TIMEOUT, JOB_NAME, EXTRA_CONFINE_ARGS):
  compile     1G reserve / 2G max,   2 CPUs,  5m timeout
  test        2G reserve / 4G max,   4 CPUs, 20m timeout
  eval-cpu    4G reserve / 6G max,   4 CPUs, 35m timeout
  viewer      6G reserve / 9G max,   4 CPUs, 45m timeout
  playwright  2G reserve / 4G max,   4 CPUs, 10m timeout
  vision-gpu  4G reserve / 6G max,   4G VRAM, 4 CPUs, 60m timeout (Gentle GPU)
  train-gpu   6G reserve / 10G max,  4500M VRAM, 4 CPUs, 60m timeout (Gentle GPU)
  custom      2G reserve / 4G max,   4 CPUs, 30m timeout (set MEM_RESERVE/MEM_MAX/VRAM explicitly)
EOF
}

if [[ $# -lt 1 ]]; then
    usage >&2
    exit 2
fi

PROFILE="$1"
shift
if [[ "${1:-}" == "--" ]]; then
    shift
fi

if [[ $# -lt 1 ]]; then
    echo "Error: missing command after profile '$PROFILE'" >&2
    usage >&2
    exit 2
fi

DEF_MEM_RESERVE=""
DEF_MEM_MAX=""
DEF_VRAM=""
DEF_CPUS=""
DEF_TIMEOUT=""

case "$PROFILE" in
    compile)
        DEF_MEM_RESERVE="1G"
        DEF_MEM_MAX="2G"
        DEF_CPUS="2"
        DEF_TIMEOUT="5m"
        ;;
    test)
        DEF_MEM_RESERVE="2G"
        DEF_MEM_MAX="4G"
        DEF_CPUS="4"
        DEF_TIMEOUT="20m"
        ;;
    eval-cpu)
        DEF_MEM_RESERVE="4G"
        DEF_MEM_MAX="6G"
        DEF_CPUS="4"
        DEF_TIMEOUT="35m"
        ;;
    viewer)
        DEF_MEM_RESERVE="6G"
        DEF_MEM_MAX="9G"
        DEF_CPUS="4"
        DEF_TIMEOUT="45m"
        ;;
    playwright)
        DEF_MEM_RESERVE="2G"
        DEF_MEM_MAX="4G"
        DEF_CPUS="4"
        DEF_TIMEOUT="10m"
        ;;
    vision-gpu)
        DEF_MEM_RESERVE="4G"
        DEF_MEM_MAX="6G"
        DEF_VRAM="4G"
        DEF_CPUS="4"
        DEF_TIMEOUT="60m"
        ;;
    train-gpu)
        DEF_MEM_RESERVE="6G"
        DEF_MEM_MAX="10G"
        DEF_VRAM="4500M"
        DEF_CPUS="4"
        DEF_TIMEOUT="60m"
        ;;
    custom)
        DEF_MEM_RESERVE="2G"
        DEF_MEM_MAX="4G"
        DEF_VRAM=""
        DEF_CPUS="4"
        DEF_TIMEOUT="30m"
        ;;
    *)
        echo "Error: unknown profile '$PROFILE'" >&2
        usage >&2
        exit 2
        ;;
esac

USE_MEM_RESERVE="${MEM_RESERVE:-$DEF_MEM_RESERVE}"
USE_MEM_MAX="${MEM_MAX:-$DEF_MEM_MAX}"
USE_VRAM="${VRAM:-$DEF_VRAM}"
USE_CPUS="${CPUS:-$DEF_CPUS}"
USE_TIMEOUT="${TIMEOUT:-$DEF_TIMEOUT}"
USE_JOB_NAME="${JOB_NAME:-}"
USE_EXTRA="${EXTRA_CONFINE_ARGS:-}"

CMD_ARGS=(
    aira confine
    --memory-reserve "$USE_MEM_RESERVE"
    --memory-max "$USE_MEM_MAX"
    --cpus "$USE_CPUS"
    --timeout "$USE_TIMEOUT"
)

if [[ -n "$USE_VRAM" ]]; then
    CMD_ARGS+=(--vram "$USE_VRAM")
fi
if [[ -n "$USE_JOB_NAME" ]]; then
    CMD_ARGS+=(--name "$USE_JOB_NAME")
fi
if [[ -n "$USE_EXTRA" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=($USE_EXTRA)
    CMD_ARGS+=("${EXTRA_ARR[@]}")
fi

CMD_ARGS+=(-- "$@")
exec "${CMD_ARGS[@]}"
