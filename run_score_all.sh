#!/usr/bin/env bash
# Run score_all.py auto-tournament with sensible presets and timestamped logs.
#
# Modes:
#   dry-run     - print roster and ETA, no games played
#   quick       - 10-agent subset (LB top + builtins + rule-agents), n=4 (~30 min)
#   full        - all 29 agents, n=2 (~6.8 h)  [default]
#   background  - same as full but nohup'd, prints PID
#
# Extra args after the mode are forwarded to score_all.py:
#   ./run_score_all.sh full --include-checkpoints
#   ./run_score_all.sh quick --policy-mode deterministic
#   ./run_score_all.sh background --n 1
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

LOG_DIR="$HERE/logs"
mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/score_all_${TS}.log"

PYTHON="${PYTHON:-python}"

QUICK_PATTERN='random|starter|v2_value|lb-001|smoke7__19|smoke6__2|run_v229|smoke5__39|smoke5__26|smoke5__42'

MODE="${1:-full}"
shift || true

case "$MODE" in
  dry-run)
    "$PYTHON" score_all.py --dry-run "$@"
    ;;
  quick)
    echo "[quick] 10-agent subset, n=4 -> $LOG_FILE"
    "$PYTHON" score_all.py --include "$QUICK_PATTERN" --n 4 "$@" 2>&1 | tee "$LOG_FILE"
    ;;
  full)
    echo "[full] 29 agents, n=2 (ETA ~6.8h) -> $LOG_FILE"
    "$PYTHON" score_all.py --n 2 "$@" 2>&1 | tee "$LOG_FILE"
    ;;
  background)
    echo "[background] 29 agents, n=2 -> $LOG_FILE"
    nohup "$PYTHON" score_all.py --n 2 "$@" > "$LOG_FILE" 2>&1 &
    PID=$!
    echo "PID: $PID"
    echo "Tail: tail -f $LOG_FILE"
    echo "Stop: kill $PID"
    ;;
  -h|--help|help)
    sed -n '1,16p' "$0"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    echo "Usage: $0 [dry-run|quick|full|background] [extra-args...]" >&2
    exit 1
    ;;
esac
