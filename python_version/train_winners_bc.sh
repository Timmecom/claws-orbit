#!/usr/bin/env bash
# Run the corrected behavioral cloning: clone ONLY the winning seats.
#
# Why: the original BC trained on every seat in every replay, so ~53% of the
# demonstrations were losing-seat play (verified: reward==-1 rows outnumber
# reward==+1 rows in the shards). This driver re-trains with --winners-only,
# which drops every row whose terminal reward <= 0, so the policy only imitates
# how the winners played. In 4-player games the three opponents still appear
# inside the winner's observation (the winner's view of the board) -- we just
# never use their moves as imitation targets.
#
# It is safe to run on the ALREADY-EXTRACTED winners+losers shards: the filter
# happens at train time, so no re-extraction / raw replays are needed. (If you
# do re-extract from replays on the server, pass --winners-only to
# offline.extract_transitions for the same effect at the data level.)
#
# Usage:
#   ./train_winners_bc.sh [SHARDS_GLOB] [OUT_PT]
#   SHARDS_GLOB  default: ../archive/isaiah_1000/shards/shard_*.npz
#   OUT_PT       default: ../checkpoints_for_training/bc_v31_winners.pt
#
# Env knobs:
#   EPOCHS (20)  BATCH_SIZE (1024)  LR (3e-4)  NUM_PLAYERS (both)
#   DEVICE (auto)  PYTHON (python)
#   WITH_PPO (0) -- when 1, chains the PPO finetune from the BC weights on success.
set -euo pipefail
cd "$(dirname "$0")"

SHARDS="${1:-../archive/isaiah_1000/shards/shard_*.npz}"
OUT="${2:-../checkpoints_for_training/bc_v31_winners.pt}"
PYTHON="${PYTHON:-python}"
EPOCHS="${EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
LR="${LR:-3e-4}"
NUM_PLAYERS="${NUM_PLAYERS:-both}"
WITH_PPO="${WITH_PPO:-0}"

echo "=== preflight: shards + winner/loser split ==="
# Resolve the glob and refuse to run if it matched nothing, then print the
# split so you can SEE the filter is doing what you expect before training.
"$PYTHON" - "$SHARDS" "$NUM_PLAYERS" <<'PY'
import sys, glob
import numpy as np
pat = sys.argv[1]
num_players = sys.argv[2]
fs = sorted(glob.glob(pat))
if not fs:
    sys.exit(f"FATAL: no shards matched: {pat}")
win = loss = 0
mode_counts = {2: 0, 4: 0}
for f in fs:
    z = np.load(f)
    if num_players != "both" and "num_agents" not in z.files:
        sys.exit(f"FATAL: {f} has no num_agents array; re-extract shards before NUM_PLAYERS={num_players}.")
    keep = slice(None)
    if num_players != "both":
        keep = z["num_agents"] == int(num_players)
    r = z["reward"][keep]
    win  += int((r > 0).sum())
    loss += int((r <= 0).sum())
    if "num_agents" in z.files:
        for n in (2, 4):
            mode_counts[n] += int((z["num_agents"][keep] == n).sum())
tot = win + loss
if tot == 0:
    sys.exit(f"FATAL: no rows matched num_players={num_players}; check your shards or filter.")
print(f"  shards         : {len(fs)}")
print(f"  num_players    : {num_players}")
print(f"  total rows     : {tot:,}")
if mode_counts[2] or mode_counts[4]:
    print(f"  2p rows        : {mode_counts[2]:,}")
    print(f"  4p rows        : {mode_counts[4]:,}")
print(f"  winning seats  : {win:,}  ({win/tot:.1%})  <- kept")
print(f"  losing  seats  : {loss:,}  ({loss/tot:.1%})  <- dropped by --winners-only")
if win == 0:
    sys.exit("FATAL: no winning-seat rows found; nothing to clone.")
PY

echo
echo "=== training (winners-only) -> ${OUT} ==="
"$PYTHON" train_bc_v31.py \
    --shards "$SHARDS" \
    --out    "$OUT" \
    --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --lr "$LR" \
    --winners-only --num-players "$NUM_PLAYERS" \
    ${DEVICE:+--device "$DEVICE"}

if [[ ! -f "$OUT" ]]; then
    echo "FATAL: training finished but no checkpoint at ${OUT} (no val improvement?)." >&2
    exit 1
fi
echo
echo "=== done. best checkpoint: ${OUT} ==="
echo "meta: ${OUT}.meta.json"

PPO_CMD="$PYTHON train_v3_off_1.py --run-name off1_winners \
    --save-dir ../checkpoints_for_training --bc-init $OUT  # + your usual train_v3_4 flags (--num-envs etc.)"

if [[ "$WITH_PPO" == "1" ]]; then
    echo
    echo "=== WITH_PPO=1: chaining PPO finetune from BC weights ==="
    eval "$PPO_CMD"
else
    echo
    echo "Next: PPO finetune from these winners-only weights with"
    echo "  $PPO_CMD"
    echo "(set WITH_PPO=1 to run it automatically here.)"
fi
