#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$HERE/preflight.py" --require-teacher
mkdir -p "$HERE/runs"
cd "$HERE/source"
exec python3 train_frozen.py \
  --out "$HERE/runs/main" \
  --device cuda \
  --steps 150000 \
  --batch 3072 \
  --seeds 0 1 2 \
  --horizon 15 \
  --lr 2e-5 \
  --residual original \
  --sampling encounter_replay_mixture \
  --boundary-fraction 0.30 \
  --replay-fraction 0.15 \
  --headon-fraction 0.05 \
  --orientation-fraction 0.30 \
  --structure-penalty 0.5 \
  --terminal-tau-fraction 0.25 \
  --terminal-tau-window 0.3 \
  --nonneg-correction \
  --equivariant \
  --labels "$HERE/data/verified_teacher_15s.npz" \
  --pretrain-steps 30000 \
  --data-weight 10 \
  --label-batch 1024 \
  --horizon-ladder \
  --rung-seconds 0.5 \
  --ladder-frac 0.8 \
  --lr-drop-horizon 7 \
  --lr-drop-scale 0.15 \
  --pde-symmetry-sigma 0.15 \
  --pde-far-weight 0.05 \
  --fresh-optimizer \
  --checkpoint-every 2500
