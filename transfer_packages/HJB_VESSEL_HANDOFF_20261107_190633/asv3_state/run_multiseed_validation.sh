#!/usr/bin/env bash
set -euo pipefail

PYTHON="../.kcs-verification-venv/bin/python"
ROOT="results/multiseed_100k"
mkdir -p "$ROOT"

for seed in 1 2; do
  run="$ROOT/seed${seed}"
  mkdir -p "$run"
  cat > "$run/STATUS.json" <<EOF
{
  "status": "training",
  "seed": $seed,
  "target_steps": 100000,
  "device": "cuda"
}
EOF
  "$PYTHON" train.py \
    --allow-model-derived-calibration \
    --out "$run" \
    --steps 100000 \
    --points 65000 \
    --source-points 1000 \
    --checkpoint-every 10000 \
    --log-every 100 \
    --seed "$seed" \
    --device cuda | tee "$run/train.log"

  cat > "$run/STATUS.json" <<EOF
{
  "status": "validating",
  "seed": $seed,
  "target_steps": 100000,
  "device": "cuda"
}
EOF
  "$PYTHON" validate_baseline.py \
    "$run/seed${seed}_step100000.pt" \
    --out "$run/independent_validation" \
    --device cuda \
    --heldout 250000 \
    --structural 100000 \
    --nesting 100000 \
    --rollouts-per-class 64 \
    --seed $((20261009 + seed)) | tee "$run/validation.log"
  cat > "$run/STATUS.json" <<EOF
{
  "status": "completed",
  "seed": $seed,
  "target_steps": 100000,
  "device": "cuda"
}
EOF
done

cat > "$ROOT/STATUS.json" <<EOF
{
  "status": "completed",
  "seeds": [0, 1, 2],
  "steps_per_seed": 100000
}
EOF
