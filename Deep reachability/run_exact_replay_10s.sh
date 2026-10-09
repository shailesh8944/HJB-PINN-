#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir"

python_bin="${PYTHON_BIN:-$script_dir/../.venv/bin/python}"
output_dir="${OUTPUT_DIR:-output/exact_replay_10s_production}"
resume="${RESUME:-0}"
mkdir -p "$(dirname -- "$output_dir")"
log_path="${output_dir}.log"

"$python_bin" -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

args=(train_exact_replay_10s.py --device cuda --steps 100000 --batch 2048
      --checkpoint-every 5000 --seeds 0 1 --out "$output_dir")
if [[ "$resume" == "1" ]]; then
    args+=(--resume)
fi

"$python_bin" "${args[@]}" 2>&1 | tee -a "$log_path"
"$python_bin" render_short_horizon.py --device cuda --study "$output_dir"
"$python_bin" render_controlled_tests.py --device cuda --study "$output_dir"

echo "Training and visualizations complete: $output_dir"
