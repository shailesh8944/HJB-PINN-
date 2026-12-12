#!/bin/bash
# Run one MAVSIM scenario twice -- plain policy, then exactly symmetrised --
# and analyse both.  The MAVSIM session must already be running the config
# named by CONFIG_ID (see /mnt/newvolume/HJB-PINN1/mavsim_configs/INDEX.json);
# this script cannot select the config, only the controller.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "Usage: $0 CONTROLLER_CODE CONFIG_ID" >&2
  echo "  CONFIG_ID e.g. matched_symmetric_C90P  (plant_scenario)" >&2
  echo "  It MUST match the .mavsim config loaded in the MAVSIM session." >&2
  exit 2
fi
CODE="$1"; CONFIG_ID="$2"
# Which exported model to run.  Default is the symmetric-retrain seed1 export,
# whose training physics matches the sookshma_matched_symmetric_* plants.
MODEL="${DEEPREACH_MODEL:-model_retrain_seed1.npz}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IDX=/mnt/newvolume/HJB-PINN1/mavsim_configs/INDEX.json
python3 - "$IDX" "$CONFIG_ID" <<'PY' || { echo "Unknown CONFIG_ID" >&2; exit 2; }
import json,sys
idx=json.load(open(sys.argv[1]))['configs']
key=f'sookshma_{sys.argv[2]}.mavsim'
if key not in idx: sys.exit(1)
print('config:', json.dumps(idx[key]))
PY
STAMP="$(date +%Y%m%d_%H%M%S)"
BASE="$ROOT/journal_results/symmetry_comparison_20261102/${CONFIG_ID}_${STAMP}"
for MODE in plain symmetrised; do
  [ "$MODE" = symmetrised ] && SYM=1 || SYM=0
  echo "=== $CONFIG_ID :: $MODE :: $MODEL (DEEPREACH_SYMMETRISE=$SYM) ==="
  BEFORE="$(find "$ROOT/logs" -maxdepth 1 -name 'controller_*.csv' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
  DEEPREACH_ENABLE_COMMANDS=1 \
  DEEPREACH_PURSUIT_GUARD=0 \
  DEEPREACH_SYMMETRISE="$SYM" \
  DEEPREACH_WARMUP_S=3.0 \
  DEEPREACH_RUN_S=10.0 \
  DEEPREACH_MODEL_PATH="/app/user_code/$MODEL" \
  "$ROOT/start_deepreach.sh" "$CODE" --rate 10
  LATEST="$(find "$ROOT/logs" -maxdepth 1 -name 'controller_*.csv' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  if [ -z "$LATEST" ] || [ "$LATEST" = "$BEFORE" ]; then
    echo "No new controller log for $MODE -- aborting." >&2; exit 1
  fi
  OUT="$BASE/$MODE"; mkdir -p "$OUT"
  cp "$LATEST" "$OUT/raw_controller_log.csv"
  python3 "$ROOT/analyze_deepreach.py" "$LATEST" --out "$OUT" \
    --checkpoint "$MODEL (symmetrise=$SYM)" \
    --checkpoint-status "functional diagnostic; not safety certified"
  echo "{\"config_id\":\"$CONFIG_ID\",\"mode\":\"$MODE\",\"symmetrise\":$SYM,\"model\":\"$MODEL\"}" > "$OUT/run_meta.json"
done
python3 "$ROOT/compare_symmetry.py" "$BASE"
sha256sum "$BASE"/*/* > "$BASE/CHECKSUMS.sha256"
echo "Saved: $BASE"
