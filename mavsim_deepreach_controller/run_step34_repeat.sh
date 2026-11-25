#!/bin/bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "Usage: $0 CONTROLLER_CODE CASE_ID" >&2
  echo "CASE_ID must be H4 or C90 and must match the MAVSIM initial condition." >&2
  exit 2
fi
CODE="$1"
CASE_ID="$2"
case "$CASE_ID" in H4|C90) ;; *) echo "Unknown case: $CASE_ID" >&2; exit 2;; esac
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BEFORE="$(find "$ROOT/logs" -maxdepth 1 -name 'controller_*.csv' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
DEEPREACH_ENABLE_COMMANDS=1 \
DEEPREACH_PURSUIT_GUARD=0 \
DEEPREACH_WARMUP_S=3.0 \
DEEPREACH_RUN_S=10.0 \
DEEPREACH_MODEL_PATH=/app/user_code/model_step34.npz \
"$ROOT/start_deepreach.sh" "$CODE" --rate 10
LATEST="$(find "$ROOT/logs" -maxdepth 1 -name 'controller_*.csv' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
if [ -z "$LATEST" ] || [ "$LATEST" = "$BEFORE" ]; then
  echo "No new controller log was created." >&2
  exit 1
fi
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/journal_results/step34_repeatability_20261102/${CASE_ID}_${STAMP}"
mkdir -p "$OUT"
cp "$LATEST" "$OUT/raw_controller_log.csv"
python3 "$ROOT/analyze_deepreach.py" "$LATEST" --out "$OUT" \
  --checkpoint "original step-34 no-Coriolis joint_30000.pt" \
  --checkpoint-status "functional diagnostic; not safety certified"
sha256sum "$OUT"/* > "$OUT/CHECKSUMS.sha256"
echo "Saved run: $OUT"
