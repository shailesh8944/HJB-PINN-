#!/bin/bash
# Run ONE MAVSIM DeepReach scenario and store the result for later diagnosis.
#
#   ./run_scenario.sh CODE [plain|symmetrised] [MODEL_NPZ] [LABEL]
#
#   CODE   controller code from the MAVSIM session (required)
#   mode   plain (default) or symmetrised  -- DEEPREACH_SYMMETRISE 0/1
#   MODEL  model_retrain_seed1.npz (default) or model_step34.npz
#   LABEL  free-text note stored with the run, e.g. "matched_symmetric_C45P"
#
# One run per MAVSIM session: the session binds one controller and the run
# moves the vessels, so reset and get a fresh code for each run.
#
# The scenario is detected from the log, so the label is only a note -- runs
# are filed under the detected geometry and cannot be mislabelled.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ "$#" -ge 1 ] || { sed -n '2,16p' "$0" | sed 's/^# \?//'; exit 2; }
CODE="$1"; MODE="${2:-plain}"; MODEL="${3:-model_retrain_seed1.npz}"; LABEL="${4:-}"
# sbc = plain raw policy + SB1 symmetry-branch-commit HYBRID evader layer
# (experiments/symmetry_branch_commit_20261121). Labelled hybrid, never raw HJI.
SBC=0
case "$MODE" in plain) SYM=0;; symmetrised) SYM=1;; sbc) SYM=0; SBC=1;; *) echo "mode must be plain|symmetrised|sbc" >&2; exit 2;; esac
export DEEPREACH_SYMMETRY_BRANCH_COMMIT="$SBC"
# MODEL may be a comma-separated LIST, which loads a value ensemble. The
# accepted model is a 6-network ensemble; no single seed passes the gates.
IFS=, read -ra _MS <<< "$MODEL"
CPATH=""
for _m in "${_MS[@]}"; do
  [ -f "$ROOT/$_m" ] || { echo "model not found: $ROOT/$_m" >&2; exit 2; }
  CPATH="${CPATH:+$CPATH,}/app/user_code/$_m"
done
echo "models: ${#_MS[@]}"

# Run length must come FROM THE MODEL, not a hardcoded constant. The 10.0 s
# default was left over from the 10 s step34 model; against the 15 s ensemble it
# stopped the policy with remaining_s = 5.1 s still on the clock, truncating the
# final third of the learned horizon - exactly the endgame where V -> ell, the
# value is sharpest and capture occurs. Y7JEC6 was still closing, and
# accelerating, when it was cut off.
#
# Exactly one trained horizon keeps horizon_cycle = 0. Beyond it the controller
# RESTARTS the time coordinate (phase 'extension'), which is receding-horizon
# reuse - legitimate, but a different mode that must be labelled as such.
MODEL_JSON="$ROOT/${_MS[0]%.npz}.json"
if [ -z "${DEEPREACH_RUN_S:-}" ] && [ -f "$MODEL_JSON" ]; then
  RUN_S="$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['horizon_s'])" "$MODEL_JSON")"
  echo "run length from model horizon: ${RUN_S}s (one full horizon, no extension)"
else
  RUN_S="${DEEPREACH_RUN_S:-10.0}"
  echo "run length overridden: ${RUN_S}s"
fi

# Exercise control_loop locally before spending a session code. base_controller
# CATCHES control-loop exceptions, so a broken controller looks exactly like a
# dead simulation - zero rows, no engagement. Three codes were lost that way.
if ! DEEPREACH_MODEL_PATH="$MODEL" python3 "$ROOT/preflight_check.py"; then
  echo "ABORT: preflight failed - fix the controller before using a session code." >&2
  exit 3
fi

BEFORE="$(ls -t "$ROOT"/logs/controller_*.csv 2>/dev/null | head -1 || true)"
BEFORE_MARK="$ROOT/logs/.run_start_marker"; touch "$BEFORE_MARK"
echo "=== $MODE (DEEPREACH_SYMMETRISE=$SYM)  model=$MODEL  code=$CODE ==="

DEEPREACH_ENABLE_COMMANDS=1 DEEPREACH_PURSUIT_GUARD=0 DEEPREACH_SYMMETRISE="$SYM" \
DEEPREACH_WARMUP_S="${DEEPREACH_WARMUP_S:-3.0}" DEEPREACH_RUN_S="$RUN_S" \
DEEPREACH_MODEL_PATH="$CPATH" \
"$ROOT/start_deepreach.sh" "$CODE" --rate 10 >"$ROOT/logs/last_docker.log" 2>&1 &
DPID=$!

# Wait for a new log, then for the policy phase to finish (phase=complete).
LOG=""
for _ in $(seq 1 60); do
  CAND="$(ls -t "$ROOT"/logs/controller_*.csv 2>/dev/null | head -1 || true)"
  [ -n "$CAND" ] && [ "$CAND" != "$BEFORE" ] && { LOG="$CAND"; break; }
  sleep 1
done
if [ -z "$LOG" ]; then
  echo "No new controller log appeared. Docker output:" >&2
  tail -15 "$ROOT/logs/last_docker.log" >&2
  kill "$DPID" 2>/dev/null; exit 1
fi
echo "log: $LOG"
for _ in $(seq 1 180); do
  # Column 7 is `phase`; column 4 is simulation time.  Testing column 4 kept
  # the controller alive after the trained horizon and silently entered the
  # receding-horizon extension during otherwise one-horizon experiments.
  [ "$(awk -F, 'NR>1 && $7=="complete"' "$LOG" | wc -l)" -ge 3 ] && break
  kill -0 "$DPID" 2>/dev/null || break
  sleep 1
done
sleep 2
docker ps -q --filter ancestor=mavlab/mavsim-controller:latest | xargs -r docker stop >/dev/null 2>&1
wait "$DPID" 2>/dev/null

OUT="$ROOT/journal_results/scenarios_20261102/$(date +%Y%m%d_%H%M%S)_${MODE}"
HTTP_LOG="$(ls -t "$ROOT"/logs/http_*.csv 2>/dev/null | head -1 || true)"
[ -n "$HTTP_LOG" ] && [ "$HTTP_LOG" -nt "$BEFORE_MARK" ] || HTTP_LOG=""
python3 "$ROOT/record_run.py" "$LOG" --out "$OUT" --mode "$MODE" --code "$CODE" \
        --model "$MODEL" --label "$LABEL" ${HTTP_LOG:+--http "$HTTP_LOG"} || exit 1
python3 "$ROOT/analyze_deepreach.py" "$OUT/raw_controller_log.csv" --out "$OUT" \
        --checkpoint "$MODEL (symmetrise=$SYM)" \
        --checkpoint-status "functional diagnostic; not safety certified" >/dev/null 2>&1
( cd "$OUT" && sha256sum ./* > CHECKSUMS.sha256 2>/dev/null )
echo
echo "NOTE: reset the MAVSIM session and get a fresh code before the next run."
