#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -lt 1 ]; then
  echo "Usage: $0 CONTROLLER_CODE [extra controller arguments]" >&2
  exit 2
fi
export MAVSIM_CONTROLLER_MODE=calibration
export CALIBRATION_ENABLE_COMMANDS="${CALIBRATION_ENABLE_COMMANDS:-1}"
exec "$ROOT/start_deepreach.sh" "$@"
