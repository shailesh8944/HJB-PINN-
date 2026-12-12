# Package completeness audit

## Present
Selected NumPy model and metadata; all three final PyTorch checkpoints; initial checkpoints referenced by actual continuation config; frozen source and actual trainer/MPC/HJI/dynamics files; recorded preflight, evaluation fixtures and final evaluations; collaboration handoffs; diagnostic CSV/JSON/plots; earlier project source; pinned official two-player MPC reference with LICENSE and commit provenance; single-player PDF; portable inference/file checks.

Run verify_training_files.py to check active training source/config against the recorded preflight, existence of initial checkpoints/fixtures, and optional CPU loading of final models if PyTorch is installed. This does not rerun numerical preflight or certify trained values.

## Still deliberately not included / not yet implemented
- Complete verbatim chat: use handoff and collaboration history, not a claim of chat export.
- Every historical artifact/full MPC datasets/intermediate RNG state: no guarantee exact-resume of arbitrary earlier runs. Historical reports may reference omitted large artifacts.
- Python virtualenv, PyTorch wheels/CUDA runtime and MAVSIM Docker image: install for target OS/GPU. Current test_section3.py explicitly requires CUDA; do not assume its test suite runs CPU-only.
- MADR2510.18845v1 PDF is not locally available here; reference source/provenance are included.
- Real-vessel communications adapter, actual telemetry/ESC mapping and measured calibration: these require the other laptop and boats. No hardware launcher is ready.
- Personal tokens/passwords: acquire fresh sessions/connections where needed.

Historical absolute paths are not portable. Current original experiment.json deliberately preserves its recorded paths/hashes; before a new run, create a separate working copy, rebase initial-checkpoint paths and rerun appropriate preflight. Do not bypass hashes. Do not run older launchers simply because they exist. Treat exact source snapshots as provenance and select the actual run implementation via TRAINING_CODE_MAP.md.

The3s training successor remains proposed, not included as completed code. The original trainer enforces1.5s. Package completeness does not mean hardware readiness or successful final validation.
