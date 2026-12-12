# Start here: vessel controller and research handoff

This folder is a portable context/inference package, not a verified real-vessel autopilot. Copy the entire folder to the laptop before working. No commands run automatically. Existing checkpoints remain diagnostic; final1.5s evaluations have failures.

## For the new assistant
Read in this order:
1. AGENTS.md and COLLABORATION/README.md.
2. COLLABORATION/STATUS.md, DECISIONS.md, TASKS.md.
3. COLLABORATION/messages/20261107_1858_codex_training_mavsim_next_strategy.md.
4. experiments/near_headon_response_20261107/TARGET_DIAGNOSIS.md and COMPARISON.md.
5. experiments/madr_lookahead_comparison_20261106/runs/madr_full_002/final_evaluations.json.

The user's goal is parallel individual-vessel calibration and learning-controller improvement, followed by calibrated simulation and staged hardware tests. No3s training has been launched. Do not mistake a proposed3s experiment for a completed or approved production change. Check current laptop hardware and existing boat-control software before editing interfaces. Preserve existing control software and manual override.

## Portable inference check (no vessel/network commands)
Install Python3 and create a virtual environment using the laptop's normal Python launcher. Then, from this folder:

    python -m pip install -r requirements-inference.txt
    python verify_package.py
    python verify_inference.py

Both checks must pass. The latter only loads the explicitly named seed1 model and compares saved outputs. It does not connect to vessels or MAVSIM. File checksums detect transfer corruption, not scientific correctness.

## Model selection
The MAVSIM-tested model is mavsim_deepreach_controller/model_madr_seed1_20261107.npz, intrinsically reflection-symmetric. Training normalization1.5s; simulator used fixed rolling1.3s queries over15s encounters. Older model_ens files are historical references, not the selected controller. Three final PyTorch checkpoints and evaluations are also included; seed2 final was NOT the seed2 snapshot used in the earlier head-on comparison.

## Hardware integration still needed
Determine OS, ROS/ROS2/MAVLink/custom transport, boat addresses and message schemas, sensor frames and units, estimator timestamps, actuator identities and command units, manual override/stop handling. The current start_deepreach.sh uses Docker and MAVSIM cloud/session authentication; it is NOT a real-vessel launcher. ROS2_TOPICS.md describes simulator topics, not verified boat topics. Simulation RPM conversion is not a verified PWM/ESC calibration. Do not send those numbers to hardware without a measured mapping.

First perform telemetry-only verification and individual-vessel calibration: thrust, yaw signs, acceleration, turning, coast-down, command delay. Reconcile measurements with frozen training physics before autonomous pursuit-evasion. Known evader near-headon weakness and simulator timing discrepancy remain unresolved.

## Portability and scope
Original absolute paths in historical scripts/metadata identify provenance on the source computer. The new assistant must resolve them under this folder; do not blindly execute old launchers or research scripts. The two verify scripts are portable. Training runtime/virtualenv, full datasets, Docker image, credentials and raw controller console logs are omitted. Install platform-appropriate dependencies separately; requirements.lock.txt is source-environment reference, not a portable installer. Final checkpoints are for inspection; this is not a complete exact-resume training archive.

Collaboration history and selected reports are included, not a verbatim export of the entire chat. A filesystem-capable assistant can read this folder. Ordinary ChatGPT without local-file access requires uploading START_HERE.md and the selected handoff/files. Local access does not automatically grant shell or hardware access.

## Added complete implementation lineage
Read TRAINING_CODE_MAP.md for the actual vessel dynamics, HJI residual, MPC dataset search and training entry points. Project-owned earlier source/snapshots and initial continuation checkpoints are now included. CODE_ADDITIONS.json lists the added paths.

## Completeness audit
Read PACKAGE_AUDIT.md for included dependencies and known omissions. Run `python verify_training_files.py` for non-training dependency checks. Reference MPC source/license and commit provenance are now included.
