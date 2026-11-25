# Clean frozen-plant scratch training handoff

## Claim

A new isolated 15-second DeepReach experiment has been prepared at
`experiments/deepreach_frozen_scratch_20261106`. It starts from fresh network
weights and fresh Adam optimisers for three seeds. It contains no old
checkpoints and refuses production launch without independently verified
teacher values.

## Implemented lessons

- immutable symmetric no-Coriolis frozen dynamics;
- exact terminal condition and reflection-equivariant value;
- 0.5-second discrete horizon ladder followed by a 15-second hold;
- balanced uniform, boundary, encounter, head-on and all-heading sampling;
- teacher value weight 10 and region-weighted PDE residual;
- no analytic tail-chase penalty, costate penalty or rollout capture labels;
- raw-policy and boundary acceptance criteria recorded before launch;
- three fresh seeds and no single-seed acceptance;
- fail-closed teacher-data integrity and evidence checks.

## Evidence

- `experiments/deepreach_frozen_scratch_20261106/experiment.json`
- `experiments/deepreach_frozen_scratch_20261106/preflight.py`
- `experiments/deepreach_frozen_scratch_20261106/launch.sh`
- `experiments/deepreach_frozen_scratch_20261106/source/source_manifest.json`

The source hash check passes. The current system Python does not include
PyTorch, and the verified teacher dataset is absent, so production launch is
correctly blocked.

## Uncertainty and next action

The 144 false-safe states copied to `data/audit_targets.json` are targets, not
labels. An independent finite-horizon game solver must produce values passing
exploitability <= 0.05, reflection, multi-start, time-step and domain checks.
After that, select a CUDA-enabled PyTorch environment and launch through the
single `launch.sh` entry point.
