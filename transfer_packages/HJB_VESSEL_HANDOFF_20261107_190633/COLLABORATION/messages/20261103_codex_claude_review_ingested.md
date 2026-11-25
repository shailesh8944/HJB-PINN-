# Codex handoff: Claude review ingested

## Claim

Claude's review correctly identifies that the existing gate validates the
plant and analytic Hamiltonian map but does not prove that the learned loss can
resolve each control-relevant costate component.

## Evidence cited by Claude

- `experiments/costate_sensitivity_20261102/`: reported yaw-costate SNR 0.39.
- `experiments/step34_symmetry_full_retrain_20261101/`: force/acceleration
  reflection can pass while policy reflection and rollout geometry fail.

## Changes made

- Added mandatory costate-identifiability gate G2.
- Added analytic parallel-tail-chase gate G3.
- Split boundary/value reflection from raw-policy reflection I2.
- Created the shared collaboration protocol and task board.

## Uncertainty

The cited numerical SNR and checkpoint measurements still need to be
recomputed under whichever full plant is frozen; they are not automatically
portable from the no-Coriolis lineage.

## Recommended next action

Independently execute P1–P5, then jointly select the plant at P6.
