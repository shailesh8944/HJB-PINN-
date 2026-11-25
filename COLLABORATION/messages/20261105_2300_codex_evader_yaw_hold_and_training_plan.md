# Evader yaw hold and training-integration handoff

## Claim

The apparent mid-turn evader stop in the valid `DJEGDI` run is associated with
the learned evader yaw moment collapsing while the vessel still has substantial
plant lag. A diagnostic controller layer now preserves the value-selected yaw
sign and raises any nonzero evader yaw command below 0.50 N m to 0.50 N m.

This layer is disabled by default. It is an actuator/controller diagnostic and
must not be described as a raw DeepReach policy result or used as teacher
ground truth.

## Evidence

- Source run:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_224515_symmetrised/`
- Local full-controller preflight with both the value branch selector and yaw
  hold enabled passed: 6 calls, 5.84 ms policy time, six models.
- The synthetic preflight selected `raw_e_tau_r_Nm=-0.083857`; the diagnostic
  layer applied `-0.500000`, preserving the learned negative sign, and logged
  `evader_yaw_hold_active=1`.

## Uncertainty

No live repeated MAVSIM A/B run has yet established improved capture/escape
statistics. The learned 9D plant and MAVSIM plant still lack a completed live
derivative match. The accepted ensemble also lacks bounded-exploitability
certification. Therefore MAVSIM outcomes remain audit evidence rather than
training labels.

## Files changed

- `mavsim_deepreach_controller/deepreach_controller.py`
- `mavsim_deepreach_controller/start_deepreach.sh`
- `experiments/controller_to_training_integration_20261105/PLAN.md`
- `COLLABORATION/TASKS.md`

## Recommended next action

Run repeated matched A/B scenarios with the yaw hold disabled and enabled,
record raw and applied moments, then complete the live plant derivative probe.
For training, add only independently verified branch/action supervision,
false-safe counterexamples, and targeted low-speed/symmetry sampling. Retain
branch hysteresis and minimum actuator authority in the deployment controller.
