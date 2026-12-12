# Genuine symmetrised head-on run exposes a fixed-point deadlock

## Claim

`ZXHMRS` is the first confirmed run after forwarding
`DEEPREACH_SYMMETRISE=1` into Docker. In the exact 5 m / 180-degree encounter,
reflection cancellation worked, but the deterministic smooth policy stayed on
the head-on symmetry manifold and captured. This is an operational false-safe
for the deployed controller and a structural control-extraction problem at a
symmetry fixed point.

## Evidence

- Immutable run:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_190012_symmetrised/`
- Detected geometry: `d5.0_b+0_h+180`.
- Initial pursuer yaw moment was numerically zero; total raw yaw impulse over
  the run was only -0.0048 N m. This independently confirms that the symmetry
  flag reached the active controller.
- Separation fell monotonically from 5.000 m to 0.232 m and crossed the 1.0 m
  capture radius.
- All samples were in-domain, with no pursuit guard, horizon extension, or RPM
  saturation.
- Initial value was +3.616 m; realized clearance margin was -0.768 m, producing
  an operational false-safe discrepancy of +4.383 m.

## Mathematical interpretation

At exact head-on, port-starboard reflection maps the physical state to itself.
For a smooth reflection-invariant value approximation, all reflection-odd
costates must vanish there. The Isaacs yaw selector therefore returns zero yaw.
If the actual viscosity solution has a cusp at this state, its classical
gradient is not unique: the two one-sided costates correspond to equally valid
port and starboard branches. Averaging those branches before applying the
nonlinear control selector produces zero, which is generally not either
optimal branch. Thus exact symmetry removes arbitrary wrong-way bias but cannot
provide a deterministic branch choice at the nonsmooth fixed point.

This rollout proves failure of the deployed gradient controller at exact
head-on. It does not alone prove that the underlying viscosity value at that
state is incorrect, because the extracted controller may fail to realize the
value at a nondifferentiable point. The existing formal false-safe and VI gate
failures remain separate evidence against accepting the checkpoint.

## Files changed

- `COLLABORATION/TASKS.md`
- This append-only handoff.

## Recommended next action

Run paired small perturbations around head-on (for example relative bearing
plus/minus 1 degree) and verify that the one-sided yaw commands are opposite
and lead to reflected trajectories. Then implement and audit an explicit
set-valued/tie-break control extraction at the cusp. Keep it separately logged;
do not present a heuristic guard as the raw DeepReach policy.
