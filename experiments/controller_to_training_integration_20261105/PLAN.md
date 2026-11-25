# Controller findings to DeepReach training plan

## Objective

Train the value gradient to produce stable pursuer-minimizing and
evader-maximizing yaw branches directly, while correcting the observed
false-safe boundary states. Controller hysteresis and actuator persistence are
deployment mechanisms and are not substitutes for a correct HJI value.

## Evidence to freeze

- Six-network accepted screening ensemble and its exact manifests.
- Raw, pursuer-only selector, dual-selector, and Schmitt-selector MAVSIM logs.
- False-safe states: 135 deg/4 m and -145 deg/4 m at zero bearing and zero
  initial velocity, including complete time-series states.
- Four-candidate one-second frozen-plant values, selected min-max branches,
  branch margins, raw/applied controls, and domain flags.

MAVSIM outcomes remain validation/audit evidence, not teacher ground truth,
until the MAVSIM derivative probe matches the frozen training plant.

## Training changes

1. Sample zero-bearing and near-zero-bearing states densely at headings
   +/-45, +/-90, +/-135, +/-145, +/-160, and +/-180 degrees, ranges 1--8 m,
   and low-speed transients including exactly zero speed.
2. Retain exact terminal condition, frozen symmetric no-Coriolis physics,
   HJI-VI sign convention, and six-seed ensemble protocol.
3. Add branch/action supervision only from independently verified min-max
   rollouts or bounded-exploitability labels. Supervise the control-relevant
   costate combinations, not line-of-sight direction.
4. Weight action supervision by branch margin so indifferent states do not
   force arbitrary left/right labels.
5. Add explicit false-safe value penalties at independently verified capture
   states and symmetric reflections.
6. Preserve value, gradient reflection, raw-policy reflection, obstacle,
   terminal, monotonicity, HJI, and domain gates.

## Required gates before MAVSIM

- Bounded exploitability/reference evidence for selected training states.
- Held-out value error in metres and false-safe rate.
- Held-out yaw-oracle accuracy and margin-weighted accuracy, reported across
  seeds and for the ensemble.
- Reflection consistency of both value and selected actions.
- Closed-loop frozen-plant rollout stability at dt 0.05 and 0.02 s.
- No validation state leaving the trained velocity domain.

## Journal controller policy

The journal validation uses the raw HJI feedback law only: network value,
automatic value gradient, pointwise Hamiltonian min-max action, and the fixed
physical thruster allocator. It excludes finite-lookahead branch selection,
hysteresis, pursuit guards, yaw-strength layers, and minimum-yaw holds.

Assisted runs already collected are retained only as diagnostic evidence that
identified weak gradients and false-safe states. They cannot support capture
boundaries, HJI-policy performance, or real-world validation claims.

## Sequence

1. Complete MAVSIM/frozen-plant derivative matching.
2. Build immutable verified branch/value dataset.
3. Run a bounded CPU pilot and require all structural/action gates.
4. Launch multi-seed GPU training only after the pilot passes.
5. Repeat at least five identical raw-HJI MAVSIM trials per condition before
   making a capture-boundary claim.
