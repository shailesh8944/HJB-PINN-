# Full-9D DeepReach simulation recovery plan

Status: the matched screens, learning diagnostics, RK4 convergence test, mirrored
policy test, and reflection-symmetric representation screen were completed on
2026-10-29. See
`experiments/deepreach_fullphysics_step34_transfer_20261029/ROOT_CAUSE_AND_RESULTS.md`.

Date: 2026-10-29

## Objective

Recover a non-circular, policy-consistent reachable tube and a physically
credible pursuer/evader simulation while preserving the confirmed full
damping, coupled added mass, and effective-mass Coriolis dynamics. The old
`nocoriolis_recheck/figures/step34` result is used as a training-method
reference, not as a compatible checkpoint.

## Frozen items

- Physics implementation and constants; record SHA256 before every run.
- Nine-state ordering, relative-frame transformation, periodic heading, exact
  terminal boundary, collision radius, thrust limits, and allocation.
- One common validator and one common full-9D simulator for every comparison.
- Evaluation scenarios, random seeds, time integrator, and time steps.
- Existing checkpoints and artifacts remain immutable.

## Stage 1: establish a trustworthy simulator

1. Call the same dynamics and control-allocation functions used by training;
   do not duplicate their equations in the simulator.
2. Evaluate the policy at shrinking remaining time.
3. Wrap heading consistently and convert normalized value gradients back to
   physical coordinates before computing controls.
4. Compare RK4 rollouts at `dt=0.02`, `0.01`, and `0.005 s`. Accept the
   integrator only when minimum separation and final pose converge.
5. Log per step: state, value, all physical derivatives, HJI branch, costate
   control directions, generalized forces, allocated thrusters, saturation,
   separation, and branch switches.
6. Use a deterministic tie rule at exactly symmetric head-on states. Report
   the raw memoryless HJI policy separately from any branch hysteresis used for
   actuator implementation.

## Stage 2: one matched short-horizon training comparison

Start both arms from the preserved accepted 1 s checkpoint
`outputs/deepreach_regime_balanced_confirm_hold_20261015/regime_balanced/step00500.pt`
and retain value scale 25 in both arms. This isolates sampling/supervision
before changing representation.

- **Control arm:** current uniform state/time objective.
- **Step-34-method arm:** same total collocation budget, optimizer, physics,
  architecture and updates, but allocate samples approximately as follows:
  50% uniform, 20% near the capture boundary, 15% encounter replay, 5%
  head-on, and 10% broad relative-heading/near-terminal coverage.

Run only at 1.0--1.5 s first. Use two seeds and enough updates to reach a
stable held checkpoint. Do not advance the horizon during this comparison.

Do not add rollout labels in this first comparison. They would confound the
effect of collocation coverage. If the focused arm improves independently,
rollout-labelled boundary sharpening becomes a separate second experiment.

## Stage 3: acceptance checks at the fixed horizon

The candidate must pass all existing value/PDE checks and the following
policy checks:

1. Physical-coordinate gradient error and scale for every state coordinate.
2. Adam update size by layer, including stored first and second moments.
3. HJI residual split by time interval, encounter type, and active VI branch.
4. Port/starboard paired-state value, gradient, and control comparison. If the
   confirmed fitted dynamics themselves are asymmetric, compare against the
   symmetry predicted by those equations rather than imposing false symmetry.
5. Control-sign checks for head-on, oblique, crossing, and overtaking states.
6. Closed-loop rollouts for mirrored offsets `Y=+0.05 m` and `Y=-0.05 m`, plus
   the exact `Y=0` tie case.
7. Predicted `V<=0` classification versus realized capture over a fixed grid,
   with false-safe and false-danger rates reported separately.
8. Branch-switch count and minimum dwell time. Persistent high-frequency yaw
   switching is a failure even when the scalar HJI residual passes.

## Stage 4: representation comparison only if needed

If focused sampling improves the contour but derivative/control conditioning
remains poor, repeat the fixed-horizon comparison with value scale 1 versus
25, holding every other item fixed. Select the scale using physical gradient,
Adam-update, control-sign, and rollout metrics rather than training loss alone.

## Stage 5: horizon progression

Advance through 0.5 s increments only after both seeds pass the fixed checks.
At each horizon:

- retain a uniform component for global coverage;
- validate on untouched random seeds;
- render heading slices on a domain large enough that the zero contour closes;
- run the fixed scenario matrix and mirrored tests;
- preserve arrival and held checkpoints;
- stop progression on numerical failure, false-safe regression, incorrect
  policy signs, or unstable branch switching.

At 10 s, run the final checkpoint in the unchanged simulator with multiple
integration steps and fresh initial conditions. A visually plausible contour
alone is insufficient; the value classification, feedback controls, and
realized trajectories must agree.

## Immediate decision criterion

The first 1.0--1.5 s comparison decides whether the successful step-34
training distribution transfers to the confirmed full physics. A clear win
requires a more extended capture contour, lower policy-sign error, fewer
unjustified branch switches, and improved closed-loop capture agreement
without degrading the unchanged uniform validation metrics.
