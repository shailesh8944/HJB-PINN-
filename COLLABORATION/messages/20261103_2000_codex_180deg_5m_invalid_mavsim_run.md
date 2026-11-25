# 5 m / 180-degree MAVSIM run is invalid

## Claim

Controller code `3KFBMT` detected the requested geometry
`d5.0_b+0_h+180`, but the rollout is invalid for evaluating DeepReach because
the simulator state did not respond to nonzero commands.

## Evidence

- Immutable artifacts:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_185252_symmetrised/`
- Over the complete recorded run, pursuer position, yaw, and all three planar
  velocities remained exactly zero.
- Evader position stayed at 5 m and its velocities remained at numerical noise
  (~1e-30).
- During the same interval, controller commands were enabled, commanded thrust
  reached 16.41 N, requested RPM reached 2,004 for the pursuer and 2,070 for
  the evader, and raw pursuer yaw moment reached 0.552 N m.
- Thus the constant 5 m range is not a policy outcome. It indicates a paused
  dynamics process, disabled command application, or equivalent MAVSIM state.

## Uncertainty

The controller API exposes requested RPM, not independent measured shaft RPM,
so the log cannot distinguish a paused simulator from a command-routing fault.

## Files changed

- `COLLABORATION/TASKS.md`
- This append-only handoff.

## Recommended next action

Reset MAVSIM, confirm the simulation clock and vessel motion are active in the
browser, enable external controllers, start a fresh session, and repeat the
same 5 m / 180-degree geometry with a new controller code. Reject the repeat
immediately if position/velocity remains unchanged after commands begin.
