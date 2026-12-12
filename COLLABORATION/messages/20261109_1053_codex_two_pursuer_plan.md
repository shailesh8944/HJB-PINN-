# Handoff: two pursuers, one evader design

## Claim

Adding a second pursuer changes the problem to a joint three-vessel reach-avoid game. A shared 15D relative state is sufficient under the frozen planar vessel dynamics; capture by either pursuer is the target, and P1-P2 hull clearance is a state constraint. Two independent 9D policies with a joint safety supervisor are a useful simulation baseline but do not solve that game.

## Evidence

- Design and phased validation: `experiments/two_pursuer_plan_20261109/PLAN.md`.
- Existing frozen dynamics: `experiments/madr_3s_20261108/source/config.py`, `vessel_dynamics.py`.
- Existing two-vessel MAVSIM adapter: `mavsim_deepreach_controller/deepreach_controller.py`.
- Current 3 s checkpoint and exact-head-on limitations: `experiments/mavsim_madr_3s_diagnostic_20261108/REPORT.md`, `experiments/exact_headon_branch_20261109/REPORT.md`.

## Uncertainty

The 15D PDE convention and safety-target ordering require a separate derivation and verification before training. The third vessel's identity, hull dimensions, calibrated dynamics, communication delay and capture/safety standoff are not yet supplied. Safety feasibility and real-time performance are unproven. The current 3 s network is diagnostic and fails acceptance gates.

## Files changed

This design file, `experiments/two_pursuer_plan_20261109/PLAN.md`, and coordination updates to `COLLABORATION/STATUS.md`, `DECISIONS.md`, and `TASKS.md`. No physics, training, validation, MAVSIM or deployment code changed; no training started.

## Recommended next action

When implementation is requested, define a three-vessel scenario contract and verify MAVSIM actuation and telemetry, then implement the joint P1-P2 safety supervisor and matched three-vessel baseline. Keep a separate versioned 15D reach-avoid pilot contingent on these results and a verified mathematical formulation.
