# Three-pursuer plan after owner speed-regime correction

## Claim

The owner's concern is valid for the *existing implementation*: it assumes/clips to evader faster than pursuers. The Apollonius equal-arrival locus itself does not require that ordering. Use the sign of a travel-time difference for all positive-speed regimes; near equal speed the boundary is a line and circle center/radius formulas are ill-conditioned. Geometry should guide sample selection and baseline control; game-aligned training targets require joint pursuer response versus one evader, with collision constraints and independent response audits.

## Evidence

- Full design: `experiments/three_pursuer_plan_20261115/PLAN.md`.
- Existing implementation: `/mnt/newvolume/apollonius-nmpc-fleet/ros2_ws/mpc_apolonius/pe_game_geometry.py` (`get_lambda`, `apollonius_circle`) and `fleet_simulation.py` (`safe_theta`).
- Faster-pursuer simple-motion primary source: https://arxiv.org/abs/2111.09205 .

## Uncertainty

No dynamics mapping or new game labels were generated. The finite-horizon constrained HJI formulation, event order, radii, speed interpretation, and acceptance tolerances must be frozen before implementation. A goal-reaching evader would require a separately specified game.

## Files changed

New design plan, this handoff, appended proposal in `COLLABORATION/DECISIONS.md`, and completed-task entry in `COLLABORATION/TASKS.md`. No code or saved runs changed.

## Recommended next action

Review the objective and event definitions in the plan, then implement and test the speed-regime-independent geometry in an isolated version before generating a bounded diagnostic dataset. Keep P8 production training blocked.
