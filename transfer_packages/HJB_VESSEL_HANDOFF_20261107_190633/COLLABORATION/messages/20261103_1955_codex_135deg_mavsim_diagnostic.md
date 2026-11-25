# 135-degree MAVSIM costate-policy diagnostic

## Claim

Controller code `4EVZE4` completed the intended 4 m, 135-degree relative-heading
diagnostic (`d4.0_b+0_h+135`) with the symmetrised seed-0 costate checkpoint.
It is a functional diagnostic, not boundary validation.

## Evidence

- Immutable artifacts:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_185009_symmetrised/`
- Range: 4.000 m initially, 1.389 m minimum at 9.4 s, 1.421 m final.
- Capture threshold: 1.0 m; therefore no capture in 10 s.
- Closing fraction: 95.5%; pursuer velocity projected toward the evader was
  positive for all measured intervals.
- The raw pursuer yaw moment stayed on one positive branch (zero sign switches),
  and the pursuer subsequently turned toward the moving line of sight.
- All 23 policy samples were inside the trained state domain. There were no RPM
  saturation events, pursuit-guard interventions, or horizon extensions.
- Initial network value was 2.712 m while the realized minimum clearance margin
  was 0.389 m, a +2.323 m error under this rollout.

## Uncertainty

One opponent-policy rollout cannot establish the differential-game boundary.
The log still does not identify the loaded MAVSIM plant, and known added-mass
and buoyancy mismatches remain. The checkpoint also fails the formal structural
validation gates. The result supports correct yaw-branch behavior for this one
case, while exposing poor value-margin calibration.

## Files changed

- `COLLABORATION/TASKS.md`
- This append-only handoff.

## Recommended next action

Repeat the same 135-degree geometry at separations bracketing the predicted
boundary, with fresh session codes, then run the reflected 225-degree case.
Use outcome brackets rather than this single trajectory to assess boundary
location and reflection consistency.
