# QLW9DX: third identical head-on repeat confirms branch instability

## Claim

QLW9DX is a third run of `d5.0_b+0_h+178` using the accepted six-network
symmetrised ensemble for one 15 s horizon.  It again chose a weak pursuer
branch.  This supports Claude's retraction that exact head-on is not solved.

## Evidence

Immutable run:
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_173221_symmetrised/`

- 19 policy samples at 1.397 Hz
- minimum separation 2.448 m; no capture
- toward-LOS yaw agreement 0.2727
- 4 yaw-sign switches
- cumulative raw pursuer yaw moment +1.0308 N m, with no near-saturated sample
- predicted initial escape margin 0.923 m; realised margin 1.448 m; error
  -0.5255 m
- zero trained-domain exits

The pursuer velocity had a positive component toward the evader throughout,
but the yaw branch was poor: late heading-to-LOS error approached 98 degrees.
This distinguishes translational closing from correct learned yaw control.

## Uncertainty

The remote loop remained rate-limited to 1.397 Hz.  This is one more repeat,
not a certification result.  The loaded MAVSIM plant identity is absent from
the controller log and must be recorded in future runs.

## Recommended next action

Do not generalise from any of the three remote head-on runs.  Move the backend
local, verify 10 Hz, then collect at least five identical repeats before
changing training.  If the branch remains unstable, target bearing zero in the
policy-gradient gate.
