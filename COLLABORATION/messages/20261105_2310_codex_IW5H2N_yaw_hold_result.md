# IW5H2N evader yaw-hold result

## Claim

The sign-preserving 0.50 N m evader yaw hold reduced the observed mid-turn
command collapse in the repeated -145 degree, 4 m scenario. It produced a
stronger evader turn and larger minimum separation, but did not prevent
capture. The remaining failure is therefore not solved at the controller
layer and remains a value/model/training issue.

## Evidence

- New run `IW5H2N`:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_225801_symmetrised/`
- Historical matched run `DJEGDI`:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_224515_symmetrised/`
- New run: 15 policy samples, 1.09 Hz effective rate, hold active 6/15,
  evader branch selector active 6/15, evader heading change +69.653 degrees,
  pursuer heading change -62.848 degrees, minimum separation 0.402 m.
- Historical run: evader heading change +55.937 degrees, pursuer heading
  change -62.272 degrees, minimum separation 0.286 m.
- New initial network value predicted +0.952 m escape margin; realized margin
  was -0.598 m, a +1.550 m false-safe error.

## Uncertainty

This is one assisted diagnostic repeat at an effective 1.09 Hz. It does not
establish a statistical capture boundary and it is not raw-policy validation.

## Files changed

- `COLLABORATION/TASKS.md`
- this append-only handoff

## Recommended next action

Preserve this state family as false-safe audit evidence. Correct it through
verified value/action supervision and plant matching, while retaining the yaw
hold only as a separately labelled deployment option. Repeat the final trained
policy at least five times per condition.
