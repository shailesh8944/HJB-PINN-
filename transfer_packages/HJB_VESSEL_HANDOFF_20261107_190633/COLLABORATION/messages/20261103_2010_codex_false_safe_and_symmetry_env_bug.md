# Head-on false-safe and missing symmetry environment forwarding

## Claim

The valid `L5D9TX` 5 m / 180-degree run captured at 0.400 m despite an initial
predicted margin of +3.626 m. During investigation, Codex found that
`run_scenario.sh` set `DEEPREACH_SYMMETRISE=1` for `start_deepreach.sh`, but
`start_deepreach.sh` did not forward that variable into the Docker container.
Consequently all new runs labelled `symmetrised` were actually plain-policy
runs.

## Evidence

- Head-on run:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261103_185517_symmetrised/`
- Range crossed the 1.0 m capture threshold and reached 0.400 m.
- All states stayed inside the trained domain; no guard, saturation, or horizon
  extension occurred.
- Initial value +3.626 m versus realized clearance margin -0.600 m gives a
  +4.226 m false-safe error.
- The observed initial yaw moment was +0.527 N m. Direct local evaluation of
  the genuinely symmetrised policy at the exact head-on state gives yaw moment
  approximately 4e-16 N m. This discrepancy led to the launcher audit.
- Before the fix, `start_deepreach.sh` had no Docker `-e
  DEEPREACH_SYMMETRISE=...` argument.

## Files changed

- `mavsim_deepreach_controller/start_deepreach.sh` now forwards
  `DEEPREACH_SYMMETRISE` and removes a duplicate model-path environment line.
- `COLLABORATION/TASKS.md`
- This append-only handoff.

## Uncertainty

The false-safe is confirmed for the plain costate policy. It is not yet known
whether exact reflection symmetrisation changes the head-on outcome. The saved
directory name and `run_meta.json` mode for the four recent runs reflect the
requested mode rather than the mode that actually reached Docker; interpret
them using this correction.

## Recommended next action

Reset MAVSIM and repeat 5 m / 180 degrees using a new controller code. Confirm
the first genuinely symmetrised head-on yaw moment is approximately zero before
using the rollout for policy assessment.
