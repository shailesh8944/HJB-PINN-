# Existing ASV3 analytical validation changes the diagnosis

## Claim

The DeepReach/HJI-VI implementation has already succeeded on the reduced
three-state ASV game.  The seed-0 checkpoint was trained without analytical or
grid labels and was independently compared with the Merz barrier afterward.
This rules out a universal failure of the neural architecture, automatic
differentiation, curriculum, terminal parameterization, or reduced-game
Hamiltonian implementation.

## Evidence

- `asv3_state/BASELINE_VALIDATION_REPORT.md`
- `asv3_state/results/independent_validation_seed0_100k/summary.json`
- `asv3_state/results/exactbc_100k_seed0/manifest.json`
- `asv3_state/asv_problem.py`

Seed-0 independent metrics: analytical mean contour error 0.07136 m,
worst-heading mean 0.16176 m, held-out HJI-VI P95 0.02302, exact terminal error
0, and closed-loop classification accuracy 82.03%.

## Interpretation

The unresolved failure is the 3D-to-9D transition.  ASV3 assumes constant
speed and direct bounded yaw-rate control, has an analytic Hamiltonian, uses
65,000 points per update for 100,000 curriculum updates, and has an independent
barrier.  The 9D game adds surge/sway/yaw-rate states and force/moment controls,
so actions influence separation through several integrations; it uses much
sparser coverage per dimension and has no independently certified value table.
The 9D terminal-copy/weak-heading solution can therefore be low-residual while
being dynamically wrong.

## Uncertainty

This is a method benchmark, not physical validation.  Seed-0 inside-boundary
capture is 70.31%, so even the 3D result is not a safety certificate.  Further
seeds were planned but are not needed to establish that the basic pipeline can
learn a nontrivial reduced barrier.

## Files changed

- `COLLABORATION/TASKS.md` (B4 corrected from open to completed seed-0 audit)
- this append-only handoff

## Recommended next action

Perform a controlled dimension ladder using the ASV3 success as the anchor:
3D direct yaw -> add yaw-rate dynamics -> add surge -> add sway -> replace
direct yaw with force/moment actuation.  Require each added state to preserve
the analytical/reduced slice and closed-loop turn-direction gates before
advancing.
