# A2D4PB head-on assisted diagnostic

## Claim

The exact 4 m head-on case remains a false-safe failure for the accepted
ensemble in MAVSIM. The evader yaw hold produces a turn, but capture still
occurs. At the symmetry set, the hold also amplifies very small selected yaw
moments, so this assisted run cannot establish that the raw learned policy has
selected a robust branch.

## Evidence

- Artifact:
  `mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_230237_symmetrised/`
- Detected geometry: 4.00 m, zero bearing, relative heading +180 degrees.
- 15 policy samples at 1.09 Hz; all samples remained in the trained domain.
- Minimum separation 0.175 m; capture threshold margin -0.825 m.
- Initial value predicted +0.480 m, giving a +1.305 m false-safe error.
- Pursuer heading change +11.63 degrees; evader heading change +29.33 degrees.
- Evader hold active 12/15; pursuer and evader branch selectors active 7/15
  and 9/15 respectively.
- Early raw evader moments were approximately zero while the assisted applied
  moment was 0.50 N m. This is explicit controller assistance at symmetry.

## Uncertainty

One run at 1.09 Hz is not a statistical boundary result. Exact head-on admits
left/right symmetry, so turn sign alone is not an error. The important failure
is weak/late escape and the 1.305 m false-safe value error.

## Files changed

- this append-only handoff only

## Recommended next action

Include exact and near-head-on low-speed states in the verified training audit,
with reflection-paired value/action evidence and branch-margin weighting. Do
not use the assisted 0.50 N m command as a teacher label. Evaluate a deadband
for the deployment yaw hold so numerical near-zero commands are not promoted
to full authority.
