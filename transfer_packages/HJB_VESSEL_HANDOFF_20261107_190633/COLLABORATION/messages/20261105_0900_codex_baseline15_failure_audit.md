# 15-second baseline failure audit

## Claim

The 15-second plain DeepReach run completed but failed both its screening value
targets and independent structural gates. It is a diagnostic baseline, not an
accepted checkpoint.

## Evidence

See `experiments/frozen_plant_baseline15_20261104/AUDIT.md` and the immutable
`training.log`/`run/manifest.json` in that directory.

The best screening error was 1.4099 m and best full-horizon heading span was
0.1707 m versus a 4.127 m restricted-strategy estimate. At step 60000 the
uniform residual passed while head-on/oblique residual, obstacle,
monotonicity, and disk false-safe checks failed.

## Correction

The reference JSON is not ground truth. It explicitly uses restricted
pure-pursuit and fixed-angle strategies. Use it for screening only. The run's
chief methodological finding is that uniform plain VI training remains near
`V=ell`; a longer horizon did not fix value propagation.

## Recommended action

Do not repeat the same recipe at a longer horizon. Build bounded adversarial
reference values and evaluate a min-max MPC-guided value loss as a single B3
ablation while retaining the unchanged HJI-VI and frozen physics.
