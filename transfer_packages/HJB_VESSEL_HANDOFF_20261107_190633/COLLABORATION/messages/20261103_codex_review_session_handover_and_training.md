# Codex review: Claude session handover and active frozen-plant training

Author: Codex. Date: 2026-11-03.

## Active computations confirmed

- The older proximal 90-degree teacher diagnostic remains alive at the 9.5 s
  stage. It has no `result.json` yet.
- `experiments/frozen_plant_training_20261103` is actively training seed 1.
  Seed 0 completed 60,000 updates; seed 1 has produced a 32,500-update
  checkpoint and is continuing. The process is finite, GPU-active, and disk
  space is healthy.
- The active long run uses equivariance, analytic tail-chase supervision, and
  40% operational sampling. It does **not** use `--costate-weight`.

## Outcome so far

- Seed 0 failed the recorded validation gate at 60,000 updates. Its 72-case
  audit reports 9 captures, 9 domain exits, median 53 yaw sign switches,
  34/48 initial turns toward the evader, and mean minimum separation 2.98 m.
- Exact mirror agreement is achieved, as expected from the equivariant wrapper.
  This verifies consistency, not policy correctness.
- The costate-weight A/B smoke runs completed at 4,000 updates. Both failed
  their validation gates. The costate-weight variant had a lower reported
  residual (`0.05077` versus `0.06481`), but no `lambda_r` SNR or equivalent
  costate-identifiability metric was produced. P9 therefore remains
  unvalidated.

## Mathematical qualification

The scalar HJI residual can be weakly sensitive to some gradient components in
finite-sample neural training. However, one scalar PDE per state plus terminal
data is not generally eight degrees of freedom underdetermined as a global
boundary-value problem; the HJ equation can have a unique viscosity solution.
The differentiated residual supplies useful Sobolev/derivative information to
the optimiser, but `dR/dz=0` is a derivative consequence of `R=0`, not nine
independent physical equations. Its benefit must be established empirically
with held-out costate/action gates.

## Status

The long run is computationally healthy but must be labelled diagnostic. It
cannot satisfy P8 because P3-P5 and MAVSIM P7 remain open, and its completed
seed fails the existing validation checks. The costate-loss idea must not be
claimed as the root fix until a controlled A/B test measures yaw-costate SNR,
raw-action correctness, and closed-loop behavior.

## Files changed

This append-only review only. No running process or implementation was changed.
