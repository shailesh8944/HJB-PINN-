# Warm-start continuation-region PDE correction — 16 October 2026

## Authorized scope

Test one correction against an unchanged control, starting from the preserved
1.5-second checkpoint which fails only uniform HJI on the original validation
seed. The exact-initial-slope architecture from the previous experiment is not
used. No restart from random weights, physics change, larger domain, targeted
sampling, threshold change or horizon promotion is part of this screen.

Source:
`outputs/hji_9d_deepreach_smooth_aux_1p5_recovery_seed0_20261016/run/seed0_01.5s_slope_structured_02500.pt`.
SHA256: `af4445b6be166ece2ca939d58ae289bfbf6198acd5df62fa1b2569fbfd35b6dd`.

The full damping, coupled mass and effective-mass Coriolis are preserved in
`train_overnight.py`, SHA256
`1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c`.
The physical domain-validity question documented in
`DEEPREACH_FIRST_ORDER_EXPERIMENT_20261016.md` remains unresolved; this test
addresses local optimization and does not resolve domain closure.

## Starting evidence

Original validation: uniform VI .0537302 (limit .05); head-on .0411692,
oblique .0322272, obstacle p99 .00123964, monotonicity p99 .00413929; every
other original check passes.

Fresh seeds 948201, 948202, 948203 yield uniform VI .0498910, .0545588,
.0554365. The first passes all checks, the others fail only uniform VI.
The source is not accepted on the strength of one favorable sample.

On 65,536 newly drawn uniform diagnostic points, uniform VI is .0531316.
The successive .3-second time bins through 1.5 s give mean VI .0247103,
.0453126, .0519708, .0615591, .0825999. Later times remain harder.

Define `a=V_tau-H` and `b=V-ell`. The original loss is `abs(max(a,b))`.
For 5.505% of the fresh uniform sample, `b < -.05` and `a < b`: the model
predicts clear continuation but its larger negative PDE error is hidden by
the maximum. Their mean absolute PDE error is .422050 versus reported VI
.144448. This is a finite-error optimization issue, not an algebraic error
in the viscosity VI. At true contact `b=0`, negative `a` is valid and must
not be indiscriminately penalized.

## One experimental correction

Freeze the **starting** checkpoint as reference R, including its parameters:

```
m(z,tau) = 1[ R(z,tau) - ell(z) < -0.05 ]
L_aux = mean_over_all_uniform_points( m * abs(V_tau - H) )
L_trial = L_original + 0.05 * L_aux
```

The reference mask is independent of the trainable network and stays frozen.
It is recomputed for each new uniform batch, not stored as a targeted dataset.
The average is over all sampled points, not a resampled or renormalized subset.
Source-time points have reference gap zero and receive no auxiliary penalty.
The current model cannot directly change which reference states are selected.

The reference's continuation estimate is **not certified**. It could mislabel
the true contact region. This risk is explicitly monitored by measuring how
often current predictions reach contact inside the fixed mask, together with
every unchanged original validation check. No claim of a new correct HJI
formulation is made. This is an experimental objective with uniform draws,
not the unchanged published uniform-mean baseline.

The weight is selected once using two diagnostic training batches, never from
validation results: the smaller of .05 and the weight giving 10% of the
uniform-VI gradient norm on either batch. The cap .05 is selected. The actual
weighted auxiliary norm is approximately 1.36–1.45% of the uniform-VI norm
on those batches. Auxiliary versus uniform-VI gradient cosines are -.242 and
-.167, so improvement is not assured; a matched trial is necessary. Weight,
margin and every other setting remain fixed during the trial.

## Matched protocol and implementation verification

Both arms restore identical model parameters, saved Adam moments, and saved
CUDA RNG state. The control keeps the old objective. The trial adds only the
term above. Both run 500 updates, each with 131,072 uniform state/time samples,
2,000 uniform-state source-time points, learning rate 5e-6, periodic heading,
20-second network time normalization, structure weight .1, slope weight .5,
worst-5% tails, structure/slope Huber beta .01/.05, and the existing .5
slow-yaw VI weight below .25 rad/s for both vessels.

An implementation test verifies that the auxiliary supplies the missing PDE
gradient, gives zero loss/gradient at reference contact, has no gradient through
the frozen mask, and handles an empty mask. A direct comparison verifies the
control loss and every parameter gradient are bitwise identical to the original
trainer. During development that comparison caught a harmless but unwanted
backpropagation accumulation-order difference from sharing an intermediate;
the original graph construction was restored before launching the trial.

Checkpoints and original validation are saved every 100 updates. At 500 both
arms receive fresh validation seeds 948201–948203 in addition to 81091. Any
earlier original-seed pass also receives those fresh evaluations. Both arms
retain equal update budgets; a single intermediate pass does not advance a
horizon. The complete manifest records all results, including regressions.

Service: `hji9d-deepreach-continuation-aux-screen.service`.
Artifacts: `outputs/deepreach_continuation_aux_matched_20261016/`.
The service runs from the saved source snapshot. Launch arguments, all source
hashes, reference checkpoint hash, test results and calibration are preserved.
Every checkpoint is saved in a new directory. Production training scripts and
the validator are not edited for this experiment.

## Completed results and decision

Both arms completed 500 updates and exited normally. The final RNG states
match. The control reproduces the historical 3,000-update recovery checkpoint
**bitwise**, with maximum state-dictionary difference zero. This provides a
strong replay check for the unchanged arm.

Original-seed endpoint metrics:

| Metric | Unchanged control | PDE correction | Limit |
|---|---:|---:|---:|
| Uniform VI | .0525528 | .0518617 | .05 |
| Head-on VI | .0406528 | .0415673 | .05 |
| Oblique VI | .0307631 | .0330100 | .05 |
| Obstacle violation p99 | .0118400 | .0169144 | .01 |
| Monotonic violation p99 | .0086841 | .0115330 | .01 |

The correction fails uniform VI, obstacle, and monotonicity on the original
seed. All other checks pass, including both terminal and horizon collision
disk checks, initial slopes, periodicity, value floor and domain edge.
The control fails uniform VI and obstacle on the original seed.

Fresh validation:

| Seed | Control uniform VI | Corrected uniform VI | Corrected failed checks |
|---|---:|---:|---|
| 948201 | .0488916 | .0484320 | Obstacle, monotonicity |
| 948202 | .0536750 | .0529131 | Uniform VI, obstacle, monotonicity |
| 948203 | .0549087 | .0542432 | Uniform VI, obstacle, monotonicity |

On every fresh seed the correction slightly reduces uniform VI while increasing
head-on and oblique error (both remain below their limits), obstacle violation
and monotonicity violation. The corrected obstacle p99 is .01572–.01633 and
monotonicity p99 .01212–.01262 on those seeds, so the regression is repeatable.
No intermediate original-seed checkpoint passed every check in either arm.

An independent 65,536-point paired uniform diagnostic (seed 948301) gives:

| Quantity | Control | Correction |
|---|---:|---:|
| Uniform VI | .0523356 | .0515590 |
| PDE L1 in frozen continuation estimate | .145381 | .138359 |
| Hidden PDE fraction | 5.5237% | 5.1102% |
| Mean hidden PDE magnitude | .408864 | .388451 |
| Late-time VI, 1.2–1.5 s | .0797880 | .0783701 |

The paired mean uniform difference is -.00077661, with sampling standard
error .00008489. This is sampling uncertainty for these two fixed models, not
uncertainty across training seeds. Neither model reaches current contact inside
the frozen reference mask in this diagnostic. The mask did not visibly fail
that particular check, yet global obstacle violations still worsened.

The intervention therefore has its intended local effect, but its approximately
1.3% original-seed uniform-VI reduction does not justify the structural
regressions. It is **not selected as a replacement and is not promoted**.
The earlier 2,500-update source checkpoint remains preserved as the working
reference. Its original checks fail only uniform HJI. No next-horizon run or
automatic budget extension has been launched.

Interpretation: hidden negative PDE errors are a real optimization weakness,
but they are not the sole obstacle to passing. Minimizing an added weighted
term can improve residual fit while degrading required inequalities elsewhere.
This trial does not justify changing physics or validation limits. A next
bounded comparison can isolate a smaller optimization step size with the
original objective, to test whether the observed checkpoint-to-checkpoint
structural fluctuations can be reduced. That experiment has not been run.

Full endpoint metrics and paired diagnostics: `comparison.json` in the
artifact directory. Plot: `validation_comparison.png`. The additional
`loss_description.json` clarifies that the inherited configuration's loss
text describes the baseline portion; explicit continuation fields and the
source snapshot specify the added term. It records no change to the run.
