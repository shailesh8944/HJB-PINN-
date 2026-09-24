# Step 2: balance the residual at the same 0.1 s horizon

## Decision

Average derivative learning improves substantially, but both seeds still fail
the near-collision checks. Each passes 9 of the 11 unchanged checks. Do not
extend the horizon or start a long run. The next bounded comparison should
address coverage of states near the collision boundary.

## Controlled change

Keep `V=ell+t*N`, exact terminal enforcement, both optimizing vessels, and the
same physics. For remaining time s=-t>0, the original residual is

`min(V_t+H, ell-V) = min(V_t+H, s*N)`.

The new residual is `min(V_t+H, N)`, which divides only the obstacle branch by
s. Multiplying that branch by a positive number preserves the VI zero set at
s>0; it changes optimization, not the target positive-time equation. At s=0
this expression is a continuous limiting residual, not the original terminal
VI. N is evaluated directly, avoiding cancellation and division by tiny s.

Only training uses the rescaled residual. Validation still uses the original
physical residual and the same derivative, geometry, and monotonicity checks.
No derivative targets, targeted samples, or new penalties were introduced.

Both seeds use 3,000 updates, batches of 2,048 uniform states, the same 512-wide
three-layer SIREN, learning rate 1e-4, gradient clipping at 1, and the same
curriculum ending at 0.1 s with a final fixed-horizon phase. The initial
checkpoint tensors match Step 1 exactly for both seeds. Seeds, sampling logic,
validation samples, thresholds, update counts, and horizon schedules match.
The comparison took 48.8 s on the GPU. Outputs are in a new directory.

## Before and after

Each entry is seed 0 / seed 1. These are fixed held-out evaluations, not
certified error bounds.

| Metric | Original residual | Time-balanced residual | Required |
|---|---:|---:|---:|
| Initial slope MAE, uniform states [m/s] | 0.1482 / 0.1397 | 0.0205 / 0.0264 | <=0.1 |
| Worst slope error, 16 encounter probes [m/s] | 0.3750 / 0.3264 | 0.4014 / 0.2194 | <=0.2 |
| Worst 1 ms finite-difference slope error [m/s] | 0.3748 / 0.3265 | 0.4011 / 0.2194 | <=0.2 |
| Original VI mean, uniform states | 0.02960 / 0.02895 | 0.01294 / 0.01589 | <=0.05 |
| Original VI mean, head-on slice | 0.02168 / 0.03167 | 0.00792 / 0.01612 | <=0.05 |
| 99th-percentile violation of V<=ell [m] | 0.00976 / 0.01204 | 0.00072 / 0.00154 | <=0.01 |
| 99th-percentile time-monotonicity violation [m] | 0.00489 / 0.00605 | 0.00036 / 0.00077 | <=0.01 |

Terminal values and terminal non-position derivatives remain exact by
construction. Both seeds retain 100% coverage of the tested inner head-on
collision disk at terminal time and at 0.1 s.

Average initial-slope error drops by 86.2% and 81.1%. All crossing, overtaking,
and separating probes now fall within the 0.2 m/s tolerance. The only failing
encounter is head-on at 1.1 m. There, the exact slope is -1.6 m/s but the new
models predict -1.199 / -1.381 m/s. Seed 0 is slightly worse at this point than
before (-1.225), despite its much better average result. This local regression
must not be hidden by the average improvement.

## Rollout remains a failure

From 1.15 m head-on separation, the new models predict initial values
+0.02421 / +0.01056 m. Their learned-policy rollouts collide around 0.093 s.
Both are false-safe predictions for those simulated policies. This does not
prove the true optimal evader cannot avoid collision.

Halving the integration step from 0.001 s to 0.0005 s preserves collision in
both seeds, with recorded minimum-separation differences below 1e-5 m.
The original models' analogous rollout failures therefore have not been
resolved by residual scaling alone.

## What the comparison establishes

The paired experiments support the hypothesis that the original residual's
near-terminal scaling weakens derivative learning. Correcting that scaling
improves the broad held-out metrics. It does not ensure adequate learning of
the small near-collision region under uniform sampling.

The next test should retain the balanced residual and 0.1 s horizon, and
compare uniform sampling with a controlled mixture that includes more states
near the collision boundary. All existing validation checks should remain
unchanged, and additional nearby positions/headings should be held out so we
do not merely fit the 1.1 m probe. This is a proposed next experiment; targeted
sampling has not been introduced in this step.

## Animations and reproduction

The new output folder is `output/exact_boundary_step2_balanced_20260920`.

- `manifest.json` records settings, checks, and every saved checkpoint.
- `visuals/seed0_residual_comparison.gif` and `seed1_residual_comparison.gif`
  compare old/new danger maps at matched updates and horizons.
- `visuals/learning_progress.gif` shows both new seeds through training.
- Each checkpoint has a world/relative-view rollout GIF and initial PNG.
- `visuals/slope_comparison.png` plots head-on slopes across separation;
  the exact slope is -1.6 m/s. Both seeds share the same vertical scale.
- `visuals/slope_comparison.json` and `rollouts.json` retain numerical data.

```sh
../.venv/bin/python -m unittest test_controlled_tests -v
../.venv/bin/python exact_boundary_tests.py --device cuda --residual time_balanced --out output/new_step2
../.venv/bin/python render_short_horizon.py --device cuda --study output/new_step2 --baseline-study output/exact_boundary_step1_20260920
```

The original residual remains the default. The runner still refuses horizons
above 0.1 s and refuses to overwrite existing studies. Nine focused tests pass,
including positive-time residual equivalence, finite terminal limiting behavior,
backpropagation, exact boundary preservation, and the physical time sign.
