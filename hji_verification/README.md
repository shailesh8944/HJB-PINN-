# KCS verification of the current ASV HJI PINN

`DEEPREACH_VERIFICATION_AUDIT.md` records how the original DeepReach paper
validated its 3D, 6D, 9D, and 10D neural solutions and defines the corresponding
checks for the five-state KCS experiment.

This folder contains one experiment. It uses the current ASV exact-boundary and
encounter-replay training method on the three-state normalized KCS game, then
compares the learned zero level set with the published Merz analytical barrier.

## What is identical to the current ASV method

- 3 hidden layer, 512 unit SIREN with `w0=30`
- exact terminal form `V(z,t)=ell(z)+t*N(z,t)`
- HJI variational inequality loss and time-balanced terminal branch
- 25% near-boundary, 25% replay, 10% head-on, 40% uniform sampling
- 50% horizon curriculum followed by full-horizon training
- Adam at `1e-4`, reduced to `3e-5` in the hold phase
- upper 5% obstacle and time-monotonicity penalties, weight `0.5`
- gradient norm clipping at `1`

Only the state dimension, dynamics, bounds, collision radius, and encounter
samples are changed for KCS. No grid solution or analytical value is used in
training. The analytical barrier is loaded only by `evaluate.py`.

## Run

```bash
../.kcs-verification-venv/bin/python train.py --out results/current_asv_method
../.kcs-verification-venv/bin/python evaluate.py results/current_asv_method/seed0_step100000.pt
```

Use `--steps 2 --batch 32 --checkpoint-every 2 --seeds 0` for a wiring check.

## Tuned result

The parameter screen found that the original encounter mixture did not sample
enough of the relative-heading domain. The selected setting adds 35% full
orientation samples, reaches the full horizon after 30% of training, and stops
at 25,000 steps. All other architecture and loss settings remain unchanged.

```bash
../.kcs-verification-venv/bin/python train.py \
  --out results/tuned_25k --steps 25000 --batch 2048 \
  --checkpoint-every 25000 --seeds 0 1 --device cuda \
  --orientation-fraction .35 --curriculum-fraction .30
```

The two-seed mean contour errors are 0.258 R and 0.274 R, versus 0.490 R and
0.473 R for the original settings. Extending the tuned run to 100,000 steps
increased the errors to 0.347 R and 0.329 R. For this benchmark, the analytical
comparison therefore acts as an early-stopping validation metric, not a
training label.

## Paper-faithful DeepReach reference

`train_deepreach.py` is kept separate from the ASV-derived trainer. It uses the
bundled DeepReach Air3D defaults: 65,000 uniform collocation points, 1,000
source-time points, four 512-unit sine hidden layers, raw normalized state
coordinates, exact value scaling by 25, the original max-form BRT residual,
and Adam at `2e-5`. The spatial box is enlarged so the analytical barrier is
well inside the artificial boundaries.

```bash
../.kcs-verification-venv/bin/python train_deepreach.py \
  --out results/deepreach_reference --device cuda
```

An accelerated 2,000-step reference check reached a mean symmetric analytical
contour error of `0.108 R` and a mean symmetric 95th-percentile error of
`0.300 R`. This is substantially better than the tuned ASV-derived errors of
`0.258 R` and `0.274 R`. Its checkpoint and plots are under
`results/deepreach_reference_2k/`. The complete 100,000-step paper schedule
writes only ten checkpoints under `results/deepreach_reference/`.

The completed 100,000-step run at horizon `2.5` achieved mean symmetric
contour error `0.0198 R`, worst-slice mean error `0.0302 R`, and mean symmetric
95th-percentile error `0.0528 R`. Final plots and metrics are in
`results/deepreach_reference/final_comparison/`.
