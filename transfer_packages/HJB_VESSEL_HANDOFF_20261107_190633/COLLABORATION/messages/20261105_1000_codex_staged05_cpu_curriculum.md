# Explicit 0.5-second CPU curriculum launched

## Prior pilot result

The continuous 15-second CPU curriculum stopped at its full-horizon fail-fast
gate. Supervised pretraining achieved screening MAE 0.4983 m and 5 m heading
span 3.0537 m, but the continuous curriculum degraded these to 0.9671 m and
1.7249 m. This confirms that supervision can propagate heading dependence, but
the HJI curriculum still destroys part of it.

## New controlled run

Directory: `experiments/frozen_plant_staged05_cpu_20261105/`

- Starts from the preserved best supervised-pretraining checkpoint.
- CPU only; CUDA hidden; nice level 10.
- Exact stages 0.5, 1.0, 1.5, ..., 15.0 seconds.
- 1000 updates at every 0.5-second stage.
- A checkpoint and validation record at every stage boundary.
- After reaching 15 seconds at step 30000, holds 15 seconds for another 30000
  updates with learning rate scaled by 0.3.
- Original HJI-VI plus gradient-norm-balanced screening value loss.

The quantized schedule passed a separate smoke test. The live run has completed
the 0.5 s and 1.0 s stages with the expected horizons.

## Limitation

The labels remain restricted-strategy estimates. This is a training-mechanism
diagnostic and cannot certify the boundary or replace verified adversarial
teacher values.
