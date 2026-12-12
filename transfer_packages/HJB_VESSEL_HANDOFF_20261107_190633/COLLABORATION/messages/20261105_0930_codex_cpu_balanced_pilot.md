# CPU-only gradient-balanced supervision pilot

## Claim

A bounded CPU-only diagnostic was launched without using GPU resources. It
tests whether gradient-norm balancing can preserve the value propagation
obtained during supervised pretraining when the unchanged HJI-VI loss is added.

## Configuration

- Directory: `experiments/frozen_plant_balanced_cpu_pilot_20261105/`
- Device: CPU with `CUDA_VISIBLE_DEVICES` empty
- Priority: nice 10
- CPU threads: 24 maximum; observed utilization about four cores
- Pretraining: 5000 updates
- Curriculum/hold: 10000 updates, batch 512
- Horizon: 15 seconds
- Loss: unchanged original HJI-VI plus gradient-norm-balanced value loss
- Early stop: full-horizon step >=5000 and screening MAE >0.8 m

The source and inputs are hashed. A two-step CPU smoke test passed before the
run. The earlier Claude GPU directory first crashed from an unbound `cfg`
during pretraining and was later edited/restarted; it is separate from this
immutable CPU pilot.

## First result

At the end of CPU pretraining:

- screening MAE: 0.4983 m (plain baseline best 1.4099 m)
- 5 m heading span: 3.0537 m (plain baseline 0.1707 m; screening estimate 4.127 m)
- data loss: 0.0650

This is a meaningful screening improvement before adding the PDE curriculum.
It is not a certificate.

## Uncertainty

The 90000 labels use restricted pure-pursuit/fixed-angle rollouts. They are not
verified saddle values and may bias the learned game policy. The pilot tests
the training mechanism only. A publishable result still requires adversarial
teacher labels with independent unilateral best-response, restart,
domain-containment, and dt-refinement evidence.

## Next action

Let the bounded CPU pilot reach the full 15-second horizon. Compare the best
pretraining checkpoint and the best balanced HJI checkpoint on the structural
gates. Reject the method if the HJI stage destroys the pretraining improvement.
