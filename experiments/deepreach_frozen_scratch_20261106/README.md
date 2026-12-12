# Frozen-plant DeepReach training from scratch

This is the clean training root for the next 15-second 9D experiment. It does
not load an older checkpoint. It preserves the frozen symmetric no-Coriolis
plant and incorporates the lessons from the completed ladder and MAVSIM audits.

## Scientific status

The source and launch configuration are ready. Production training is gated on
`data/verified_teacher_15s.npz` and its independent verification record. The
existing 144 difficult states are audit targets, not labels. MAVSIM outcomes,
LOS steering, pursuit guards, branch selectors, yaw-strength layers and yaw
holds are prohibited as teacher ground truth.

## Flow

1. `python3 preflight.py` verifies the immutable source and reports the teacher
   gate.
2. An independent finite-horizon solver writes the verified teacher dataset.
3. `python3 preflight.py --require-teacher` checks exploitability, reflection,
   time-step, multi-start and domain evidence.
4. `./launch.sh` starts three fresh seeds on CUDA.
5. Training performs supervised pretraining, then a 0.5-second horizon ladder
   to 15 seconds, followed by a full-horizon hold.
6. Checkpoints are evaluated for value error and raw policy quality. No
   checkpoint is accepted from HJI loss alone.
7. Passing seeds are independently audited before ensemble export or MAVSIM.

## Important files

- `source/`: immutable dynamics, HJI-VI equation and neural representation.
- `experiment.json`: frozen methodology and pass/fail gates.
- `preflight.py`: source, physics and teacher-data gate.
- `launch.sh`: the only production launch entry point.
- `data/audit_targets.json`: copied difficult-state manifest; never labels.
- `runs/`: created only after the teacher gate passes.

## Training choices learned from earlier work

- Fresh weights and fresh Adam optimisers for all seeds.
- Three seeds; single-seed conclusions are prohibited.
- Exact terminal condition and exact reflection wrapper.
- Verified value supervision leads the PDE term by one decade.
- 0.5-second discrete horizon rungs rather than a continuous 0-to-15 ramp.
- Full-heading, near-boundary, encounter and uniform state sampling.
- Region-weighted PDE residual near the symmetry set and in the far field.
- No analytic tail-chase penalty and no differentiated-costate penalty.
- No rollout capture labels and no controller-assistance labels.

This experiment remains **prepared, not certified**, until the teacher gate and
the final independent audit pass.

The current system `python3` does not contain PyTorch. Use the CUDA-enabled
Python environment selected for training; `preflight.py --require-teacher`
also refuses launch unless that environment reports an available CUDA device.
