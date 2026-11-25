# New-chat handoff: Sookshma 9D DeepReach pursuit-evasion project

Date: 2026-11-06  
Project root: `/mnt/newvolume/HJB-PINN1`

## 1. Project objective

The project seeks a mathematically defensible 9D Hamilton-Jacobi-Isaacs
reachability value function for two Sookshma surface vessels:

- one pursuer, which minimises separation/capture value;
- one evader, which maximises it;
- a one-metre capture radius;
- thrust and yaw-moment controls generated through two thrusters;
- eventual validation first in MAVSIM and then with two physical vessels.

The desired publication claim is stronger than visually plausible trajectories:
the HJI-VI value, capture boundary and raw gradient-derived controls must be
verified independently. Controller assistance must be reported separately.

## 2. State and mathematical formulation

The relative state is

`z = [X, Y, psi_rel, u_e, v_e, u_p, v_p, r_e, r_p]`.

`X,Y` are the evader position in the pursuer body frame. The terminal function
is

`ell(z) = sqrt(X^2 + Y^2) - 1`.

The variational inequality is

`min(V_t + H, ell - V) = 0`, with `V(z,0) = ell(z)`.

The pursuer minimises the Hamiltonian and the evader maximises it. This
formulation was checked against the DeepReach convention and is not considered
the source of the observed failures.

## 3. Frozen vessel dynamics

The agreed plant is the symmetric, no-separate-Coriolis model:

- the identified 34-term polynomial hydrodynamic damping is retained;
- `Dy_u_absv = 0` and `Dn_u_absr = 0` remove the two parity-breaking terms;
- no separate `C(nu)nu` term is applied because the identified velocity
  polynomial already contains those couplings and a separate term would
  double-count them;
- the coupled sway-yaw added-mass block is retained;
- vessel mass is 20 kg;
- the terminal capture radius is 1 m.

Authoritative retained source:

- `physics_snapshots/frozen_nocoriolis_symmetric/`
- `experiments/frozen_plant_ladder_20261105/source_snapshot/`

The NumPy/PyTorch implementations previously agreed to approximately
`1.066e-14`. MAVSIM plant matching still requires care because its native
configuration can derive added mass from geometry unless explicitly set.

## 4. Why earlier DeepReach runs failed

Several long runs achieved small residuals while learning approximately the
terminal geometry `V = ell`. This is a degenerate but numerically attractive
solution at achievable residual accuracy.

The clearest historical failure was the plain 15-second baseline:

- mean screening error about 1.41 m;
- 5 m heading span about 0.17 m instead of the restricted-strategy estimate
  of about 4.13 m;
- head-on and oblique HJI checks failed;
- collision-disk false-safe checks failed.

The analytic tail-chase supervision was harmful because tail chase is also
consistent with the degenerate terminal geometry. Gradient-norm balancing did
not solve the problem. A low HJI residual alone therefore cannot select a
checkpoint.

## 5. Accepted historical six-network ensemble

The best retained historical result is the 15-second six-network value
ensemble in:

`experiments/frozen_plant_ladder_20261105/`

It combines:

- three `run_r1b` seeds;
- three `run_r1d` seeds;
- each selected from `best_by_policy.pt`;
- scalar values are averaged and the gradient of the average is used.

Screening results reported for this ensemble:

- mean value error about 0.253 m;
- 5 m heading span about 4.396 m;
- raw turn-direction score about 91.5%, CI approximately [88.6, 93.7].

These results are useful but not a proof because the labels and screening
reference share a restricted-strategy teacher family. Seed variance was about
16 percentage points, so single-seed conclusions are prohibited.

Retained checkpoints:

- `run_r1b/seed{0,1,2}_exact_boundary/best_by_policy.pt`
- `run_r1d/seed{0,1,2}_exact_boundary/best_by_policy.pt`

Retained MAVSIM exports:

- `mavsim_deepreach_controller/model_ens_r1b_s{0,1,2}.npz`
- `mavsim_deepreach_controller/model_ens_r1d_s{0,1,2}.npz`

## 6. Boundary and policy findings

The original eight-heading contours showed strong heading dependence but also
poor geometry, clipped contours and occasional islands. Required honest figure
improvements were identified:

- finer unsmoothed spatial grids;
- windows larger than +/-6 m;
- network and rollout contours together;
- explicit false-safe and false-danger regions;
- domain-exit markings;
- topology/island checks;
- comparisons at integration steps 0.05 s and 0.02 s.

The scalar value and the policy gradient must be evaluated separately. A seed
can have a good value error and a poor action direction.

Exact head-on is especially difficult because it lies on a symmetry set. The
optimal left/right branch can be weak or numerically ambiguous there. Repeated
MAVSIM trials of the same geometry produced different yaw branches. One run is
therefore not evidence.

## 7. Independent teacher-solver work

Multiple characteristic/costate and continuation pilots were attempted for a
90-degree scenario. Candidates with small local gradient residuals still had
large unilateral best-response improvements. One candidate had exploitability
about 3.61; a later refinement reduced it to about 0.412 but still failed the
required 0.05 threshold.

The important conclusion is that a locally stationary trajectory is not
automatically a saddle solution. Teacher labels require independent pursuer
and evader best-response audits, multi-start agreement, reflection checks,
time-step refinement and trained-domain containment.

The old 90-degree teacher monitor/training was later stopped. No failed teacher
candidate should be used as ground truth.

## 8. Reduced benchmark

The independent Merz-style reduced benchmark is retained in `asv3_state/`.
For seed 0 it reported approximately:

- mean 23-heading contour error 0.07136 m;
- worst-heading mean error 0.16176 m;
- held-out HJI-VI P95 0.02302;
- exact terminal error zero;
- rollout classification about 82.03%.

This supports the numerical pipeline on a reduced constant-speed/direct-yaw
game. It does not certify the full thrust-controlled 9D ASV value function.

## 9. MAVSIM setup and controller work

MAVSIM documentation and the two-vessel configuration were inspected. The
thruster performance spreadsheet for the T200 at 16 V was used to configure
RPM/thrust limits and thrust coefficients. Hydrodynamic coefficients initially
caused a non-dissipative warning and numerical divergence because MAVSIM adds
each coefficient term directly; damping coefficients must remove energy under
that convention.

Waypoint tracking for both vessels was implemented and exercised. External
controller communication worked, but the hosted MAVSIM command loop was only
about 1-1.4 Hz despite a requested 10 Hz. The cause was blocking HTTPS/WAN
dispatch. Client pooling helped slightly; the proper fix is running the MAVSIM
backend and simulation task locally.

The raw DeepReach interface is:

`mavsim_deepreach_controller/deepreach_policy.py`

The controller wrapper is:

`mavsim_deepreach_controller/deepreach_controller.py`

Optional diagnostic layers were implemented and are disabled by default:

- finite-lookahead pursuer branch selector;
- branch hysteresis;
- sign-preserving pursuer yaw-strength layer;
- evader danger-yaw assist;
- evader yaw hold.

These sometimes improved capture/turning behaviour but are controller
assistance, not raw HJI validation. Their outputs and MAVSIM outcomes are
prohibited as teacher labels.

Experiment logs intended for publication are retained under:

`mavsim_deepreach_controller/journal_results/`

## 10. False-safe repair target set

The current repair work is:

`experiments/false_safe_repair_pilot_20261106/`

It contains 144 reflection-closed difficult states around observed 4 m head-on
and oblique failures. The ensemble predicts escape for all of them, including
cases that captured in MAVSIM. These states are audit/solver targets only.
Their teacher fields are deliberately empty.

The next missing scientific component is an independent finite-horizon game
solver that can turn only verified states into value/costate supervision.

## 11. Fresh from-scratch training folder

A clean new experiment has been prepared at:

`experiments/deepreach_frozen_scratch_20261106/`

Key files:

- `README.md`: workflow and scientific rules;
- `experiment.json`: frozen configuration and prespecified acceptance gates;
- `preflight.py`: fail-closed source, CUDA and teacher-data checks;
- `launch.sh`: single production launch entry;
- `source/`: immutable dynamics, HJI-VI, SIREN and trainer;
- `data/audit_targets.json`: the 144 difficult states, explicitly not labels;
- `runs/`: empty, confirming no old weights were reused.

Planned training configuration:

- fresh weights and fresh Adam optimiser;
- three seeds: 0, 1 and 2;
- 150,000 updates per seed;
- batch 3072;
- 15-second horizon;
- 30,000 supervised pretraining updates;
- verified-teacher weight 10;
- exact terminal wrapper;
- nonnegative correction;
- exact reflection equivariance;
- 0.5-second discrete horizon rungs;
- full-horizon hold for the final 20%;
- uniform, boundary, encounter, head-on and all-heading sampling;
- region-weighted PDE residual;
- no analytic tail-chase penalty;
- no differentiated-costate penalty;
- no rollout capture labels;
- checkpoint every 2,500 updates.

The source integrity and configuration assertions pass. Production training is
currently blocked for two real reasons:

1. `data/verified_teacher_15s.npz` and its independent verification record do
   not yet exist.
2. The current system Python does not contain CUDA-enabled PyTorch, although
   the workstation has an NVIDIA RTX A4000 with 16 GB memory.

Do not bypass either preflight check merely to start a long run.

## 12. Prespecified success criteria

The fresh experiment records these main acceptance targets:

- independently verified teacher exploitability <= 0.05;
- mean value/boundary error <= 0.15 m;
- mean eight-heading IoU >= 0.85;
- inside-capture and outside-escape rates >= 90%;
- raw turn-direction rate >= 90%;
- no disconnected capture islands;
- zero validation-domain exits;
- stable classification at `dt=0.05 s` and `dt=0.02 s`;
- exact terminal and reflection checks;
- selection based on both scalar value and raw costate policy.

## 13. Repository cleanup

The project was cleaned using an explicit manifest. Approximately 8.05 GiB of
obsolete checkpoints, failed experiments, archives, logs, caches and backups
were removed. The project size dropped to about 4.6 GiB.

Six accepted checkpoints, six controller exports, frozen physics, the reduced
benchmark, journal results, current repair work, collaboration records and the
original `Deep reachability` source were verified intact.

Three obsolete root-owned experiment folders, about 426 MiB total, remained
because the local password was required. The prepared command was:

`sudo /tmp/finish_hjb_cleanup_20261106.sh`

A new chat should check whether those three folders still exist before assuming
cleanup is fully complete.

## 14. Collaboration rules

Before changing physics, training, validation or deployment code, read:

- `COLLABORATION/STATUS.md`
- `COLLABORATION/DECISIONS.md`
- `COLLABORATION/TASKS.md`
- `COLLABORATION/README.md`

Durable findings belong in `COLLABORATION/messages/`. Completed experiments
should remain immutable. Screening results must not be described as
certification.

## 15. Exact recommended next steps

1. Confirm the fresh folder and frozen-source hashes still pass:
   `python3 experiments/deepreach_frozen_scratch_20261106/preflight.py`.
2. Implement or recover an independent state-constrained finite-horizon
   min-max solver for the 144 audit states.
3. Require finite values, domain containment, reflection consistency,
   multi-start agreement, independent unilateral best responses and
   `dt=0.125/0.05` refinement.
4. Write only passing states to `data/verified_teacher_15s.npz`, with a hashed
   verification JSON accepted by `preflight.py`.
5. Create/select a CUDA-enabled PyTorch environment and confirm the RTX A4000
   is visible.
6. Run `launch.sh`; do not pass an initial checkpoint.
7. Monitor every 2,500-update checkpoint and stop on structural regression.
8. Select across three seeds using verified value and raw-policy metrics.
9. Train a second three-seed residual weighting only if it is a prespecified
   ablation; then build an ensemble.
10. Independently certify the ensemble before exporting it to MAVSIM.
11. Run repeated raw-HJI MAVSIM trials locally at a measured 10 Hz, with all
    assistance disabled.
12. Only after repeated simulator verification should physical-vessel trials
    begin, with safety supervision and complete logs.

## 16. Claims that must not be made yet

- The full 9D HJI game is not independently certified.
- The six-network ensemble is not ground truth.
- One successful MAVSIM engagement does not validate a boundary.
- Assisted controller trajectories do not validate raw DeepReach controls.
- The restricted-strategy label table is a screening reference, not a saddle
  solution.
- The reduced Merz benchmark does not prove the physical 9D ASV model.

The project now has a cleaner and more defensible path: verify the teacher,
train from scratch under immutable physics, select on value and policy, certify
independently, and only then return to MAVSIM and real vessels.
