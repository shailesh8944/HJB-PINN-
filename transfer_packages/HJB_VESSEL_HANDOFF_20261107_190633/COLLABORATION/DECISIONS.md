# Decision log

## 2026-11-03 — Joint pretraining gate

**Decision:** production training is blocked until both plant validity and
costate identifiability pass.

**Evidence:**

- `experiments/full9d_dynamics_foundation_20261103/audit_result.json`
- `experiments/costate_sensitivity_20261102/`
- `experiments/step34_symmetry_full_retrain_20261101/`

**Reason:** a correct plant with an underdetermined costate can yield the wrong
policy, while an identifiable objective on the wrong plant will not transfer.

## 2026-11-03 — Separate symmetry gates

**Decision:** value/boundary reflection and raw-policy reflection must be
measured and accepted separately.

**Reason:** earlier retraining could pass geometric symmetry while yaw-control
reflection remained wrong over much of the control range.

## 2026-11-03 — Coriolis convention: NONE (project owner decision)

**Decision:** the frozen plant carries **no separate `C(nu)nu` term**. Adding
one would double-count.

**Evidence:**

- `Deep reachability/Documents/PROBLEM_STATEMENT.md:31-41` — "theta_anneal was
  identified as the total velocity-dependent reaction, so a separate `C(nu)*nu`
  term would double-count the vr/ur/uv coupling already present in `D(nu)*nu`";
  the Coriolis-enabled model was course-unstable (61 deg/s spiral hysteresis,
  surge collapse, runaway zig-zag) and the disabled model was not
  (`output/coriolis_comparison`).
- Structural corroboration: the theta_anneal basis already contains `Dx_vr`,
  `Dy_ur`, `Dn_uv`, `Dx_uvr`, `Dy_v2r` and similar products — exactly the
  couplings a Coriolis matrix supplies.
- `Deep reachability/Documents/MANEUVER_AUDIT.md` — the Coriolis-enabled
  production model has a locally unstable equilibrium at `-0.205940 N.m`
  (eigenvalues `0.070445 +/- 0.517277i`, positive real part).

**Supersedes:** `config/vessel_config.yaml:79-80`, which states
`include_coriolis: true` with "the identified polynomial is D(v)v only". That
line is now marked **wrong** for the theta_anneal coefficient set.

**Implementations that must be corrected to match:**

- `Deep reachability/hydrodynamics.py:56-58` — carries stray rigid-body
  Coriolis (`+m*v*r`, `-m*u*r`), matching neither document.
- `src/dynamics.py:28-30` — effective-mass general-form Coriolis.
- `sookshma_multi.mavsim` — `coriolis_flag: true`, and both parity-breaking
  regressors live.

**Residual uncertainty:** the theta_anneal fitting code and dataset are not in
the repository, so this rests on a documentary assertion plus manoeuvring
evidence, not on the identification record. P2 is documented, not closed.

**Frozen-plant candidate:** theta_anneal damping, `Dy_u_absv = Dn_u_absr = 0`,
`M23 = M32 = 0.7620`, no Coriolis.

## 2026-11-03 — MAVSIM mass corrected to 20.0 kg

**Decision:** `sookshma_multi.mavsim` `inertia.mass` set to **20.0 kg**, matching
the identified model (`Deep reachability/config.py` `MASS = 20.0`). Was 20.75.
Fixed by the project owner in the MAVSIM session; the local master was out of
sync and has been aligned, and all 21 files in `mavsim_configs/` regenerated.
Backup: `sookshma_multi.mavsim.PRE_MASS20_20261103`.

**Still open on the MAVSIM plant:** `inertia.added_mass_matrix` is `null`, so
MAVSIM derives its own added mass from geometry rather than from the identified
`M` (`M11=21.72, M22=29.214, M33=2.8632, M23=M32=0.7620`). Our reciprocity fix
does not reach it. `buoyancy_mass` also still differs between the two agents
(20.7758 vs 20.75). Both must be settled before the P7 MAVSIM derivative probe
can pass.

## 2026-11-03 — Experiment sequencing

**Decision:** desk/simulation gates precede pilot training. Full actuator and
real-vessel identification gates deployment training and water trials. Any
earlier pilot must be explicitly non-deployment and cannot support a validated
boundary claim.


## 2026-11-06 — Readiness audit blocks the prepared fresh launcher

Source hashes and CUDA/teacher availability are necessary but insufficient. Do not use the prepared launcher for production until the reproducible readiness defects and missing both-player/rung acceptance are resolved. Preserve completed artifacts and the frozen source snapshot; implement changes in a versioned successor. This operationalizes the owner's request to prevent known failures before training. Evidence: `experiments/pretraining_readiness_audit_20261106/REPORT.md`, `experiments/pretraining_readiness_audit_20261106/fresh_source_checks.json`. Local best-response search gaps must not be called certified upper bounds without bounded search error and matching strategy class.

## 2026-11-06 — Owner authorizes a bounded MADR-style diagnostic

Proceed with a versioned successor at `experiments/madr_pilot_20261106/`, comparing PDE-only and adversarial MPC supervision across three seeds. This is explicitly non-deployment: production gates are unchanged. Frozen dynamics and the actuator ellipse are preserved. Approximate neural-opponent rollout targets are allowed for this separately documented pilot; they are not independently verified teachers and do not satisfy the prepared production teacher gate. At each horizon 0.5, 1.0, 1.5 s, both-player held-out screening must pass; failed stages are held only to a fixed update budget, then stopped. No extension beyond 1.5 s is authorized by this diagnostic configuration.

The independent restricted strategy probe now includes low/centre/full straight thrust as well as yaw. At 4 m exact head-on over 0.5–1.5 s, minimum straight evader thrust is competitive with every tested turning strategy. This is a finite open-loop finding, not a solution of the feedback game; do not require nonzero yaw or attribute lower closing speed to turning without a thrust-matched comparison. Evidence: pilot `verification/anchor_audit.json`.

## Owner-authorized horizon hypothesis test
For T7 only, advance diagnostic training at fixed budgets despite finite-response screening failures to test whether extended horizons improve policies. Advancement is not acceptance; previous trained terminal models can contain known errors. Numerical/data failures still halt. Production and deployment remain blocked. Fixed weight and architecture, three matched seeds, .2 vs .5 s lookahead through1.5 s.

Owner authorizes direct in-place training-code update and checkpoint continuation; supersedes proposed official benchmark reproduction and lookahead ablation. Preserved run snapshots serve as previous versions. Diagnostic1.5s ceiling and production block remain.

Owner-authorized MAVSIM diagnostics use a separately named MADR export, retain intrinsic reflection and training normalization. Explicit rolling query1.3s over15s is not15s value-function validation. First head-on run captured at9s; initial positive1.3s value must not be interpreted as15s safety. Preserve raw policy; test offset mirror pair before adding any symmetry-breaking guidance. Evidence experiments/mavsim_madr_diagnostic_20261107/REPORT.md.

## 2026-11-07 — Consolidated diagnostic conclusions and proposed continuation
Preserve completed1.5s runs; final evaluations contain unresolved failures. Head-on capture is avoidable against tested neural pursuers using a feasible early-turn evader strategy in frozen dynamics; this is not optimal-pursuer or real-vessel escape certification. Smooth reflection symmetry, sparse inspected near-rest/head-on data and a measured short-versus-long objective tradeoff are distinct issues. Longer horizon alone cannot remove exact symmetry. Proposed next bounded candidate is3s after final-failure review, with targeted and broad sampling plus independent regressions; not a launched/accepted production change. Owner intends separate real-vessel calibration alongside training, with dynamics reconciliation before autonomous encounters. Do not silently modify physics or add steering assistance. Evidence and authorization boundaries: messages/20261107_1858_codex_training_mavsim_next_strategy.md.
