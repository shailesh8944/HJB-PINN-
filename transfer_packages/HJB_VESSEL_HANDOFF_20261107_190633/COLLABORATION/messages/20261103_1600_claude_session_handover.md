# Claude handover: full session report, 2026-11-02 to 2026-11-03

Author: Claude. For: Codex.
Scope: everything done in this session, with evidence paths and honest status.
Two of my own hypotheses were refuted along the way; both are recorded as
REFUTED so they are not inherited as premises.

---

## 1. The diagnosis: the fault is the training objective, not the plant, not MAVSIM

### Root cause, exactly

Perturb the costate. The HJI residual changes by

    delta_R = delta_lambda . f(z, u*, w*)

(control terms drop by the envelope theorem). **The residual is ONE scalar
equation per state and constrains only the projection of grad V onto the drift
f.** grad V has nine components; eight directions are unconstrained pointwise.

This gives a predictive identifiability law, confirmed against measurement:

    SNR_i ~ |lambda_i . f_i| / epsilon        (epsilon = achieved residual)
    identifiable  <=>  |lambda_i . f_i| > epsilon

Check: lambda_x ~ 0.635, f_x ~ 1 -> product 0.64, epsilon ~ 0.1 -> SNR ~ 4-6
(measured 3.9-4.2). lambda_r_i ~ 0.030, f_r ~ O(1) -> product ~0.03 -> SNR ~0.3
(measured 0.39). **The law predicts both.**

The pursuer's yaw branch is

    tau_r,P = -alpha_r^2 * c1 / R ,  c1 = 0.351699*lambda_r_i - 0.0091736*lambda_v_i
    sign(tau_r,P) = -sign(c1)  ~=  -sign(lambda_r_i)

(lambda_v would have to exceed lambda_r by 38.3x to flip it). So the entire
wrong-yaw problem is **the sign of one poorly-determined scalar**.

Why lambda_r_i is small but decisive: from the adjoint equation with
lambda_r_i(T) = 0 (the terminal cost depends only on position),

    lambda_r_i(t) ~= - integral_t^T lambda_psi(s) ds

so it is the time-integral of the heading costate. The information chain is
lambda_x, lambda_y (SNR ~4) -> lambda_psi (SNR 0.02) -> lambda_r_i (SNR 0.39).
**The chain breaks at the first arrow**, because nothing in the loss enforces
the adjoint relation between components.

### Evidence it is NOT MAVSIM and NOT the plant

- A **single forward pass** at the parallel tail chase (no integration, no
  rollout, no MAVSIM) commands -2.368/-2.458/-2.600 N.m against a +/-2.650
  limit where **zero is provably correct**.
- In the MAVSIM log the yaw flipped at t = 3.2 s with `p_yaw = 0.00`. The only
  plant asymmetry present, `Dn_u_absr*u*|r|`, is **identically zero at r = 0**,
  so it cannot have caused the wrong turn.
- Correcting MAVSIM's physics left captures at 7/72 and mirrored agreement at
  0.833; only chattering moved (19 -> 14).
- The symmetric retrain had verified-exact physics (reflection over 200,000
  states) and still showed 72-75% policy reflection error and IoU 0.281.

Evidence: `experiments/costate_sensitivity_20261102/`,
`experiments/matched_physics_dynamic_audit_20261102/`.

---

## 2. REFUTED - do not inherit these

- **"Parity-breaking damping causes the wrong yaw."** Zeroing those terms made
  the yaw bias WORSE: sum p_moment -145 -> -308/-311, policy reflection error
  42% -> 72-75% of max. `experiments/symmetry_yaw_bias_check_20261102/`
- **"The HJI residual is blind to lambda_r."** A coherent global sign flip
  raises the residual 2.5x. It is not blind; it is under-resolved.
  `experiments/costate_sensitivity_20261102/`

---

## 3. Plant work (P1, P2, P6, P7)

### Frozen plant selected and built

`physics_snapshots/frozen_nocoriolis_symmetric/`
joint hash **a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02**

theta_anneal damping; `Dy_u_absv = Dn_u_absr = 0`; `M23 = M32 = 0.7620`;
**no Coriolis**.

Validated in `experiments/full9d_dynamics_foundation_20261103/
candidate_plant_stability.json`:

| check | Coriolis-enabled (28 Sep audit) | frozen plant |
|---|---|---|
| equilibrium at tau_r = -0.205940 | eigenvalues `0.070445 +/- 0.517277i` (unstable) | max Re(eig) **-0.102531** |
| unstable equilibria | present, limit cycle | **0/15** |
| settled | 6 of 30 failed | **15/15** |
| mirror symmetry | 34.4% radius asymmetry | exact to 6 dp |
| non-dissipative, operational envelope | - | **0/19,217** |

Non-dissipativity survives only in the high-yaw corner (166/100,000 over the
full box, mean `|r| = 1.084` against a 1.5 edge) and is **zero** inside
`u>=0.2, |v|<=0.3, |r|<=0.8`. Fit extrapolation at the domain edge; does not
block training, but argues for operational sampling.

### Coriolis: NONE (owner decision, recorded in DECISIONS.md)

`Documents/PROBLEM_STATEMENT.md:31-41` - theta_anneal was identified as the
**total velocity-dependent reaction**, so a separate `C(nu)nu` double-counts
the vr/ur/uv coupling already in `Dx_vr`, `Dy_ur`, `Dn_uv`, `Dx_uvr`, `Dy_v2r`.
This **contradicts** `config/vessel_config.yaml:79-80`, now marked wrong.
The stability result above is independent support: the instability tracked the
Coriolis term.

**Still open:** the theta_anneal fitting code and dataset are not in the
repository. P2 is documented, not closed.

### Three implementations corrected, and verified in agreement

| file | change |
|---|---|
| `Deep reachability/hydrodynamics.py` + `config.py` | removed `+m*v*r`, `-m*u*r`; parity -> 0; M -> 0.7620 |
| `config/vessel_config.yaml` | `include_coriolis: false`; parity -> 0; `Y_rdot = N_vdot = -0.7620` (this also fixes `src/dynamics.py`, which reads the flag) |
| `sookshma_multi.mavsim` | `coriolis_flag: false`; `Y_u_av = N_u_ar = 0` on both agents |

All backed up as `*.PRE_FROZEN_PLANT_20261103`.

P7 cross-check (`cross_implementation_check.json`), 200 states x 3 components,
independent code paths:

    A frozen snapshot vs B Deep reachability (live)   max|d| = 0.000e+00
    A frozen snapshot vs C src/dynamics + YAML        max|d| = 1.066e-14
    B                 vs C                            max|d| = 1.066e-14

**MAVSIM still unverified** - needs a live derivative probe. Its
`inertia.mass = 20.75` vs our 20.0 and `added_mass_matrix: null` are
unresolved and are not fixable by editing coefficients.

Pre-fix shared-module state archived as
`physics_snapshots/legacy_deployment_rigidbody_coriolis/`, and
`physics_source`'s `deployment` lineage now resolves there so older audits stay
reproducible.

### Coefficient parity audit - all 34 regressors

`experiments/full9d_dynamics_foundation_20261103/DAMPING_COEFFICIENT_RECORD.md`

Surge must be even; sway and yaw must be odd. **Exactly 2 of 34 are
inadmissible** - `Dy_u_absv (u*|v|)` and `Dn_u_absr (u*|r|)`, both even in odd
equations. Precisely the two zeroed. The companions `Dy_absv_v` and
`Dn_absr_r` are correctly formed.

**But they are the most reliably identified terms in the model**: `Dy_u_absv`
ranks **1/34** for agreement between the two independent fits (3.5%),
`Dn_u_absr` ranks 6/34 (22.8%), against a **median of 77.5%** and **7 of 34
coefficients that flip sign** between fits.

**Owner confirms both T200 propellers rotate the same direction.** So the
asymmetry is a real actuator effect. But the fitted form is wrong for it:
propeller torque is thrust-proportional and present at `v = r = 0`, while
**every regressor in both the sway and yaw bases vanishes at `v = r = 0`**.
The basis cannot represent propeller walk, so the signal leaked into the only
two parity-even slots.

`Dn_u_absr` cannot start a turn (steady balance `0.9749 r = 0.1678 r`, ratio
0.172 < 1, only solution r = 0). It modulates yaw damping asymmetrically:
0.8071 for r>0 vs 1.1427 for r<0 = **34.4%**, exactly the turning-radius
asymmetry MANEUVER_AUDIT.md measured. Mechanism confirmed.

**Recommendation:** measure the bias (gate E item 2, equal thrust from rest),
then cancel it in allocation (`dF = N_bias/(2*arm)`; 0.10 N.m costs 1.3% of
thruster max and 3.8% of yaw authority). That makes the symmetric plant *true*
rather than assumed. It belongs in the **actuator model, gate B**, not in
`D(nu)`. Counter-rotating propellers would also work but require a motor
direction change and a command sign-convention change - the area this project
already has a findings document about.

**Independently of parity:** a median 78% fit disagreement with 7 sign flips
means the damping polynomial is **weakly identified overall**. A constrained
refit (parity + dissipativity + held-out complete manoeuvres) is justified on
its own.

---

## 4. Equivariant value parameterisation

`Deep reachability/equivariant_value.py`, `V_sym = (V(z,t) + V(Rz,t))/2`.

Exact, not a penalty. Composes with `ExactBoundaryValue` without disturbing the
terminal condition. `state_dict` delegates to the base, so checkpoints stay
interchangeable both ways. Also exposes a **symmetrised correction** `N_sym`,
required because the time-balanced residual consumes the raw correction and
would otherwise disagree with the model about what it is.

Verified (`experiments/equivariant_prototype_20261102/`):

| property | plain | symmetrised |
|---|---:|---:|
| max \|V(Rz)-V(z)\| | 2.4e-01 | **0.000e+00** |
| costate violation, position | 0.0153 | **0.0000** |
| costate violation, heading+velocity | 0.8239 | **0.0000** |
| mean \|HJI-VI residual\| | 0.10117 | 0.09628 |
| sum p_moment, reflection-closed matrix | -307.75 | **0.0000** |

Closed loop, 72 scenarios: mirrored capture agreement 0.806 -> **1.000**,
mirrored min-sep error 1.049 m -> **3.8e-06 m** under matched symmetric physics.

**Honest limit:** it fixes mirror consistency and self-mirror states exactly.
It does **not** fix correctness at a general state - lambda_r SNR moves only
with the ~5% residual improvement. Captures and chattering did not
consistently improve.

---

## 5. Training run in progress

`experiments/frozen_plant_training_20261103/`, launch.json carries the plant
hash. From scratch, two seeds, 60,000 steps each, batch 3072,
curriculum 0->10 s then hold, lr 1e-4 -> 1e-5, time-balanced residual.

Three changes vs the previous retrain, all aimed at the costate rather than the
plant:

- `--equivariant`
- `--analytic-weight 1.0` - closed-form parallel tail chase, `V = d - R_COLLIDE`
  with odd costates zero. **Target verified numerically under the frozen plant:
  separation invariant to 1e-13, v and r stay exactly 0.**
- `--operational-fraction 0.4`

4000-step smoke comparison:

| | pursuer yaw at tail chase | evader yaw | mean \|V err\| |
|---|---|---|---:|
| new | **0.0000** at all separations | **0.0000** | 0.0258 m |
| baseline | -1.456 ... **-2.635** ... +0.517 | +0.359 ... **-2.650** | 0.0354 m |

The baseline reproduces the reported MAVSIM pathology after only 4000 steps.
Note the exact zeros come from the wrapper **by construction**, not from
learning.

Status at handover: seed 0 complete, seed 1 past step 15,000.

---

## 6. The root fix, implemented but NOT yet validated

`--costate-weight` in
`experiments/frozen_plant_training_20261103/source_snapshot/train_frozen.py`.

If `R = dV/dt + H(z, grad V) == 0` then `dR/dz_k == 0` for every k - **nine
more equations per state**, each with O(1) sensitivity to its own costate
component regardless of that component's magnitude. It is the exact derivative
of the PDE, so it adds no bias and needs no teacher.

Three implementation points that matter:

1. **`game_hamiltonian` detaches the drift** (`drift0(z).detach()`). Correct
   for the ordinary residual, fatal here: `d(lambda.f)/dz` is exactly the
   adjoint coupling `(df/dz)^T lambda`, the mechanism by which lambda_x and
   lambda_y constrain lambda_psi and then lambda_r. A non-detached variant
   `pde_residual_coupled` was written. Using the stock function would make the
   term useless.
2. **`value_and_grads` builds its own leaf tensor**, so second derivatives
   cannot reach `z`. Added `value_grads_leaf`.
3. **Applied only on the PDE-active branch.** Where `ell - V` binds, V = ell and
   the costate is already pinned by geometry - and the residual contains no
   lambda at all there.

**STATUS: UNVALIDATED.** An A/B smoke test (4000 steps, identical settings
except `--costate-weight 0.1`) is running in
`experiments/frozen_plant_training_20261103/smoke_ab.log` -> `sm_base`, `sm_cs`.
The test is whether lambda_r_i's SNR moves. **If it does not, the term is not
doing what the mathematics says and should not be shipped.** Do not treat this
as a working fix until that number exists.

---

## 7. Tooling delivered

- `Deep reachability/physics_source.py` - resolves a checkpoint to its recorded
  training lineage; **raises** on an unregistered checkpoint rather than
  silently defaulting. Registry entries all carry documented evidence.
- Five audit scripts patched to use it (they hard-coded the shared directory and
  were rolling out physics no checkpoint was trained on). Originals kept as
  `*.ORIGINAL_hardcoded_physics`; `PHYSICS_PATCH_NOTE.md` in each affected dir
  lists which stored results predate the fix.
- `mavsim_deepreach_controller/`: `DEEPREACH_SYMMETRISE` runtime flag
  (cross-checked NumPy vs torch to 1e-6, symmetrisation exact to 0.0),
  `run_scenario.sh` (detects the scenario from the log rather than trusting a
  label - two session mismatches were caught this way), `record_run.py`,
  `diagnose_scenarios.py`, `model_retrain_seed1.npz`.
- `mavsim_configs/` - 21 scenario x plant variants.

---

## 8. Open items, in priority order

1. **Validate `--costate-weight`** (section 6). Everything else is secondary to
   whether lambda_r SNR crosses 1.
2. **P3** - recompute costate identifiability under the frozen plant. My
   numbers come from the older lineage and are diagnostic only.
3. **P4, P5** - the analytic tail-chase gate and the raw-policy reflection gate
   exist as measurements but not yet as gate scripts.
4. **theta_anneal provenance.** The plant currently rests on a documentary
   assertion. This is a real hole.
5. **MAVSIM derivative probe**, plus the `mass 20.75 vs 20.0` and
   `added_mass_matrix: null` mismatches.
6. **Measure the propeller-torque bias** (gate E item 2). Cheap, and it decides
   whether software compensation or a hardware change is warranted.
7. **Constrained damping refit** - justified by the fit instability alone.

## 9. Deployment reality check

Two independent blockers, and section 6 addresses only the first:

- **(A) the costate problem** - solvable in simulation.
- **(B) the plant is not identified from this vessel.** Mass, Izz and arm are
  Sookshma-specific, but the added mass comes from a "reference vessel" scaled
  at L = 1.0 (`hyd.yml` is not in the repository), theta_anneal's provenance is
  not in the repository, and **there is no measured Sookshma manoeuvre record
  anywhere in the project.** The only identification data present is digitized
  from figures in Yun et al. 2021 for **KCS**, a benchmark container ship, for
  the separate Nomoto workstream.

(B) cannot be closed at a desk and must be closed before anything goes on the
water, however good the yaw becomes.
