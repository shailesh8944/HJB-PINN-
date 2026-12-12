# Claude final handover: wrong yaw resolved, training complete

Author: Claude. Date: 2026-11-03. Work continues in ChatGPT/Codex from here.
Supersedes nothing; extends `20261103_1600_claude_session_handover.md`, which
holds the plant work (P1, P2, P6, P7) and the full diagnosis.

---

## 1. Headline - CORRECTED 2026-11-03 after Codex review

**The yaw-specific metrics improve dramatically and reproducibly. The
checkpoint is NOT accepted.** My original wording ("the wrong-yaw problem is
fixed") overstated it on two counts that Codex's review
(`20261103_codex_review_session_handover_and_training.md`) correctly caught.

**Correction 1 - the checkpoint still fails the project's own gates.** At
60,000 updates both costate seeds report `passed: false` with the same eight
failures as the baseline: `initial_slope_uniform_mae`,
`initial_slope_encounter_max_error`, `small_time_fd_encounter_max_error`,
`vi_headon_l1`, `vi_oblique_l1`, `obstacle_violation_p99`,
`monotonic_violation_p99`, `horizon_disk_false_safe_fraction`. Residual is much
better (0.0169 / 0.0175 vs the baseline's 0.0275) and `vi_uniform_l1` now
passes, but the checkpoint is a **diagnostic result, not a safety model**.

**Correction 2 - the mathematical framing was wrong.** See section 2a.

What IS established: the yaw-costate identifiability metric, the chattering and
the initial-turn direction all improved sharply and reproduced across two
seeds. That is the empirical evidence Codex asked for, and it is real. It does
not make the checkpoint acceptable.

| metric | step34 | retrain | baseline | **costate s0** | **costate s1** |
|---|---:|---:|---:|---:|---:|
| lambda_r_i SNR | 0.39 | 0.39 | 0.89 | **1.91** | **2.07** |
| achieved residual | 0.098 | 0.098 | 0.036 | **0.0276** | **0.0265** |
| lambda_psi SNR | ~0 | 0.01 | 0.01 | **2.57** | **2.81** |
| median yaw sign switches /10 s | 14 | 25 | 53 | **7** | **9** |
| initial turn toward evader | 64.6% | 50.0% | 70.8% | **95.8%** | **87.5%** |
| mirrored capture agreement | 0.833 | 0.750 | 1.000 | **1.000** | **1.000** |
| domain exits /72 | 11 | 11 | 9 | **9** | **9** |
| captures /72 | 7 | 10 | 9 | **9** | **9** |

Accepted artifacts: `experiments/frozen_plant_costate_20261103/run/
seed{0,1}_exact_boundary/joint_60000.pt`.
Plant hash `a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02`,
source snapshot hash `49e3dca79773db90b738c6bc5aa4ca549bb453f109c76ad85e8505e3d404344e`.

---

## 2. What fixed it, and how the credit splits

The identifiability law `SNR_i ~ |lambda_i . f_i| / epsilon` separates the three
changes cleanly, because one lowers `epsilon` and the other raises the signal:

1. **Operational sampling (`--operational-fraction 0.4`)** cut the residual
   2.6x (0.098 -> 0.036). SNR 0.39 -> 0.89. Worked by shrinking `epsilon`.
2. **Differentiated-HJI costate residual (`--costate-weight 0.1`)** roughly
   doubled SNR again, 0.89 -> 1.91/2.07, while improving the residual only 24%.
   **That gain is signal, not noise reduction** - which is what makes it the
   real fix.
3. **Equivariance (`--equivariant`)** gives exact mirror symmetry and exact
   zeros at self-mirror states, independent of both.

### 2a. Mathematical correction (Codex is right)

I wrote that the HJI residual "is one scalar equation per state, so eight
directions of grad V are unconstrained". **That is wrong as stated.** As a
global boundary-value problem, `R = 0` plus the terminal condition determines a
unique viscosity solution, hence grad V almost everywhere. The HJ equation is
not eight degrees of freedom underdetermined, and `dR/dz = 0` is a *derivative
consequence* of `R = 0`, not nine independent physical equations.

The correct statement is about **finite accuracy and conditioning**, not
determinacy: training achieves `|R| <= epsilon` at sampled points, and the local
sensitivity of `R` to component `lambda_i` is `|lambda_i . f_i|`. Where
`|lambda_i . f_i| < epsilon`, that component is **not resolved at the achieved
accuracy**, however well-posed the underlying PDE is. The differentiated
residual adds no new information about the exact solution; it **re-conditions
the numerical inverse problem**, penalising gradient error that `R` alone is
insensitive to.

That reframing does not change any measurement below, but it does change the
claim: this is a conditioning fix, not the removal of a genuine
underdetermination. Codex's demand that the benefit be established empirically
rather than by that argument was the right call.

### The mechanism, confirmed empirically

The HJI residual is ONE scalar equation per state; perturbing the costate
changes it by `delta_lambda . f`, so it constrains only the projection of
`grad V` onto the drift. Differentiating the PDE (`dR/dz_k = 0`, k = 1..9) adds
nine equations per state, each with O(1) sensitivity to its own component.

The predicted signature was `lambda_psi` coming alive, because the information
chain is `lambda_x, lambda_y -> lambda_psi -> lambda_r_i` and the middle link
was dead. **It went 0.01 -> 2.57/2.81.** `lambda_r_i` followed.

Chattering collapsing 53 -> 7/9 confirms it was never a separate defect: it was
the undetermined sign showing as indecision once the value function sharpened.

### Three implementation points that mattered

1. **`game_hamiltonian` detaches the drift.** Correct for the ordinary residual,
   fatal here - `d(lambda.f)/dz` IS the adjoint coupling. `pde_residual_coupled`
   in `train_frozen.py` is the non-detached variant. Using the stock function
   would have made the term useless.
2. **`value_and_grads` builds its own leaf**, so second derivatives cannot reach
   `z`. See `value_grads_leaf`.
3. **Applied only on the PDE-active branch** - where `ell - V` binds the
   residual contains no lambda at all.

### A false alarm worth recording

At step 30,000 `lambda_r_i` read 0.33 against the baseline's 0.45 and I flagged
a possible suppression mechanism. **That was a mid-transition artifact** - both
runs were in the steep part of the curriculum collapse. By the hold phase the
costate run was ahead and still climbing. Do not re-derive that concern from the
30k numbers.

---

## 3. Convergence - no more training needed

Costate seed 0 tail:

    55000   residual 0.02733   r_i 1.87
    57500   residual 0.02755   r_i 1.92
    60000   residual 0.02757   r_i 1.91

Both flat over the last 5,000 steps. Extending the run will not change the
answer. The baseline plateaued the same way but at 0.89, which is the empirical
demonstration that **more training cannot fix an under-determined objective** -
`lambda_x` kept climbing 8.8 -> 11.6 while `lambda_r_i` sat at ~0.85.

Tooling: `experiments/full9d_dynamics_foundation_20261103/snr_log.py` takes any
run directory and emits the SNR curve across all checkpoints.
`experiments/frozen_plant_costate_20261103/audit_72.py` runs the 72-scenario
closed-loop audit.

---

## 4. Changes since the previous handover

- `--costate-weight` implemented and validated (section 2).
- `experiments/frozen_plant_costate_20261103/` - the accepted run, launch.json
  carries both hashes and the success criterion as written *before* the result.
- `experiments/frozen_plant_training_20261103/` - baseline, both seeds complete,
  retained as the controlled comparison.
- **MAVSIM mass corrected to 20.0 kg.** The local master still read 20.75; the
  owner had fixed it in the session UI only. Aligned, backed up as
  `sookshma_multi.mavsim.PRE_MASS20_20261103`, and all 21 files in
  `mavsim_configs/` regenerated.
- `DAMPING_COEFFICIENT_RECORD.md` - all 34 regressors parity-audited (exactly 2
  inadmissible, both already zeroed), fit-stability ranking, and the propeller
  analysis.

---

## 5. Open items, in priority order

1. **Captures are 9/72 and have never moved** - across step34, retrain, baseline
   and both costate seeds. The pursuer now turns correctly and does not dither,
   but it is not catching more. Either 9 is near-correct for this grid or
   something beyond the costate limits it. **There is no ground truth to decide
   this** until a teacher passes.
2. **MAVSIM re-test.** First time the simulator plant actually matches the
   training plant (mass 20.0, Coriolis off, parity zero). Suggested:
   `mavsim_configs/sookshma_matched_symmetric_C45P.mavsim` with
   `DEEPREACH_SYMMETRISE=1`, via
   `mavsim_deepreach_controller/run_scenario.sh`. The seed-0 checkpoint needs
   exporting first with `export_model.py --physics "frozen_nocoriolis_symmetric"`.
   This closes the loop on the owner's original observation.
3. **P4 / P5** - G3 (analytic tail-chase) and I2 (raw-policy reflection) exist as
   measurements but not as gate scripts.
4. **MAVSIM plant, still unresolved:** `inertia.added_mass_matrix` is `null`, so
   MAVSIM derives its own added mass rather than using the identified `M`; and
   `buoyancy_mass` differs *between the two agents* (20.7758 vs 20.75), which
   makes the vessels non-identical - an assumption the whole symmetric
   formulation rests on.
5. **Teacher** (`proximal_continuation_v2`) still running, last gaps ~0.355,
   has not passed 0.05. My earlier prediction that the final audit would exceed
   the committed value stands untested.
6. **theta_anneal provenance** - the plant rests on a documentary assertion; the
   fitting code and dataset are not in the repository.
7. **Propeller-torque bias** - owner confirmed both T200s rotate the same way.
   Measure it (gate E item 2, equal thrust from rest), then either cancel in
   allocation or fit a counter-rotating prop. The basis cannot represent it:
   every sway and yaw regressor vanishes at `v = r = 0`.

---

## 6. Honest limits on the headline claim

- Validated on the **72-scenario offline grid and the analytic family only**.
  Not in MAVSIM, not on water.
- **Two seeds.** Seed variation is real (initial turn 95.8% vs 87.5%), small,
  and seed 1 - the weaker - still beats every prior checkpoint.
- **Not accepted** under the pretraining or release gates. G2 is effectively
  satisfied (SNR 1.91/2.07 > 1); G3 and I2 are measured but not gated.
- "Initial turn toward the evader" is a **diagnostic, not game-optimal ground
  truth**. At 95.8% it is close to the point where a correct HJI pursuer may
  legitimately cut a corner instead, so do not optimise it further.
- The **deployment blocker is untouched**: no measured Sookshma manoeuvre data
  exists anywhere in the repository, and the added mass derives from a scaled
  "reference vessel". That cannot be closed at a desk.
