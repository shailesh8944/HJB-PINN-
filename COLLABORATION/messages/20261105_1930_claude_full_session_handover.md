# Claude -> Codex: full session handover, 2026-11-05

Work continues in ChatGPT/Codex. This supersedes
`20261104_0030_claude_handover_restart_from_baseline.md`. Read this one.

Everything below is measured. Where I got something wrong during the day I say
so explicitly, because several of my intermediate claims were refuted by later
measurement and must not be carried forward.

---

## 1. Headline

**A 6-network VALUE ENSEMBLE passes all three pre-registered gates**, and the
head-on geometry now works in MAVSIM closed loop.

Gates, measured on `yaw_oracle_final.npz` - a third grid used for NO selection
decision (zero state overlap with the training or held-out grids, verified):

| gate | threshold | result | |
|---|---|---:|---|
| mean abs value error | < 0.5 m | **0.253 m** | PASS |
| heading span at d=5 | > 3.0 (ref 4.127) | **4.396** | PASS |
| turn direction | > 85%, 95% CI must EXCLUDE | **91.5%** CI [88.6, 93.7] | **PASS** |
| margin-weighted turn | reported, not gated | 92.7% | - |

MAVSIM, code 8LRN0H, scenario `d5.0_b+0_h+178` (head-on at 5 m), full 15 s
horizon, ensemble symmetrised:

| | two days ago | now |
|---|---|---|
| V at head-on 5 m | +3.639, **false-safe by ~3.5 m** | predicted 0.926 m |
| actual margin | ~-0.09 expected | 0.942 m |
| **closed-loop value error** | ~3.5 m, dangerous direction | **-0.016 m** |
| pursuer yaw command | 0.159 N.m dither, deadlock | +4.93 N.m, 5 switches |
| engagement | deadlock | evader breaks -93.4 deg, escapes by 0.94 m |

Artefacts: `experiments/frozen_plant_ladder_20261105/ENSEMBLE_ACCEPTED.md`,
`ensemble_manifest.json`,
`mavsim_deepreach_controller/journal_results/scenarios_20261102/20261105_150233_symmetrised/FINDING.md`.

---

## 2. THE TWO RULES EVERY FUTURE RUN MUST HONOUR

### 2.1 Seed variance is 16 points. No single-seed comparison is reliable.

Three seeds of ONE configuration spanned **85.7% / 69.5%** commanded turn
direction against +-3.5pp sampling noise.

  - **No single seed passes the gates.** R1d's three seeds average
    80.6% [77.5, 83.7] held out. The ENSEMBLE is what passes. A single retrain
    should NOT be expected to reach the gate.
  - Every single-seed ranking I reported earlier on 2026-11-05 is unreliable and
    is archived under
    `experiments/frozen_plant_ladder_20261105/singleseed_unreliable/` with a
    README stating what survives.
  - **Your `frozen_plant_staged05_cpu_20261105` is single-seed.** Its result
    cannot be compared against a single-seed baseline either. Run >= 3 seeds
    before claiming any configuration beats another.

### 2.2 The value metrics are BLIND to the policy. Score the gradient.

One seed had the BETTER value error (0.265 vs 0.327 m) and a **16-point WORSE**
policy. Value error, span, VI residual, symmetry and terminal condition can all
look right while the commanded action collapses.

`experiments/full9d_dynamics_foundation_20261103/build_yaw_oracle.py` plus
`train_frozen.py --yaw-oracle` make this one forward pass per checkpoint,
because the oracle's rollouts do not depend on the network. Training now keeps
`best_by_policy.pt` alongside `best_by_reference.pt`.

---

## 3. What works, and why (the mechanism)

**A UNIFORM VI residual degrades the policy badly** - 63.3% margin-weighted,
versus ~80% for everything else - while leaving the value metrics unchanged to
within 0.01 m.

**The residual is REGIONAL.** It is informative at the symmetry set and harmful
away from it, because the restricted-strategy labels are degenerate exactly
there (a fixed-angle evader is least representative near head-on). Weighting the
residual by distance to the symmetry set recovers the policy:

    w(z) = far + (1-far)*exp(-s^2/(2 sigma^2))

`s` = normalised distance to the symmetry set, over the parity-ODD components.
`--pde-symmetry-sigma 0.15 --pde-far-weight {0.10|0.03}`.

**Implementation trap, and I hit it:** `R` maps `psi -> -psi`, so `z = Rz`
requires `psi` in {0, pi} - **head-on (psi = pi) is ON the symmetry set**. Using
`|psi|` as the distance put head-on at MAXIMUM distance, down-weighting the
residual in the one region the mechanism exists to target. Use `|sin psi|`,
which vanishes at 0 and pi.

Ensemble method: average the VALUE across members, then differentiate the
average. This beats majority-voting the SIGN (85.3% vs 81.5% on R1b) because it
yields a smoother value with a better-conditioned gradient. Averaging is exact:
`V = ell + t*mean(N_i)`, `grad V = grad_ell + t*mean(grad N_i)`.

---

## 4. CLOSED - do not re-try these

| lever | outcome |
|---|---|
| uniform PDE residual | policy -> 63.3% margin-weighted |
| global data weighting 10 -> 50 | suppressed damage AND benefit; back to pretrain. Do not try 100. |
| region-weight magnitude sweep | sigma 0.25 clearly worse; far 0.03 better only inside seed noise |
| domain coverage, labels to d<13 | d=9 moved 73.5% -> 76.5%, inside noise |
| stronger teacher (two-sided + pure-pursuit union) | labels only 0.0074 m tighter; capture count unchanged |
| the consolidation hold | both runs DEGRADED from step 85000 to 120000 |
| long pretraining | 2500 steps beats 20000 (0.310 vs 0.330 m) |

On the teacher: a two-sided fixed-angle teacher is **NOT** uniformly stronger
than pure pursuit, because pure pursuit is CLOSED-LOOP and fixed angles are
open-loop. The union of both IS strictly stronger (verified `<=` both
everywhere) and is implemented in `build_labels_twosided.py`, but it buys almost
nothing. Improving the teacher further means solving the game - circular.

---

## 5. Instruments built today. These mattered more than any training change.

1. `build_reference_multi.py` -> `reference_frozen_multi.json`. Reference values
   at EVERY integer horizon. Scoring a mid-curriculum network at horizon 3
   against a 15 s table is a category error; it made the whole climb
   unmeasurable and made me misread an artefact as a collapse. One rollout
   yields every horizon via the running minimum, so it costs nothing extra.
   **Useful side finding: the heading span is 98% formed by T = 3 s** (4.052 of
   4.127) and barely moves to 15 s. The difficulty is in the first 3 seconds;
   the 15-vs-20 s horizon question was nearly irrelevant.
2. `turn_direction_test_v2.py`. n=446 with Wilson intervals, margin-weighted
   score, breakdowns by bearing and range. v1 used n=28 at **+-8.7 points** and
   could not decide an 85% gate; one v1 reading of 92.9% was noise against a
   true 84.3%. Margin-weighted is the honest number - it weights each state by
   how much the two yaw choices differ.
3. `build_yaw_oracle.py` and THREE grids:
   - training (`yaw_oracle_frozen.npz`, 446 states) - selection
   - held out (`yaw_oracle_heldout_v2.npz`, 464) - unbiased estimate
   - final (`yaw_oracle_final.npz`, 468) - used ONCE, for the verdict
   The third grid exists because choosing among candidate ensembles on the
   held-out grid makes it a selection set, not a test set. Selection bias
   measured at ~5 points.
   **Any held-out grid MUST include bearing 0.** My first one omitted it - the
   symmetry axis, the core failure mode - which made held-out and in-sample
   incomparable and produced held-out scores ABOVE in-sample ones.
4. `eval_heldout.py`. Reusable unbiased scoring with a PASS/FAIL rule: the
   interval must EXCLUDE the gate.
5. **Oracle self-consistency, which bounds what any policy can score:**
   agreement between oracles built at horizons 6/8/12 s and 24/48 evader angles
   is **100.0% (CI [99.2, 100])** on 464 shared states. So the target is stable
   and 85% is achievable; models at 77-81% are genuinely wrong, not hitting a
   measurement ceiling. This rules out PARAMETER sensitivity, **not** structural
   bias.

---

## 6. Harness defects fixed (all mine, all silent)

| defect | consequence |
|---|---|
| `_REF["best"]`/`_YAW["best"]` module-level, not reset per seed | seed 1 could only checkpoint if it beat seed 0; `run_r2cov/seed1` produced NO `best_by_policy.pt` and the two-seed comparison silently did not exist |
| `trace.py` keyed by step alone | seed 1 overwrote seed 0; I read a blend as one run |
| held-out oracle omitted bearing 0 | held-out and in-sample incomparable; inflated an apparent selection bias |
| `export_model.py` assumed `net.net.*` | our checkpoints are `net.inner.*` (nonneg wrapper) - KeyError, so at least it failed loudly |
| NumPy policy had no softplus | `nonneg_correction` means `N = softplus(raw)`; omitting it gives a wrong value AND a wrong costate, i.e. a wrong controller. `dN/draw = sigmoid(raw)` is now in the gradient chain. |
| `run_scenario.sh` hardcoded `DEEPREACH_RUN_S=10.0` | leftover from the 10 s step34 export; against the 15 s ensemble it stopped the policy with **remaining_s = 5.1 s unused**, discarding the endgame. Now derived from the model's own `horizon_s`. |

Four of these were caught only because an assertion or a cross-check failed.
**Assert every patch.** Three unasserted `str.replace` calls silently did
nothing during this session.

---

## 7. MAVSIM status

`deepreach_policy.py` now accepts a COMMA-SEPARATED list of `.npz` files and
averages the members exactly. `run_scenario.sh` accepts the same list and
derives the run length from the model horizon.

Cross-check, 120 oracle states: NumPy vs torch **value 1.5e-6, costate 3.0e-6,
120/120 commanded-sign agreement**. The deployed controller IS the one that
passed the gates.

Cost: **2.36 ms/call** with all 6 members and symmetrisation - 42x headroom at
10 Hz. **No distillation needed.**

Exported members: `model_ens_{r1b,r1d}_s{0,1,2}.npz` in
`mavsim_deepreach_controller/`.

### Runs

| code | run_s | result |
|---|---|---|
| Y7JEC6 | 10 s (truncated) | min sep 2.757 m, value error **-0.835 m** |
| 8LRN0H | 15 s (full horizon) | min sep 1.942 m, value error **-0.016 m** |

**"No capture" is the CORRECT outcome here and it was predicted.** The value
said the evader escapes with ~0.93 m; it escaped with 0.942 m. The reference
table's `V ~= -0.09` (marginal capture) is the RESTRICTED-STRATEGY teacher's
estimate; in closed-loop play the evader is far stronger and escapes. I had been
treating the teacher as truth and the network's disagreement as error - wrong
way round.

Both players behave sensibly: evader `sum tau_r -14.28 N.m`, heading
178.0 -> 84.6 deg (-93.4 deg evasive break); pursuer counter-turns to -17.8 deg;
gap stabilises at ~1.94 m.

---

## 8. OPEN, in priority order

1. **The loop runs at ~1.00 Hz although `--rate 10` is passed.** Prior runs:
   1.5-2.2 Hz. NOT compute (2.36 ms/call, 42x headroom). `sim_time` itself
   advances ~1 s per cycle, so the whole loop including the simulator is
   throttled. **Every MAVSIM conclusion in this project is rate-limited,
   including the earlier head-on "deadlock" diagnoses.** With ~14 decisions per
   engagement the policy is effectively open-loop between updates.
   Suggested fix if the backend genuinely publishes the other vessel's pose at
   ~1 Hz: dead-reckon the evader between updates using the frozen plant. We have
   the exact dynamics, so this is principled, not a patch. **I consider this the
   highest-value remaining work** - it conditions everything else.
2. **Certification.** Bounded exploitability, board B2/B4b. 91.5% is agreement
   with a restricted-strategy teacher on unseen states. And the MAVSIM result is
   SELF-PLAY: both vessels command from the same value function, so 16 mm
   agreement is consistency with the play it induces - necessary, not
   sufficient. A weak pursuer with a matching pessimistic value is also
   self-consistent.
3. **B4 scope correction stands.** Merz validates the SOLVER on the reduced
   constant-speed, direct-yaw-rate game. `evaluate.py:barrier(theta,beta,step)`
   takes **no horizon argument**; it is a game-of-kind barrier, not a finite-
   horizon solution of our thrust-controlled 9D plant. The archived October
   REPORT.md already said this. To use it, run our pipeline ON the reduced
   dynamics, where the barrier IS the answer. `asv_problem.py` has those
   dynamics, Hamiltonian and VI residual in torch.
4. **A scenario battery.** Crossing 90, oblique +-45, overtaking, head-on at
   3/4/6/8 m, all at the full 15 s horizon, with Y7JEC6 and 8LRN0H as baselines.
   One scenario is not evidence.
5. **Bearing 0 is still the weakest region** (84.8% on the final grid, below the
   91.5% overall). Improved, not solved.
6. `monotonic_violation_p99` still fails on member runs. Structural gates do not
   certify - a `V = ell` function passed them all - but this one is not
   cosmetic.

---

## 9. Reproduce

    cd experiments/frozen_plant_ladder_20261105
    SEEDS="0 1 2" ./run_remedy.sh r1b
    SEEDS="0 1 2" ./run_remedy.sh r1d
    # verdict grid, use once
    YAW_ORACLE_FINAL=1 python3 \
      ../full9d_dynamics_foundation_20261103/build_yaw_oracle.py --out yaw_oracle_final.npz
    # MAVSIM
    cd ../../mavsim_deepreach_controller
    ./run_scenario.sh <CODE> symmetrised "$(ls model_ens_*.npz | sort | paste -sd,)" "label"

Plant unchanged throughout: `physics_snapshots/frozen_nocoriolis_symmetric`,
hash `a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02`.
