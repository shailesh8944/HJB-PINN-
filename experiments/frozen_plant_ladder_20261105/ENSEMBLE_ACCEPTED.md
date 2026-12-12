# Accepted against the pre-registered gates: a 6-network value ensemble

Date 2026-11-05. Plant: `physics_snapshots/frozen_nocoriolis_symmetric`
(hash a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02).

## What it is

Average the VALUE across six independently seeded networks, then differentiate
the average to get the control:

    V_ens(z,t) = (1/6) sum_i V_i(z,t)      tau = optimal_controls(grad V_ens)

Members: `run_r1b/seed{0,1,2}` and `run_r1d/seed{0,1,2}`,
`best_by_policy.pt` in each. Both configurations are the region-weighted PDE
term (sigma 0.15) differing only in the far-field weight floor, 0.10 vs 0.03.

Averaging the VALUE beats majority-voting the SIGN: on the held-out grid, R1b
read 85.3% averaged versus 81.5% voted. Averaging yields a smoother value whose
gradient is better conditioned, rather than patching disagreement afterwards.

## Result, on a grid used for NO selection decision

`yaw_oracle_final.npz` - third grid, zero state overlap with the training grid
or the held-out grid (verified).

| gate | threshold | result | |
|---|---|---:|---|
| mean abs value error | < 0.5 m | **0.253 m** | PASS |
| heading span at d=5 | > 3.0 (ref 4.127) | **4.396** | PASS |
| turn direction | > 85%, 95% interval must EXCLUDE | **91.5%** CI [88.6, 93.7] | **PASS** |
| margin-weighted turn | reported, not gated | 92.7% | - |

Starting point for comparison: 78.6% turn direction (v1 metric, n=28) and a
value function that was essentially V = ell. Chance is exactly 50% by
construction - the oracle is sign-balanced.

## Why an ensemble, and why this is the honest answer

Seed variance was the dominant uncontrolled effect in the whole programme:
three seeds of one configuration spanned **16 points** of turn direction
(85.7 / 69.5) against +-3.5pp sampling noise. Every single-seed comparison made
before this was therefore unreliable, including rankings I reported.

**No single seed passes.** R1d's three seeds average 80.6% [77.5, 83.7] on the
held-out grid. The ensemble is what passes, so reproducibility REQUIRES the
ensemble - a single retrain is not expected to reach the gate.

Everything cheaper was tried first and failed or landed inside noise:

| lever | outcome |
|---|---|
| uniform PDE residual | degrades the policy to 63.3% margin-weighted |
| global data weighting (10 -> 50) | suppressed damage and benefit alike; back to pretrain |
| region-weighting magnitude sweep | sigma 0.25 worse; far 0.03 better but inside seed noise |
| domain coverage (labels to d<13) | d=9 moved 73.5% -> 76.5%, inside noise |
| stronger teacher (two-sided + pure-pursuit union) | labels only 0.0074 m tighter; capture count unchanged |

## Limits - this is acceptance against our gates, NOT certification

1. **Teacher bias is not removed.** Labels, reference table and oracle all come
   from the same restricted-strategy family: fixed open-loop thrust angles plus
   closed-loop pure pursuit. The oracle is robust to its own PARAMETERS -
   agreement across horizons 6/8/12 s and 24/48 evader angles is 100.0%
   (CI [99.2, 100]) on 464 shared states - which rules out parameter
   sensitivity, not STRUCTURAL bias. 91.5% means agreement with this teacher on
   unseen states.
2. **Certification still outstanding.** Bounded exploitability (board B2/B4b) is
   what certifies a 9D checkpoint. Merz does NOT - `barrier()` takes no horizon
   argument and describes the reduced constant-speed, direct-yaw-rate game.
3. **Bearing 0 remains the weakest region at 84.8%**, below the overall figure.
   That is the symmetry axis and has been this project's core failure mode
   throughout. It is improved, not solved.
4. **Deployment cost is 6x inference.** MAVSIM real-time feasibility is unverified.
5. The structural curriculum gates (`initial_slope_uniform_mae`, `vi_uniform_l1`,
   `monotonic_violation_p99`) were still failing on the member runs. We
   established those gates do not certify anything - a V = ell function passed
   them all - but `monotonic_violation_p99` is not cosmetic and is unresolved.

## Reproduce

    # members
    SEEDS="0 1 2" ./run_remedy.sh r1b
    SEEDS="0 1 2" ./run_remedy.sh r1d
    # final verdict grid
    YAW_ORACLE_FINAL=1 python3 ../full9d_dynamics_foundation_20261103/build_yaw_oracle.py \
        --out yaw_oracle_final.npz
