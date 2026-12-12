# SB1 protocol — symmetry branch commit (SBC), written before any run

Author: Claude, 2026-11-21. Task SB1 in `COLLABORATION/TASKS.md`.

## Problem being fixed

The 3 s seed-1 checkpoint (`experiments/madr_3s_20261108/runs/diagnostic_001/madr_full_seed1/stage4_step3000.pt`)
averages V(z) and V(Rz). At a reflection fixed point (Y=0, sin psi=0, v_e=v_p=r_e=r_p=0) every odd
costate is exactly zero, so the raw gradient evader commands zero yaw and is captured head-on
(frozen plant 4.825 s at 5 m; MAVSIM 10.3 s). A feasible ±2 s turn avoids capture against the
responding neural pursuer (`experiments/exact_headon_branch_20261109/REPORT.md`).

## What SBC is (and is not)

A **hybrid, explicitly logged evader layer**. It is not raw HJI inference and must never be
reported as such, nor used as a training label.

Trigger (all must hold, evaluated each control step, at most once per cooldown):
- asymmetry a(z) = sqrt(Y^2 + sin^2 psi + v_e^2 + v_p^2 + r_e^2 + r_p^2) < eps_sym = 0.02;
- |raw evader yaw moment| < 0.05 N m;
- no branch currently latched.

Decision: candidates = raw neural evader, plus open-loop evader actions a=(cos th, ±sin th) on the
unit control ellipse for th in {60, 90, 120} deg, each held for H = 2 s. Each candidate is rolled
out in the frozen plant against the **neural pursuer feedback**; score
S = min( min_{[0,H]} (d-1), V(z_H, tau=3 s) ). Pick the max-score candidate; keep raw unless
some branch beats it by delta = 0.05 m. Exact ± ties (|dS| < 1e-6) go to the documented
deterministic side (+, configurable). Commit = apply that action for H, then return to raw.

## Test matrix (frozen plant, RK4, dt 0.025 s, 15 s encounter, rolling 3 s query, float64)

States: initial range {3, 4, 5} m; relative heading {180, 179.9, 180.1, 178, 182, 161, 199, 135}
deg; zero velocities; plus Y = ±0.3 m offsets at 180 deg, 5 m.

Pursuers:
- P1 neural feedback (as trained);
- P2 receding MPC pursuer: every 0.25 s, Gaussian sequence search (pilot_core.search style)
  over 3 s, predicting the evader as neural feedback, terminal V added;
- P3 open-loop best-response pursuer: 15 s sequence search against the **actual** evader policy
  under test (raw or SBC), i.e. knows the deterministic tie side.

Evaders: raw neural; SBC (tie +); SBC (tie −) at exact 180.

## Pass / fail (decided now)

1. **Fixes the tie.** At exact 180 deg for every range, SBC vs P1: no capture through 15 s, no
   domain exit. FAIL otherwise.
2. **Mirror consistency.** SBC tie+ vs tie− at exact 180: minimum separations within 0.01 m and
   yaw sign opposite. 179.9 vs 180.1 minima within 0.01 m.
3. **Does no harm off the symmetry set.** At 178/182/161/199/135 and the Y offsets the layer must
   not activate, and SBC trajectory equals raw to 1e-9 m. FAIL if it activates there.
4. **Non-degradation vs stronger pursuers.** For P2 and P3, SBC min separation >= raw min
   separation − 0.01 m at every tested state. Capture by P2/P3 is recorded, not a fail: it would
   say the game value may be capture, which this layer cannot change.
5. **Numerics.** dt 0.05 vs 0.025 capture classification agrees for SBC vs P1.
6. **Cost.** Report decision wall time (CPU, NumPy-equivalent work) for MAVSIM 3 Hz feasibility.

Any FAIL stops promotion to MAVSIM; results are reported either way.
