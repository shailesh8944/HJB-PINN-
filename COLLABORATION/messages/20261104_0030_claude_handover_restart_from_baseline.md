# Claude handover: restart from a verified baseline

Author: Claude. Date: 2026-11-04. Work continues in ChatGPT/Codex.

This supersedes the optimistic framing in
`20261103_1900_claude_final_handover_wrong_yaw_resolved.md`. Read this one.

---

## 1. Headline

**No accepted checkpoint exists. The value function in every run so far is
approximately the terminal cost.**

The yaw metrics I reported yesterday (SNR 0.39 -> 1.91, chattering 53 -> 7,
initial turn 70.8% -> 95.8%) are real measurements, but they are properties of
the **gradient of a nearly-trivial value function**, which makes them far less
meaningful than I presented.

Measured on `frozen_plant_costate_20261103` seed 0 and
`frozen_plant_nonneg_20261103` seed 0:

| V at 5 m, T = 10 s | costate run | nonneg run | truth (simulated) |
|---|---:|---:|---:|
| h = 0 (tail chase) | +4.002 | +4.000 | **+4.000 exact** |
| h = 180 (head-on) | +3.639 | +3.537 | **about -0.09** |
| heading span | 0.363 m | 0.463 m | **about 4.1 m** |

Head-on is false-safe by roughly 3.5 m.

---

## 2. The formulation is CORRECT - this is now verified, not assumed

DeepReach (Bansal & Tomlin, arXiv 2011.02082) solves

    min{ D_t V(x,t) + H(x,t),  l(x) - V(x,t) } = 0 ,   V(x,T) = l(x)

with loss `h = h1 + lambda*h2`, `h1 = ||V_theta - l||*1(t=T)`,
`h2 = ||min{D_t V + H, l - V}||`, and curriculum learning that slowly decreases
`t` from `T`.

`game_vi_residual` in our source is
`torch.minimum(dVdt + game_hamiltonian(z, gradV), terminal(z) - V)` - **the same
equation**. The curriculum is the same. The Hamiltonian min/max ordering is
correct for pursuer-reaches / evader-avoids, and the thrust-ellipse closed form
re-derives to exactly what `optimal_controls` implements.

I had suspected we needed the alternative tube form `D_t V + min{0,H} = 0`.
**That suspicion was wrong.** Do not act on it.

The one deliberate difference is an improvement: DeepReach enforces the terminal
condition by penalty (`h1`); we enforce it exactly via `V = ell + t*N`.

**So the formulation is not the bug. Rule it out and do not re-litigate it.**

---

## 3. Ground truth, measured today

Head-on, both at u = 0.8, pursuer = pure pursuit at full surge, evader sweeping
its best fixed thrust-ellipse angle. Indicative, NOT a bound (evader restricted
to a fixed angle; pursuer suboptimal):

| d0 | min separation | V = mind - 1 | |
|---:|---:|---:|---|
| 3 m | 0.513 | **-0.487** | capture |
| 4 m | 0.737 | **-0.263** | capture |
| 5 m | 0.910 | **-0.090** | capture |
| 6 m | 1.143 | +0.143 | escape |
| 8 m | 1.695 | +0.695 | escape |

Reproduce: the script is in the session log; it integrates `nu_dot0` under the
frozen plant with RK4 at dt = 0.02.

**Important reframing:** with identical vessels the evader escapes from most
states, so `V ~= ell` is *correct over most of the domain*. The true value is
mostly flat with a **sharp localised dip near head-on and close range**. That is
a much harder target for a smooth network than a broadly varying function, and
it explains why operational sampling helped. The right sampling change is
targeted at head-on and short range specifically, not a broad annulus.

It may also be why three pursuers are needed: with equal speeds the 1v1 capture
region is genuinely small.

---

## 3b. The yaw is NOT resolved - 78.6% on a real test, and the metric to use

Yesterday I reported "95.8% initial turns toward the evader". That metric is
**toward-LOS**, which is weak: turning toward your target is almost always
locally sensible, so a poor policy scores well on it.

`experiments/full9d_dynamics_foundation_20261103/turn_direction_test.py`
asks the question that matters. Per state: the pursuer COMMITS to +max or -max
yaw; for each choice the evader picks its best fixed thrust-ellipse angle from a
12-point sweep; the pursuer prefers the smaller resulting minimum separation.
Compare with the sign the network commands. States where the options differ by
< 0.02 m are genuinely indifferent and are skipped.

**`frozen_plant_costate_20261103` seed 0: 22/28 = 78.6%. Chance is 50%.**

Better than chance, materially wrong, and 17 points below what toward-LOS
suggested.

### The failures are diagnostic, not random

**All 6 failures are at bearing 0**, with mean commanded magnitude
**0.159 N.m against a 2.650 N.m limit**. Example pair:

    d=3  h=135  b=0 | min(+) 1.148  min(-) 1.918 | best +1  net -0.220  WRONG
    d=3  h=225  b=0 | min(+) 1.918  min(-) 1.148 | best -1  net +0.220  WRONG

The right answers are genuinely opposite, the margin is large (0.77 m, not a
close call), and the network gets both backwards with a near-zero dither.

Where the geometry is clearly one-sided (`b = +/-40`) it is right almost every
time.

**This is the head-on defect in milder form**: near the symmetry set the policy
is weak and unreliable, and that is exactly where the value function is
flattest. It supports the central diagnosis - fix the value and the turn
direction should follow, because every residual error sits where V is wrong.

### Status of the yaw claim, corrected

| | status |
|---|---|
| chattering | **resolved** - 53 -> 7/9 switches, reproduced on two seeds |
| mirror consistency | **resolved** - exact, by construction |
| turn direction, one-sided geometry | mostly right |
| turn direction, near-symmetric geometry | **NOT resolved** - wrong sign, near-zero magnitude |
| head-on | **NOT resolved** - zero yaw, false-safe by 3.5 m |

### Use this as the tracking metric

**78.6% is the number B1 (the plain-DeepReach baseline) must be scored
against, and every ablation in B3 after it.** Do not use toward-LOS; it
flattered the policy by 17 points. Chance is 50%, so read improvements against
that floor, not against zero.

Reproduce:

    cd experiments/frozen_plant_costate_20261103
    PYTHONPATH=source_snapshot:... python3 \
      ../full9d_dynamics_foundation_20261103/turn_direction_test.py \
      run/seed0_exact_boundary/joint_60000.pt

Limits, stated plainly: the evader is restricted to a fixed thrust angle and the
pursuer to a fixed yaw sign, so this is not the game-optimal answer. It is a far
stronger test than toward-LOS and it is reproducible in about a minute.

---

## 4. What went wrong, so it is not repeated

**Root cause: we never had a reference solution.** For two days everything was
judged against structural properties - symmetry exact, residual 0.017, terminal
exact, monotone in T - and never against a known value. A function can satisfy
all of those and be wrong, which is exactly what happened.

Specific errors, all mine:

1. **Five changes stacked with no control run.** Equivariance, operational
   sampling, analytic supervision, costate residual, `N >= 0` were introduced
   across overlapping runs. Improvements cannot be attributed and regressions
   cannot be isolated. **We still do not know what plain DeepReach does on this
   problem.**
2. **Three "fixed" claims, all wrong.** Parity damping causes the wrong yaw
   (refuted); the residual is blind to lambda_r (refuted); the yaw is fixed (the
   value underneath was trivial).
3. **I invented supervision not in the literature and it did measurable harm.**
   See section 5.
4. **The 72-scenario validation grid never contained head-on** (bearings
   +/-60/0, headings in 45 deg steps). It reported 95.8% initial turns correct
   while head-on was false-safe by 3.5 m.
5. **A launcher bug of mine invalidated MAVSIM runs** - `DEEPREACH_SYMMETRISE`
   was never forwarded into Docker. Fixed by Codex at `start_deepreach.sh:25`.

---

## 5. The analytic tail-chase term is harmful - DROP IT

`--analytic-weight 1.0` supervises `V = d - R_COLLIDE` on the parallel tail
chase. At h = 0 that is both the correct answer **and the degenerate answer**,
so it rewards `V == ell` everywhere.

Trajectory from `frozen_plant_nonneg_20261103` seed 0:

| step | V(0 deg) | V(180 deg) | span | tail-chase error |
|---:|---:|---:|---:|---:|
| 10000 | 2.709 | **0.519** | 2.190 | -1.291 |
| 20000 | 3.932 | **1.265** | **2.668** | -0.068 |
| 30000 | 3.999 | 3.582 | 0.418 | -0.001 |
| 60000 | 4.000 | 3.537 | 0.463 | -0.0003 |

`V(0 deg)` converging on the analytic target is simultaneous with `V(180 deg)`
being dragged up 2.3 m. At step 20k the analytic error (0.068) was comparable to
the VI residual (0.03-0.1), so at weight 1.0 it was a first-order term competing
with the PDE.

**The network had partially learned the right answer by step 20k and then
unlearned it.** `joint_20000.pt` is on disk and is the best value function
produced in two days.

---

## 6. What IS solid and should not be redone

- Frozen plant `physics_snapshots/frozen_nocoriolis_symmetric/`, hash
  `a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02`.
  Three implementations agree to 1.066e-14.
- Coriolis double-count resolved; stability confirmed (0/15 unstable equilibria
  vs an unstable equilibrium with eigenvalues `0.070445 +/- 0.517277i` before).
- Parity audit of all 34 regressors; exactly two inadmissible; propeller
  mechanism identified and reproducing the measured 34.4% turning asymmetry.
- `physics_source.py` - audit scripts were silently importing physics no
  checkpoint was trained on.
- `snr_log.py` - costate identifiability curve across checkpoints. Useful
  instrument regardless of the above.
- The formulation check in section 2.

---

## 7. Next steps, in order

**Step 1 - baseline the published method.** Plain DeepReach VI + exact BC +
curriculum on the frozen plant. `--residual original`, no analytic weight, no
costate weight, no operational fraction, no equivariance, no nonneg. One seed,
60k steps, about 30 minutes. **Nothing can be attributed until this number
exists.**

**Step 2 - build a reference solution.** `exploitability_audit.py` already
computes independent best responses with a measurable gap. Run it at 15-20
states spanning heading and range. Every converged state gives a value with an
exploitability bound. This is what converts "does it look right" into "the error
is X metres". CPU-bound, so it can run alongside step 1.

**Step 3 - ablate, one change at a time**, scored against steps 1 and 2:

| change | status | recommendation |
|---|---|---|
| exact BC | literature, verified | keep |
| `N >= 0` (`V <= ell`) | implied by the VI; fixed 3 gates | keep |
| equivariance | true symmetry, exact; forces zero odd costate at fixed points | keep, with that caveat |
| costate residual | exact consequence of `R = 0`; conditioning aid | ablate |
| operational sampling | heuristic; targeted sampling is standard practice | ablate, and retarget at head-on / short range |
| analytic tail-chase | not in literature; demonstrably harmful | **drop** |

**Step 4 - Merz 3D validation.** The reduced ASV benchmark with an analytical
solution is the only place in this programme where correctness can be proven. It
is still unused.

---

## 8. Two rules going forward

1. **Ground truth before conclusions.** No claim about the value function
   without a measured error in metres against a known answer.
2. **One change at a time, against a baseline.** Nothing is added until the
   published method's number exists and the addition beats it.

Both would have prevented nearly everything in section 4.
