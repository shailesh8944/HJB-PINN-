# SB1 report — symmetry branch commit (hybrid evader) for the exact-180° tie

Claude, 2026-11-21. Protocol fixed before running: `PROTOCOL.md`. Raw data: `results.json`
(pre-registered matrix), `followup_p3.json` (disclosed follow-up), `controller_test.json`
(MAVSIM NumPy path). Checkpoint: 3 s seed-1 `stage4_step3000.pt`, read-only. No training, no
physics edits. **SBC is a hybrid/assisted layer, not raw HJI; never use it as a training label.**

## Bottom line

1. **The controller tie is fixed.** At exact 180° the raw gradient evader commands
   2e-15 N m yaw and drives straight into capture. SBC detects the reflection fixed set, scores
   raw / ±60/90/120° turn prefixes by 2 s frozen-plant rollout + learned V, and commits
   th120 (a = (−0.5, ±0.866), the same action the 2026-11-09 probe found) for 2 s. Versus the
   neural pursuer, 5 m and 4 m head-on become escapes (min 1.876 / 1.202 m), mirror-exact.
2. **It is not a game win.** Against stronger pursuers (receding MPC P2, best-response P3),
   every 4–5 m head-on start from rest is **captured for both raw and SBC**; SBC only delays
   capture (e.g. 5 m/180°: P3 3.40 s → 7.93 s; P2 5.10 s → 6.93 s). This agrees with the
   2026-11-04 restricted-strategy estimate V ≈ −0.09 m at 5 m head-on. The earlier "escapes"
   at 5 m head-on reflect a **weak learned pursuer**, not evader optimality.
3. **The learned pursuer is exploitable well beyond the tie.** P2 captures starts the neural
   pursuer does not: 5 m/178° (P1 escape 1.437 m → P2 capture 5.70 s), 5 m/161° (2.646 m → 9.75
   s), 4 m/161°, 5 m/180° Y=0.3. This matches the recurring `pursuer_improvement_max` failures
   and means the MAVSIM 178/182/161/199 "no capture" runs say more about the pursuer than the
   evader.

## Pre-registered criteria

| # | Criterion | Result |
|---|---|---|
| 1 | Exact 180°, SBC vs P1, no capture at 3/4/5 m | **FAIL at 3 m** (capture delayed 2.53 → 4.73 s). PASS at 4 m (1.202 m) and 5 m (1.876 m). At 3 m raw is captured at every tested heading incl. 135–199°, so 3 m from rest is likely inside the capture set even for P1. |
| 2 | Mirror: tie+ vs tie− at 180, and 179.9 vs 180.1, within 0.01 m | PASS (identical to printed precision vs P1; yaw signs opposite). 179.9 → −, 180.1 → + as reflection requires. |
| 3 | No activation off the symmetry set | PASS. 178/182/161/199/135° and Y = ±0.3 m: zero activations, trajectories identical to raw, under all pursuers. |
| 4 | Non-degradation vs P2/P3 (SBC ≥ raw − 0.01 m) | P2 PASS everywhere. P3 pre-registered: **FAIL at 5 m/179.9°** (raw 2.182 m escape vs SBC 0.997 m). Disclosed follow-up shows this was P3 search noise (see below); on the strengthened P3 it PASSES everywhere (worst −0.007 m at 4 m/180.1°). |
| 5 | dt 0.05 vs 0.025 capture classification agrees (P1) | PASS, all 26 states × 3 evaders. |
| 6 | Decision cost | torch CPU 74–180 ms; NumPy controller 66 ms, once per trigger then 2 s latch. Fine at ~3 Hz. |

Strict reading of the protocol: criteria 1 and 4 each had a failure, so SBC is **not promoted**
to an enabled MAVSIM default. It is implemented there disabled by default (below).

## Disclosed follow-up (not pre-registered)

The raw 5 m/179.9° P3 escape was mirror-inconsistent: the same search captured the mirror state
180.1° at 6.0 s. True best responses mirror, so the single-seed P3 search was not converged.
`followup_p3.py`: 3 seeds + a 4th started from the mirrored best sequence of the mirror state;
keep the strongest. Result (min sep m / capture s):

| state | raw | SBC (+) |
|---|---|---|
| 4 m 180 | 0.982 / 3.30 | 0.984 / 3.88 |
| 4 m 179.9 | 0.987 / 5.10 | 0.983 / 4.63 |
| 4 m 180.1 | 0.988 / 4.93 | 0.981 / 4.38 |
| 5 m 180 | 0.967 / 3.40 | 0.993 / 7.93 |
| 5 m 179.9 | 0.991 / 5.08 | 0.995 / 10.15 |
| 5 m 180.1 | 0.996 / 5.88 | 0.995 / 10.15 |

All captured. P3 remains an open-loop 30-segment search: a lower bound on pursuer strength,
not a certified best response.

## MAVSIM-path checks (`controller_test.json`)

- Controller `_rollout_relative` vs `pilot_core.step`: max abs 1.1e-16 over 64 random states.
- Same decision as torch at 5 m/180° (th120+, scores agree to ~0.015 m, different internal dt).
- Closed loop at 0.30 s zero-order-hold callbacks (MAVSIM-like 3.3 Hz), rolling 3 s, neural
  pursuer: 5 m/180° raw capture 3.9 s → SBC escape (min 1.907 m); **4 m/180° SBC still captured**
  (3.6 → 7.8 s); 178/182° no activation, identical to raw. Slow callbacks cost the 4 m escape.
- `preflight_check.py` passes with the flag off and on; combining SB1 with the other evader
  assistance layers raises.

## Controller change

`mavsim_deepreach_controller/deepreach_controller.py` (pre-edit copy:
`deepreach_controller.pre_SB1.py`, sha256 cd9dee74…6eef). New flag
`DEEPREACH_SYMMETRY_BRANCH_COMMIT=1` (default 0), parameters `DEEPREACH_SBC_EPS` 0.02,
`_YAW_EPS_NM` 0.05, `_HOLD_S` 2.0, `_DELTA_M` 0.05, `_TIE_SIGN` 1. CSV adds `sbc_active`,
`sbc_choice`, `sbc_decision_ms`; each decision prints its scores. With the flag off the
controller's commands are unchanged (new code path not entered).

## What this means for next steps

- SBC is the right minimal fix for the **evader's** zero-yaw tie and is safe off-symmetry, but
  it cannot create an escape that the game does not have. Head-on from rest at ≤5 m with a 1 m
  payoff radius is most likely a pursuer win.
- The bigger defect is the **pursuer** policy: exploitable by a 3 s receding MPC across
  near-head-on and oblique starts. Any further training effort should target pursuer
  best-response quality (and be scored against P2/P3, not self-play), per the existing
  exploitability gate.
- A live MAVSIM check of SBC at 5 m/180° is reasonable as a labelled hybrid diagnostic (needs a
  fresh session code and the owner's go-ahead); it should also verify the boats actually move
  (two prior near-exact sessions were stationary).
