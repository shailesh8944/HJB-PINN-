# SB1: exact-180° head-on tie — hybrid fix and what it revealed

Claude, 2026-11-21. Owner asked to "fix" the exact head-on failure from the 2026-11-13 Codex handover.

## Claim
- A separately labelled hybrid evader layer (SBC) removes the zero-yaw tie at the reflection fixed point. Against the 3 s seed-1 neural pursuer, 5 m and 4 m exact head-on now escape (min 1.876 / 1.202 m), tie+ and tie− are mirror-exact, and nothing activates off the symmetry set (178/182/161/199/135°, Y = ±0.3 m). It does not fix 3 m, which is captured from rest at every tested heading anyway.
- Against stronger pursuers (3 s receding MPC; open-loop best response, multi-seed with mirror warm start) every 4–5 m head-on start is captured, with or without SBC. SBC delays capture (e.g. 5 m/180°: 3.40 → 7.93 s). The previous head-on "escapes" therefore reflect a weak learned pursuer, consistent with the 2026-11-04 restricted-strategy estimate V ≈ −0.09 m at 5 m head-on.
- The MPC pursuer also captures 5 m/178°, 5 m/161° and 4 m/161°, where the neural pursuer fails. The pursuer policy is the larger defect.

## Evidence
`experiments/symmetry_branch_commit_20261121/`: PROTOCOL.md (criteria fixed before running), REPORT.md, results.json, followup_p3.json (disclosed, not pre-registered), controller_test.json (NumPy plant parity 1.1e-16, same decision as torch, 0.30 s ZOH closed loop).

## Uncertainty
P3 is an open-loop 30-segment search: a lower bound on pursuer strength, not a certified best response. The single-seed pre-registered P3 was not converged; it was only strengthened after the fact. Single checkpoint (seed 1). Frozen plant only; no live MAVSIM run.

## Files changed
- `mavsim_deepreach_controller/deepreach_controller.py`: new `DEEPREACH_SYMMETRY_BRANCH_COMMIT` flag, default 0; three CSV columns inserted before the force columns (all in-repo analysis scripts read by column name, checked). Pre-edit copy in the experiment directory.
- COLLABORATION TASKS/STATUS/DECISIONS appended. No training, physics, checkpoint or export changes.

## Recommended next action
1. Optional: a labelled live MAVSIM SBC diagnostic at 5 m/180° (fresh session code; confirm the boats actually move).
2. Treat pursuer exploitability as the main training target, scored against MPC and best-response pursuers rather than self-play.
