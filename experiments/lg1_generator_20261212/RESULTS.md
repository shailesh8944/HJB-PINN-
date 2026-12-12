# LG1 21D MPC label generator: build and checks G1–G5 (2026-12-12)

Owner: "Yes, build it". This is the generator only: no training, no network, and no physics, controller or MAVSIM
change. Design: `experiments/mpc_labels_21d_20261210/mpc_labels_21d.tex`.

| File | What it is |
|---|---|
| `generator.py` | The generator (NumPy, CPU) |
| `checks.py` | Checks G1–G5 plus a rung-0 trial; writes `checks_results.json` and `rung0_trial_rows.npz` |
| `g2_9d_side.py` | Runs the real 9D torch source in its own process. DR1's NumPy model replaces `torch` in `sys.modules`, so the two cannot be imported together. |

Command: `venv/bin/python checks.py` (274 s on CPU, including the G5 diagnostic).

## What the generator does

The generator follows LG1:

- The score is the backward reach-avoid recursion.
- y^E is the evader's best response, searched by best-sample Gaussian shooting over 0.1 s knots.
- y^P is the team's best response, searched in cyclic one-pursuer steps plus a joint step, n/4 candidates each.
- Rows are suffix rows before the deciding index k\*, weighted 1/rows.
- Each winner is replayed in a batch of one.
- A path that leaves the training box scores ±∞ for the searching side, and its rows are dropped.

**Rung-0 opponents (changed from LG1, following TH1–TH3, owner-approved):**

- The frozen team is **SE** (shrink-and-equalize), not pairwise 9D.
- The frozen evader is **the stronger of GAP and ST** at each start. The team search is run against both, and the
  larger y^P is kept.
- Opponents are pluggable feedback functions, so a trained network replaces them at later rungs.

**Starts:** the SD1 sampler, as LG1 specifies. The 30 DR3 triangle scenarios are never used as starts, since they
are not part of SD1's draw.

## Checks (criteria fixed in LG1 §12 before running)

| ID | Result | Value | What was checked |
|---|---|---|---|
| G1 | PASS | 0 (exact) | The recursion equals the DR3 outcome on 10,000 random paths with ties and exact zeros; the tail identity holds; 7/7 event cases are correct |
| G2 | PASS | 2.2e−8 m | The 21D simulator (P2/P3 200 m away) vs the frozen 9D source `pilot_core.step` in float64, on the capture-mode score; 64 + 64 random-thrust paths at 0.5 s and 3 s |
| G3 | PASS | 0 | Every final winner replayed alone reproduces its score (both sides, 64 starts) |
| G4 | PASS | 0 bad rows | 518 evader-side and 345 team-side rows: value bounds, times in (0, h], all states inside the box. 4 / 3 paths left the box and their rows were dropped. |
| G5 | **FAIL** | median 0.043 m (≤ 0.05 ✓), **p95 0.177 m (> 0.15 ✗)** | Knots (b = 5) vs per-step search on the 1v1 game, 3 s, 48 starts × 2 sides, same seeds |

### G5 failure: what it is and what it is not

The pre-registered verdict stays **FAIL**.

- **Deviation:** the 1v1 opponent in G5 is a rule (greedy pursuer or fleeing evader), not the 9D network, so the
  check is "on 9D dynamics", not "with the 9D teacher".
- **Diagnostic (added after the first run; it does not change the verdict):** with 40 iterations instead of 10,
  the p95 stays at 0.177 m.
- **The knot labels are the better ones** at 32/48 evader starts and 40/48 pursuer starts (higher y^E, lower y^P).
  At 10 iterations the mean team value is 1.97 m with knots vs 2.07 m per-step.
- So the disagreement comes mostly from the 300-number per-step search being harder to optimise, not from knots
  losing good plans.

LG1 says block knots are not used in 21D until G5 passes. **This is owner decision O1:** accept knots on this
evidence, revise G5 (for example, compare each method against the better of the two), or keep searching per-step.

## Rung-0 trial (h = 0.5 s, 64 SD1 starts, n = 100, 10 iterations)

| Quantity | Value |
|---|---|
| Cost | 20 s for 64 starts, so **0.32 s per start** (CPU, both sides) |
| Rows | 518 (evader side) + 345 (team side) |
| Evader used for y^P | GAP at 52 starts, ST at 12 |
| G7 crossing share (information at rung 0) | 0.000 over 59 in-box starts; median gap 0.000 m, max 0.112 m |
| **Starts already decided at t = 0** | **52/64** (E outside the triangle or pursuers within 1.5 m, so g₀ > 0) |

At 0.5 s almost nothing can change, so the two sides agree (gap ≈ 0). That is expected for the first rung and says
nothing about later rungs. On the 10 contained in-box starts, y^E and y^P differ by at most 0.11 m.

**SD1 is a poor fit for this game: 81% of its starts are already decided.** They produce one trivial row each
(y = g₀). DR3's X8 measured the same thing (17% "inside with pursuers clear"). Before full rungs, a containment-
targeted share in the sampler would save most of the compute. That is a sampler change for the owner to approve;
it is not made here.

## Not done here

- G6 (convergence with doubled n and iterations), G8 (symmetry), G9 (three generator seeds) and G10 (triangle
  sweep) were not run.
- No full-size rung dataset was generated. Rough cost estimate at the trial's rate: 768 starts at 0.5 s take about
  4 min of CPU; at 3 s, about 6× the steps.
- No training. P8 and the exploitability gate are unchanged.

## Owner decision O1 (2026-12-12)

The owner accepted 0.1 s knots ("Accept 0.1 s knots"), overriding the failed G5. The G5 verdict stays FAIL in this
record. See COLLABORATION/DECISIONS.md, 2026-12-12.

## G5 diagnosis (2026-12-12, information only; G5 stays FAIL and O1 is unchanged)

`g5_diagnosis.py` uses the same 48 starts × 2 sides, n = 100, 10 iterations and seed 9 as G5, and writes
`g5_diagnosis.json`.

| | Evader searching (vs greedy pursuer) | Pursuer searching (vs fleeing evader) |
|---|---|---|
| Median \|knots − per-step\| | 0.0001 m | 0.118 m |
| Differences > 0.15 m | **0** | **10, and knots are better in all 10** |
| Mean label: knots / per-step | 2.184 / 2.165 (higher is better) | **1.969 / 2.073** (lower is better) |
| Per-step with σ × √5 | no gain (better at 0/48) | no gain (better at 1/48; mean 2.091) |

**Reading:**

1. **The whole G5 tail is on the pursuer side, and every large difference is a per-step search failure.** Every
   knot plan is also a per-step plan (one held for 5 steps). So whenever the knot label beats the per-step label,
   the per-step search missed a plan that exists in its own search space. Replays are exact (G3), so this is not
   noise. The disagreements in the other direction (where knots might lose) are all below 0.15 m.
2. **G5 cannot pass by improving the knots.** It measures |knots − per-step| symmetrically, so a better knot label
   counts against it. Its reference, the per-step search, is the weaker method: 40 iterations did not help, and
   neither did larger noise.
3. **Likely cause (not proven):** independent noise at every 0.02 s step mostly cancels out before the slow-turning
   boat responds. A pursuer that must turn and hold a turn needs pushes correlated in time, which knots provide by
   construction. Larger independent noise did not help, which points to correlation, not amplitude.
4. **A sounder check for a future revision (not applied here):** measure only the knot loss,
   max(0, y_knots − y_per-step) for the team and the mirror image for the evader. By the counts above it would be
   below 0.15 m at every start.

## Containment-targeted start sampler (2026-12-12; owner: "yes add the evader inside triangle starts to sampler")

`sampler_contained.py` mixes 70% "T" starts with 30% ordinary SD1 starts. SD1 itself is not modified.

- **T starts:** E strictly inside the triangle, pursuers ≥ 1.5 m apart, not yet captured. E is placed in one of
  three modes: uniform over the area (55%), 0–0.5 m inside an edge (30%), or 0–0.5 m outside a pursuer's capture
  disc (15%).
- Triangle sides run from about 2 to 10 m. Headings are uniform, velocities come from SD1, and every scene fits the
  box in every pursuer's frame.

Checks are in `check_sampler_contained.py`, with criteria fixed in its header before the first run. Results are in
`sampler_contained_results.json` (20,000 starts):

| ID | Result | Value | Check |
|---|---|---|---|
| C1 | PASS | 0 bad of 14,000 T | inside, pursuers clear, l > 0, box in all frames |
| C2 | PASS | 0.245 (≤ 0.35) | share decided at t = 0 in the mix (SD1 alone: 0.818) |
| C3 | PASS | edge 0.65, near capture 0.27, min side < 3 m 0.12, max side > 8 m 0.48 | coverage |
| C4 | PASS | 0.330 / 0.335 / 0.335 | nearest-pursuer shares (exchangeable) |
| C5 | PASS | 0 starts; closest 1.6 | no start near the 30 held-out triangle scenarios |
| C6 | PASS | 0.498 | counter-clockwise share (mirror balance) |

The first run stopped at C6 on a coding error: NumPy's `cross` rejects 2D vectors. It was fixed to the 2D cross
product and the whole script was rerun, with no criterion changed.

**Rung-0 trial again (h = 0.5 s, 64 starts, same generator settings):**

| | SD1 only | With T share |
|---|---|---|
| Decided at t = 0 | 52/64 | **17/64** |
| Rows | 518 + 345 | 578 + 539 |
| G3 replay drift / G4 bad rows | 0 / 0 | 0 / 0 |
| G7 crossings; median / max gap | 0; 0.000 / 0.112 m | 0; 0.000 / 0.117 m |
| Cost | 0.32 s per start | 0.32 s per start |

Rows rise only modestly at 0.5 s, because a 0.5 s path has at most 25 steps. The gain grows at later rungs.

## Label-quality checks G6, G8, G9, G10 (2026-12-12; owner: "Yes, run them")

Command: `venv/bin/python quality_checks.py` (936 s on CPU). It writes `quality_checks_results.json` and
`quality_checks.log`.

- Starts: `sampler_contained`, seed 20261215.
- Base search: n = 100, 10 iterations, 0.1 s knots.
- Paths that left the box are excluded: 3 of the 64 rung-0 starts.
- Criteria are from LG1 §12. The official verdict is at rung 0 (h = 0.5 s). The 2 s repeat is information only.

| ID | Rung 0 (0.5 s) | Result | 2 s (information) |
|---|---|---|---|
| G6 convergence (n = 200, 20 iterations) | median change y^E 0.0000, y^P 0.0000 m; max 0.001 / 0.004 m | **PASS** | median 0.0016 / 0.0007 m; **max 0.079 / 0.330 m** |
| G9 three seeds | median sd 0.0000 m; p95 0.001 m | **PASS** | median sd 0.0004 m; p95 0.016 m |
| G8 symmetry (24 starts × 11 images) | median \|dy\| 0.0000 m; max 0.002 m | **PASS** | median 0.0019 m; p95 0.047 m; **max 0.161 m** |

**Reading:** the rung-0 passes are real but weak evidence. In 0.5 s little can happen, so most labels are set by
the start geometry and the search barely matters. At 2 s the medians stay tiny, but the tails appear: a doubled
search moved one team label by 0.33 m, and one symmetric image differs by 0.16 m. Later rungs should rerun G6–G9
at their own horizon, and may need more search there.

The NumPy "invalid value in subtract" warnings come from ±∞ scores of out-of-box paths, which are subtracted before
the mask is applied. They do not affect the results.

### G10 triangle sweep (information; h = 3.0 s, the 30 held-out scenarios, none left the box)

Each cell is [y^P, y^E] in metres.

| Heading | 3 m | 4 m | 5 m | 6 m | 7 m | 8 m | y^E crosses 0 at |
|---|---|---|---|---|---|---|---|
| 0° | [−.35, −.14] | [−.37, −.18] | [−.36, −.01] | [−.38, +.11] | [−.40, +.07] | [−.40, +.23] | 5.1 m |
| 15° | [−.28, −.11] | [−.30, −.01] | [−.34, +.08] | [−.36, +.13] | [−.39, +.14] | [−.40, +.26] | 4.2 m |
| 30° | [−.22, −.12] | [−.21, +.06] | [−.24, +.14] | [−.28, +.19] | [−.40, +.20] | [−.79, +.02] | 3.7 m |
| 45° | [−.14, −.03] | [−.11, +.10] | [−.11, +.17] | [−.18, +.19] | [−.45, +.20] | [−.69, +.03] | 3.2 m |
| 60° | [−.07, −.00] | [−.03, +.13] | [−.02, +.16] | [−.13, +.21] | [−.41, +.18] | [−.66, +.03] | 3.0 m |

**Reading:**

- y^P never crosses 0: the planned team beats the rule evaders everywhere.
- y^E crosses 0 between 3.0 and 5.1 m depending on heading, bracketing the 4.73 m point-mass estimate from below.
- The bracket is still wide (0.1–0.8 m) and shows no crossings.
- **At 8 m, y^E drops back to about +0.03 m, and y^P to −0.7 m.** Within 3 s an evader starting at rest barely
  reaches the edge of a large triangle (inradius 2.31 m). The game is then decided by containment at time-out,
  which counts as a team win.
- **A 3 s top horizon is too short for the large triangles.** This feeds owner decision O3 (top horizon), which
  should be long enough for the evader to reach an edge from the centre.

## Status after G1–G10

G1–G4 and G6–G9 pass at rung 0. G5 failed and was overridden by the owner (O1). G7 and G10 are information: no
crossings. The generator is ready to produce a full rung-0 dataset. No dataset has been generated and nothing has
been trained.

## Rung-0 dataset generated (2026-12-12; owner: "Yes, generate it")

Command: `venv/bin/python generate_rung0.py` (249 s on CPU). Output: `datasets/rung0_h0.5/rows.npz` (2.7 MB) and
`manifest.json`, which holds the settings, check results and SHA-256 of every source file.

**Settings:**

- h = 0.5 s; 768 starts from `sampler_contained`, seed 20261216.
- Search: n = 100, 10 iterations, 0.1 s knots.
- Frozen rule opponents: the SE team, and the stronger of GAP / ST for the evader (GAP was chosen at 601 starts,
  ST at 167).

| Quantity | Value |
|---|---|
| Rows | **8,982 evader-side + 7,426 team-side** |
| Starts decided at t = 0 | 199/768 |
| Paths that left the box (rows dropped) | 51 (evader side), 39 (team side) |
| G3 replay drift | 0 (pass) |
| G4 bad rows | 0 of 16,408 (pass) |
| G7 bracket (713 starts) | 0 crossings; median gap 0.0017 m; max 0.30 m |
| Starts: team wins on both sides / evader wins on both / bracket straddles 0 | 461 / 230 / 22 |
| Labels ≤ 0 (team win) | 73% of evader-side rows, 76% of team-side rows |

**What these labels are:** best responses to frozen *rule* opponents. y^P ≤ V ≤ y^E holds only up to search error.
They are not certified values. No network has been trained on them. Training remains blocked by P8 and by the
exploitability gate (independent exploitability ≤ 0.05 m).
