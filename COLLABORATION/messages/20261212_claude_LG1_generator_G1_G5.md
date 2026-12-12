# LG1 generator built; G1-G4 pass, G5 fails (Claude, 2026-12-12)

Owner: "Yes, build it". Folder: `experiments/lg1_generator_20261212/` (generator.py, checks.py, g2_9d_side.py,
RESULTS.md). Generator only: no training, no network, and no physics, controller or MAVSIM change.

- The NumPy 21D generator follows LG1: recursion score, y^E / y^P best responses, 0.1 s knots, cyclic + joint team
  search, suffix rows before k*, replay in a batch of one, and rows dropped from paths that leave the box.
- Rung-0 opponents changed from pairwise 9D to rules, per TH1-TH3: the frozen team is SE; the frozen evader is the
  stronger of GAP/ST per start. Opponents are pluggable.
- Checks:
  - G1 PASS (exact).
  - G2 PASS: 2.2e-8 m vs the real 9D torch source. That source must run in its own process because DR1's numpy
    shim replaces torch.
  - G3 PASS (0 drift).
  - G4 PASS (0 bad rows).
  - **G5 FAIL**: median 0.043 m, but p95 0.177 m > 0.15 m. The knot labels are better than per-step at 72/96
    start-sides, and 40 iterations give the same p95. So the failure is mostly per-step under-optimisation, but the
    verdict stands. O1 is an owner decision.
- Rung-0 trial (0.5 s, 64 SD1 starts): 0.32 s per start on CPU; no crossings.
- 52/64 SD1 starts are already decided at t = 0. Recommend a containment-targeted sampler share (needs owner
  approval).
- Not run: G6, G8, G9, G10. No full rung dataset was generated.

## Addenda (same day)

- O1: the owner accepted 0.1 s knots. The G5 override is recorded in DECISIONS.
- G5 diagnosis:
  - The whole G5 tail is on the team side. All 10 differences above 0.15 m are knots-better, which means a
    per-step search failure, since knot plans are a subset of per-step plans.
  - Larger per-step noise did not help.
  - Details in RESULTS.md.
- Sampler (owner approved):
  - `sampler_contained.py` mixes 70% T starts (E inside, pursuers clear) with 30% SD1.
  - C1-C6 pass. Decided at t = 0: 17/64 in the trial (was 52/64).
- G6/G8/G9 (owner: "Yes, run them"):
  - All pass at rung 0 (0.5 s), with medians around 0.0000 m. This is weak evidence, since little can happen in
    0.5 s.
  - At 2 s (information) the medians stay tiny but the tails grow: G6 max 0.33 m, G8 max 0.16 m.
  - Rerun G6-G9 at each later rung.
- G10 at 3 s:
  - y^P < 0 everywhere. y^E crosses 0 at 3.0-5.1 m, depending on heading. No crossings.
  - At 8 m the evader cannot reach an edge within 3 s, so containment at time-out decides the game. A 3 s top
    horizon is too short (feeds O3).
- Rung-0 dataset (owner: "Yes, generate it"):
  - `datasets/rung0_h0.5/`: 768 starts at 0.5 s, 8,982 evader-side + 7,426 team-side rows.
  - G3 drift 0; G4 0 bad rows.
  - G7: 0 crossings, median gap 0.0017 m, max 0.30 m.
  - The manifest has the settings and source hashes.
  - Not trained on (P8 and the gate still apply).
