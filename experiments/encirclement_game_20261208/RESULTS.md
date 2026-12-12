# DR3 encirclement game: check results (2026-12-08)

Command: `venv/bin/python verify_encirclement.py` (about 1.5 s). It loads the DR2 21D model and the SD1 sampler.
Seed 20261209. All checks passed on the first run; no criterion was changed. The 30 start states are in
`start_scenarios.json`.

| ID | Result | Value | What it shows |
|---|---|---|---|
| X1 | PASS | 0 of 200,000 sign errors; distance error 4.6e−15 | g_esc ≤ 0 exactly when E is inside the pursuers' triangle, including 1e−3 m from an edge; inside, −g_esc is the distance to the nearest edge |
| X2 | PASS | 1.6e−13 | g_esc is unchanged by mirroring and by any relabelling of the pursuers, and matches the world-frame computation |
| X3 | PASS | 1.6e−6 per 1e−6 m step | No jump when the pursuers pass through a straight line (the triangle flips orientation) |
| X4 | PASS | 0 mismatches; 7/7 cases | The recursion with end condition V = g equals the outcome rule. Containment at the end is a pursuer win; escape before or at the same instant as capture, or at the final instant, is an evader win; capture while contained is a pursuer win |
| X5 | PASS | 3.6e−15 | V = max(g, min(ℓ, g − t·N)) gives V = g at the end, stays between g and max(ℓ, g), and can represent every admissible value |
| X6 | PASS | 0.32 of the bound | g_esc is Lipschitz with the predicted bound wherever the pursuers are clear |
| X7 | PASS | 1.8e−15; 0 out of box | The 30 triangle starts (side 3–8 m, evader heading 0–60°) have the predicted ℓ, g_PP, g_esc; relabelling by 120° changes nothing; all fit the training box from every pursuer's point of view |
| X8 | info | | Of the SD1 21D samples, 19.3% have E inside the triangle, 22.9% are within 0.5 m of an edge, and 17.2% are inside with the pursuers clear. SD1 already covers the escape band reasonably, so no sampler revision is needed yet |

## What this establishes and what it does not

**Established:** an escape function that is exact, continuous, symmetric and Lipschitz; the outcome and event rules for
"escape or be contained"; the recursion and end condition V(·,0) = g; a network structure that enforces the end
condition and bounds for any weights; 30 verified start states.

**Not established:**
- The continuous-time equation with the new end condition is argued from Fisac's theorem, not proved separately.
- Whether the evader can escape from any of the starts. The 4.73 m threshold is a point-mass estimate only.
- That a network can learn this value.
- Acceptance tests for a trained network: DR2's nested reductions no longer apply to this game, so new ones are
  needed (DERIVATION.md §6).
