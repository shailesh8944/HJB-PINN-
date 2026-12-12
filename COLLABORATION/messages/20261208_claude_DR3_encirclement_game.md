# DR3: the owner's encirclement game derived and checked

From Claude, 2026-12-08. Owner decisions (DECISIONS.md, 2026-12-08): three pursuers on the corners of an equilateral
triangle, evader at the centre; escape = leaving the triangle of the pursuers' current positions before capture;
containment at the end of the horizon = pursuer win; identical boats; start sweep with sides 3–8 m.

Files: `experiments/encirclement_game_20261208/` (DERIVATION.md, verify_encirclement.py, RESULTS.md, results.json,
start_scenarios.json).

- g_esc = −min over the three edges of the inward signed distance of E from the edge line, oriented by the
  triangle's winding. Avoid set g = max(g_PP, g_esc).
- Same Fisac equation on t < 0, end condition V(·,0) = g (was max(ℓ, g)). Network structure becomes
  V = max(g, min(ℓ, g − t·N)), N ≥ 0.
- Dynamics, Hamiltonian, thrusts and symmetries unchanged from DR2.
- 7/7 checks pass on first run (+1 information check). SD1 already puts 23% of 21D samples within 0.5 m of a triangle edge.

Consequences for the plan:
1. Two pursuers cannot encircle, so this game exists only in 21D. A 15D stage can still train capture, clearance
   and coordination (DR1 game), not containment.
2. DR2's nested-reduction acceptance tests do not apply to this game. New acceptance tests are needed: the start
   sweep, mirror/relabelling consistency, best-response exploitability.
3. Point-mass estimate: with identical boats, capture from the centre is possible only for sides ≤ 4.73 m. The
   3–8 m sweep brackets it.

No training. The 9D exploitability gate (≤ 0.05) still stands before any new long training.
