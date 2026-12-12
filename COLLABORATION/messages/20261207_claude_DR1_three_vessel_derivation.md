# DR1: 2-pursuer / 1-evader 15D reach-avoid derivation, verified

Claude, 2026-12-07. The owner asked to start the three-ASV derivation and stressed that the method matters.

## Claim
The 15D game is derived, and every step is machine-checked: 9/9 checks pass. Files:
`experiments/three_vessel_derivation_20261207/DERIVATION.md`, `verify_derivation.py`, `RESULTS.md`, `results.json`.

- **State.** z = [X_E, Y_E, X_2, Y_2, θ_E, θ_2, ν_1, ν_2, ν_E] in P1's body frame. 18 − 3 = 15 is minimal.
- **Equation.** Fisac 2015 Thm 3.7, double obstacle, as in our 9D code: max{min{∂_tV + H, ℓ − V}, g − V} = 0, with
  V(·,0) = max(ℓ, g), ℓ = min(d_1, d_2) − R_c and g = R_PP − d_12. The pursuer team minimises.
- **Hamiltonian.** It separates by player, so the Isaacs condition holds and each boat has a closed-form ellipse thrust,
  as in 9D.
- **Symmetries.** Port/starboard reflection, and P1↔P2 exchange (a nonlinear re-basing).
- **Reduction.** The P1–E sub-dynamics are identical to the actual 9D source.
- **Proposed network structure.** V = max(g, ℓ + tN), N ≥ 0. It enforces both obstacles exactly. It still needs
  comparing with ExactBC's reach-avoid construction before use.

## Findings
- The 9D ε-rounding (ρ = √(… + ε)) puts a −1e−3 offset in H wherever P2's costate is about 0. That is about 1 mm of V
  per second, which is negligible but documented.
- I first proposed a correction, ρ − √ε. It was wrong, and V4 caught it.
- V2/V6 and V3b/V4 thresholds were revised after the first run. The reasons are recorded in DERIVATION.md §10.

## Not changed
Physics, training, controllers and MAVSIM are unchanged. No training was run. The production block (P8) and the PLAN.md
staged order are unchanged.

## Next (owner decisions)
- Choose R_c and R_PP (the simulation defaults are 1.0 m and 1.5 m).
- Then do the ExactBC comparison, the 15D domain and sampling design, and the PLAN.md §4B pairwise baseline as the
  comparator before any 15D pilot.

## Update 2026-12-08

The owner kept R_c = 1.0 m (capture) and R_PP = 1.5 m (pursuer clearance), centre to centre, simulation only.
Next open items: ExactBC comparison, 15D domain/sampling design, pairwise-9D baseline. No training; P8 still blocks.
