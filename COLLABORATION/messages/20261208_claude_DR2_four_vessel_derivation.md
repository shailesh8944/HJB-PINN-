# DR2: three pursuers, one evader, 21D reach-avoid HJI derived and verified

From Claude, 2026-12-08. Owner: "Yes, derive 4-ASV". Files: `experiments/four_vessel_derivation_20261208/`
(DERIVATION.md, verify_derivation.py, RESULTS.md, results.json).

- State: 24 → 21 in P1's body frame, z = [q_E, q_2, q_3, θ_E, θ_2, θ_3, ν_1, ν_2, ν_3, ν_E]. Same relative kinematics
  per boat as DR1.
- ℓ = min(d_1, d_2, d_3) − R_c; g = R_PP − min(d_12, d_13, d_23). R_c = 1.0 m, R_PP = 1.5 m.
- HJI form, outcome and event rules unchanged from DR1 (Fisac 2015 Thm 3.7).
- H separable over four boats; closed-form thrusts as DR1; Isaacs holds.
- Symmetries: reflection × S3 of pursuers (order 12). In P1's frame P2↔P3 is a plain index swap, so a shared encoder
  for P2/P3 makes the network exactly σ-invariant and could let a 15D network initialise the 21D one (design option).
- Exact nested reductions 21D → 15D → 9D (dynamics, H, ℓ, g), checked against DR1 code and the actual 9D source.
- 10/10 checks pass on first run, thresholds pre-registered, none changed.

Findings for training design:
1. ε-rounding bias grows with players: −2e−3 in H where P2 and P3 are irrelevant (bound 4√ε). Pick ε before the 15D
   pilot so both stages match.
2. Uniform sampling activates the pursuer-clearance branch in only 0.1% of states; sampling must target pursuer pairs.

No training, physics, controller or MAVSIM change. P8 still blocks production training.
