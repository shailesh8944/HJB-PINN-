# DR2 verification results (2026-12-08)

Command: `python3 verify_derivation.py`. It takes about 30 s on the CPU (system Python, NumPy, SymPy 1.13.3). It executes
the actual 9D source and loads DR1's 15D model functions as references. The output is `results.json`. Seed 20261208;
R_c = 1.0 m, R_PP = 1.5 m (owner-confirmed). All 10 checks passed on the first run; no threshold was changed.

| ID | Result | Value | What it shows |
|---|---|---|---|
| W1 | PASS | 0 residual terms | The relative kinematics of a generic boat j are exact (symbolic), so they hold for E, P2 and P3 |
| W2 | PASS | 2.7e−8 at dt 0.01, 1.7e−9 at dt 0.005 (ratio 16.0) | Global four-boat rollouts and 21D rollouts agree up to RK4 error |
| W3a | PASS | 0.0 | The 21D model restricted to 15 states is DR1's 15D model; restricted to 9 states it is the actual 9D source |
| W3b | PASS | 5.7e−14 | H₂₁ with P3's costate 0 equals H₁₅; with P2's and P3's costates 0 it equals H₉ |
| W3c | PASS | 0.0 | With P3 far away, ℓ and g reduce exactly to the 15D ones |
| W4 | PASS | 1.8e−6 | Closed-form H matches brute force over four ellipses; min-max = max-min (gap 0), so the Isaacs condition holds; thrusts stay inside the diamond. ε-rounding moves H by up to 2.0e−3, and by −2.0e−3 on average where P2 and P3 are irrelevant |
| W5 | PASS | 0.0 | Port/starboard reflection symmetry |
| W6 | PASS | 4.3e−14; rollout ratio 16.0 | P2↔P3 swap and P1↔P2 exchange are symmetries; together they generate all 6 pursuer permutations ((σΠ)³ = id) |
| W7 | PASS | 0 mismatches; 6/6 cases; 5.3e−15 vs world | Event rules unchanged; ℓ and g from the 21D state equal the world-frame distances, with identical signs even 1e−9 m from the boundaries |
| W8 | PASS | 5.3e−15 | The value structure V = max(g, ℓ + tN) works unchanged with the 21D ℓ and g |

## Finding for the training design

In W8, states were drawn uniformly over a 28 m box. The pursuer clearance constraint was the active branch (g > ℓ) in
only 0.1% of them. Uniform sampling would leave the pursuer-collision part of the equation almost untrained, so the
15D and 21D domain designs need deliberate sampling near pursuer pairs. This goes into the domain-design open item.

## What this does and does not establish

**Established:** the 21D state and dynamics; ℓ and g for three pursuers; the unchanged reach-avoid HJI and event
rules; the separable Hamiltonian, Isaacs condition and closed-form thrusts for four boats; the order-12 symmetry group;
exact nested reductions 21D → 15D → 9D for dynamics, Hamiltonian, ℓ and g.

**Not established:** that a network can learn this value; training domain and sampling; behaviour at the kink
surfaces; the value-level claims V₂₁ = V₁₅ (P3 out of reach) and V₂₁ ≤ V₁₅ (P3 present), which are acceptance tests for
trained networks; anything about hardware.
