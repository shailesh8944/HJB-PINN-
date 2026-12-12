# DR1 verification results (2026-12-07)

Command: `python3 verify_derivation.py`. It runs in about 15 s on the CPU with system Python, NumPy and SymPy 1.13.3,
and executes the actual 9D source in `madr_3s_20261108/source`. The output is `results.json`. The seed is 20261207,
and the radii are R_c = 1.0 m and R_PP = 1.5 m (owner-confirmed 2026-12-08, simulation only).

| ID | Result | Value | What it shows |
|---|---|---|---|
| V1 | PASS | 0 residual terms | The 15D kinematics are the exact P1-frame derivative of the global kinematics (symbolic) |
| V2 | PASS | 3.1e−8 at dt 0.01, 1.9e−9 at dt 0.005 (ratio 16.0) | Global three-boat rollouts and 15D rollouts agree up to RK4 error |
| V3a | PASS | 0.0 | The 15D P1–E sub-dynamics are identical to the 9D source (drift and thrust) |
| V3b | PASS | 2.8e−14 | With P2's costate set to 0, H₁₅ equals H₉. The 9D ε-rounding adds exactly −√ε = −1e−3 |
| V4 | PASS | 1.1e−6 | The closed-form H matches brute force over three ellipses. Min-max equals max-min (gap 0), so the Isaacs condition holds. Optimal thrusts stay inside the thruster diamond. The rounding deviation is ≤ 1.05e−3 |
| V5 | PASS | 0.0 | Port/starboard reflection: the dynamics are equivariant and ℓ, g, H are invariant |
| V6 | PASS | 7.1e−15; rollout ratio 16.1 | The P1↔P2 exchange is an involution, leaves ℓ and g invariant, and maps trajectories to trajectories |
| V7 | PASS | 0 mismatches in 10,000 paths; 6/6 event cases | The recursion equals the Fisac Eq. 4 outcome. Simultaneous capture and violation counts as not captured; a violation after capture is ignored; ℓ = 0 is capture and g = 0 is clear |
| V8 | PASS | 8.9e−16 | V = max(g, ℓ + tN) is exact at the terminal time, satisfies V ≥ g and V ≤ max(ℓ, g), and can represent every admissible value |

Two thresholds were revised after the first run: V2/V6 (to a convergence criterion) and V3b/V4 (my ρ − √ε proposal
was wrong). The reasons are in DERIVATION.md §10.

## What this does and does not establish

**Established:**
- the 15D state and dynamics;
- the double-obstacle HJI equation (form taken from Fisac Thm 3.7, matching our 9D convention);
- the separable Hamiltonian, the Isaacs condition and the closed-form team and evader thrusts;
- the event rules;
- the two symmetries;
- the exact reduction to the existing 9D game;
- a value structure that enforces both obstacles by construction.

**Not established:**
- that a network can learn this value;
- the training domain and sampling;
- behaviour at the kink surfaces, where E is equidistant from both pursuers or the constraint becomes active;
- a comparison with ExactBC's reach-avoid construction;
- anything about hardware, hull geometry or calibration.
