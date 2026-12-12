# Training domain and state sampling for the 15D (2P1E) and 21D (3P1E) games

Claude, 2026-12-08, task SD1. This is a design plus a NumPy sampler. No training, physics, controller or MAVSIM code
was changed. The state layouts are those of DR1 (15D) and DR2 (21D). Section 6 fixes the pass criteria before the
checks are run; `RESULTS.md` holds the outcome.

## 0. Why the 9D sampler cannot be copied

The 9D sampler (`madr_3s_20261108/source/pilot_core.py: sample_states`) draws 50% of states uniformly over the box
and 50% as encounters at 0.8–6 m, then overwrites 25% with head-on cases. In 9D there is one distance, so an
encounter mixture alone covers the capture boundary.

With several pursuers, uniform sampling misses the parts of the equation that are new. DR2 W8 measured it: over a
28 m box the pursuer-clearance branch decides the terminal value in 0.1% of states. The capture band and the
kink surfaces, where two pursuers are equally close to E, also shrink as pursuers are added. `check_sampler.py`
reports the uniform baseline next to the designed sampler so the difference is measured, not assumed.

## 1. Domain box (the network's normalisation bounds)

Kept identical to 9D wherever the quantity exists in 9D, so a 9D model's input scaling carries over:

| Quantity | Bound | Count, 15D / 21D |
|---|---|---|
| Positions q_E, q_2 (, q_3) in P1's frame | ±15 m per coordinate | 4 / 6 |
| Relative headings θ_E, θ_2 (, θ_3) | [−π, π], encoded as cos, sin | 2 / 3 |
| Surge u, per boat | [−0.2, 1.2] m/s | 3 / 4 |
| Sway v, per boat | [−0.6, 0.6] m/s | 3 / 4 |
| Yaw rate r, per boat | [−1.5, 1.5] rad/s | 3 / 4 |
| Time-to-go | [0, T_stage] | 1 / 1 |

Worst-case speed inside the box is √(1.2² + 0.6²) = 1.342 m/s per boat, so two boats close at most at 2.683 m/s.
This is the reach bound used in §3 (component D).

## 2. Time and horizon

As in 9D (`train_section3.py`): a horizon ladder, with the current horizon ramping from the last accepted horizon to
the next one. Time-to-go is drawn uniformly in [0, current]. Per the project's finding that the residual alone does
not recover the value, each new second of horizon needs external labels before it is accepted. The ladder values and
the label generator are the next design item, not part of SD1.

## 3. State mixture (both 15D and 21D; N = number of pursuers)

Every component is built directly in P1's frame (P1 at the origin, heading 0). Pursuer roles are always chosen
uniformly from {P1, …, PN}, so no pursuer is favoured. Each sample is mirrored port/starboard with probability ½.
Positions outside the box are redrawn.

| Tag | Share | What it covers | How it is drawn |
|---|---|---|---|
| U | 20% | Whole domain, global coverage | Uniform over the box |
| C | 20% | Capture boundary ℓ ≈ 0 | Uniform, then E placed at R_c + U[−0.3, 2.0] m from a random pursuer |
| K | 20% | Clearance boundary g ≈ 0 | Uniform, then a random pursuer pair placed at R_PP + U[−0.3, 2.0] m. In half of these, E is also placed within R_c + U[0, 3] m of one of that pair (contested: capture and clearance both near) |
| E | 20% | Encounters, where coordination matters | E at a random point; each pursuer 2–10 m from E in a formation: ring, pincer, same lane, crossing or random (equal shares) |
| Q | 10% | ℓ kink surfaces | E at distance d ∈ U[R_c, 8] from one pursuer and d + U[−0.3, 0.3] from another. In 21D, half of these put all three pursuers within that band |
| S | 5% | Reflection-fixed configurations (head-on ties found in 9D) | All boats on P1's x-axis, headings 0 or π, v = r = 0 |
| D | 5% | Reduction region (one pursuer cannot matter) | The other boats within a 4 m cluster; one random pursuer placed farther than R + 2.683·T_stage from every boat, with R = R_c to E and R_PP to the pursuers. Only possible inside the box for short horizons, so this share is 0 when it cannot be placed, and the sample is redrawn as U |

**Velocities**, per sample and as in 9D: half drawn uniformly from the box, half from the operating range (u, v × 0.6;
r × 0.4), and a quarter of the operating half start at rest.

**Label (teacher) states** are a separate, interior sampler: the same mixture with positions inside ±9 m and
operating-range velocities, so that teacher rollouts stay in the domain (9D used the same idea in `target_states`).

## 4. What is not decided here

- How labels are generated: a joint team best response against one evader. That is the next design item.
- Loss weights between residual and labels.
- The holdout scenario matrix. Its formation families (ring, pincer, same lane, crossing, one pursuer disabled) are
  the E-component families here. A whole family must be held out from training, per three_pursuer_plan §3.

## 5. Implementation

`sampler.py`: `sample_states(n, npurs, rng, t_stage=3.0, interior=False)` returns (z, tags) in the DR1/DR2 layout for
npurs = 2 or 3. `check_sampler.py` runs §6 using DR1's and DR2's ℓ, g and 21D dynamics as references.

## 6. Pass criteria (fixed before running), each for 15D and 21D, n = 200,000

"Band" means within 0.5 m of a boundary. d₍₁₎ ≤ d₍₂₎ ≤ d₍₃₎ are the sorted pursuer–evader distances.

| ID | Check | Pass if |
|---|---|---|
| S1 | Validity | All finite and inside the box; angles in [−π, π]; shape (n, 15) or (n, 21) |
| S2 | Capture band: \|ℓ\| ≤ 0.5 | ≥ 15% of samples |
| S3 | Clearance band: \|g\| ≤ 0.5 | ≥ 15% |
| S4 | Contested: \|g\| ≤ 0.5 and ℓ ≤ 3 | ≥ 5% |
| S5 | Kink: d₍₂₎ − d₍₁₎ ≤ 0.3 and d₍₁₎ ≤ 8; in 21D also three-way d₍₃₎ − d₍₁₎ ≤ 0.3 | ≥ 10%; three-way ≥ 2% |
| S6 | Pursuer balance: share of samples where each pursuer is closest to E | each within 1/N ± 0.05 |
| S7 | Symmetry of the distribution: two-sample KS tests of Y_E vs −Y_E and θ_E vs −θ_E (reflection), and in 21D (d_2, d_12, θ_2, u_2) vs (d_3, d_13, θ_3, u_3) (P2↔P3 swap) | every p > 0.001 |
| S8 | Global coverage: each coordinate's sample min and max lie within 5% of the box width of its bounds; U share | all coordinates; U ≥ 19% |
| S9 | Reduction tags (D): the far pursuer is beyond the reach bound from every boat at T_stage = 3 s | 100% of D samples |
| S10 | Label states: 3 s RK4 rollouts (dt 0.02) under random time-varying thrust in U for every boat, using the DR2/DR1 dynamics | ≥ 95% stay inside the box |

The uniform-only baseline is reported for S2–S5 for comparison. It is not a pass criterion.

## 7. Revision 1 (after the first run; criteria unchanged)

The first run (`results_run1.json`) failed S2 and S3 in both games and S6 in both games. All other checks passed. The
pass criteria were not changed. Two design errors were fixed, and the checks were re-run once:

1. **Band width (S2, S3).** C and K spread samples over R + [−0.3, 2.0] m, but the band counts only ±0.5 m, so at most
   about a third of those samples could land in it. Now R + [−0.5, 1.0]. Farther states are still covered by U and E.
2. **P1 was favoured (S6: 55/45 in 15D, 40/30/30 in 21D).** Two causes. U was uniform in P1's frame, so P1 sat at the
   centre of every scene. The box test was applied only in P1's frame, which rejects scenes where P1 is on the
   edge. Now U draws every boat i.i.d. in a world square of half-width 0.75 × box, and a scene is accepted only if it
   fits the box **in every pursuer's frame**. The whole sampler is then exchangeable in the pursuers by construction.

The consequence of (2) for training: the network is trained only on scenes that fit the box from every pursuer's
point of view. Evaluation states must satisfy the same rule, or they are out of distribution.
