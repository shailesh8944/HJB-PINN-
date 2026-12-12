# Three pursuers, one evader: the 21D reach-avoid HJI game

Claude, 2026-12-08, task DR2. This is a derivation only. No training, physics, controller or MAVSIM code was changed.
It extends DR1 (`experiments/three_vessel_derivation_20261207/DERIVATION.md`), whose conventions, plant, outcome
functional and HJI form carry over unchanged. Only what is new for a third pursuer is derived here. Every numbered claim
is checked by `verify_derivation.py`. Section 9 fixes each check's pass threshold before the first run; `RESULTS.md`
holds the outcome.

Sources:
- The 9D game: `experiments/madr_3s_20261108/source/{config,hydrodynamics,vessel_dynamics}.py` (executed by the checks).
- The 15D game: DR1. Its model functions are loaded from DR1's `verify_derivation.py` and used as the reference.
- Reach-avoid theory: Fisac, Chen, Tomlin, Sastry, HSCC 2015, arXiv:1410.6445 (Eq. 4, Eqs. 16, Thm 3.7 / Eq. 17). The
  theorem allows a single target function ℓ and a single constraint function g; for several pursuers they are built
  as a min and a max (§3), which keeps the theorem's assumptions (both Lipschitz).

## 0. Conventions (as DR1 §0)

- t ∈ [−T, 0], t = −(time-to-go); V > 0 means the evader keeps clear, V ≤ 0 means capture is guaranteed.
- The pursuers P1, P2, P3 are one team (Fisac's minimising player I); the evader E maximises.
- All four boats share the frozen no-Coriolis plant and the same thrust ellipse U (DR1 §1). Per-boat calibration
  comes later.
- R_c = 1.0 m (capture), R_PP = 1.5 m (pursuer–pursuer clearance), centre to centre, owner-confirmed 2026-12-08.

## 1. State: 24 → 21

Four planar rigid bodies have 4 × 6 = 24 states; removing SE(2) (translation and rotation) leaves 21, which is the
minimum. As in DR1, everything is expressed in P1's body frame. For j ∈ {E, 2, 3}:

    q_j = R(ψ₁)ᵀ (p_j − p₁) ,     θ_j = wrap(ψ_j − ψ₁)

    z = [ X_E, Y_E, X_2, Y_2, X_3, Y_3, θ_E, θ_2, θ_3, u_1, v_1, r_1, u_2, v_2, r_2, u_3, v_3, r_3, u_E, v_E, r_E ]
          0    1    2    3    4    5    6    7    8    9    10   11   12   13   14   15   16   17   18   19   20

Every non-reference boat obeys the same relative kinematics as in DR1, because the derivation there never used which
boat j was:

    Ẋ_j = u_j cos θ_j − v_j sin θ_j − u_1 + r_1 Y_j
    Ẏ_j = u_j sin θ_j + v_j cos θ_j − v_1 − r_1 X_j          j ∈ {E, 2, 3}
    θ̇_j = r_j − r_1
    ν̇_k = f₀(ν_k) + G τ_k                                    k ∈ {1, 2, 3, E}

The network input is 22 values (z and t), or 25 if each of the three angles is entered as its cos and sin.

**Claim E1.** These equations equal the global four-boat dynamics in P1's frame (W1 symbolic, W2 rollouts).

## 2. Distances

    d_i  = |q_E − q_i|      (pursuer i to E; q_1 = 0)           i = 1, 2, 3
    d_ij = |q_i − q_j|      (pursuer pair; d_12 = |q_2|, d_13 = |q_3|, d_23 = |q_2 − q_3|)

## 3. Target and constraint

    ℓ(z) = min(d_1, d_2, d_3) − R_c                target:      ℓ ≤ 0  ⇔ some pursuer has captured E
    g(z) = R_PP − min(d_12, d_13, d_23)           constraint:  g ≤ 0  ⇔ every pursuer pair is clear

g = max over pairs of (R_PP − d_ij), so g ≤ 0 exactly when all three pairs are clear and g > 0 when any one pair is
too close. Both are minima/maxima of Lipschitz functions, so they are Lipschitz, as Fisac Thm 3.7 requires.

**Claim E2.** ℓ and g computed from z equal the same quantities computed from the world positions of the four boats
(W7b).

## 4. Outcome, recursion and the HJI equation (unchanged from DR1 §4–5)

    𝒱 = min_{s ∈ [t, 0]} max{ ℓ(z(s)), max_{r ∈ [t, s]} g(z(r)) }
    V(z, h) = max{ g(z), min{ ℓ(z), V(z(dt), h − dt) } } ,      V(z, 0) = max{ ℓ(z), g(z) }
    max{ min{ ∂_t V + H(z, ∇V), ℓ(z) − V },  g(z) − V } = 0

These do not depend on how many pursuers there are; the third pursuer only enters through ℓ, g and H. The event rules
of DR1 §4 carry over: capture at the same instant as any pair violation counts as no capture; ℓ = 0 is capture and
g = 0 is clear; a violation after capture is irrelevant; the evader may try to make any two pursuers collide.

## 5. Hamiltonian and optimal controls

Each boat's thrust still enters only its own ν̇_k, so H separates into one term per boat:

    H(z, p) = p·f₀(z) + Σ_{i=1,2,3} [ FMAX·c_{i,0} − ρ(c_i) ] + [ FMAX·c_{E,0} + ρ(c_E) ]
    c_k = ( p_{u_k}/M11 , (M22 p_{r_k} − M23 p_{v_k})/Δ ) ,      ρ(c) = √(σ₀c₀² + σ₁c₁²)

    pursuer i:  τ_i* = ( FMAX − σ₀c_{i,0}/ρ_i , −σ₁c_{i,1}/ρ_i )
    evader:     τ_E* = ( FMAX + σ₀c_{E,0}/ρ_E , +σ₁c_{E,1}/ρ_E )

**Claim E3.** H is separable, so H⁺ = H⁻ and the Isaacs condition holds; the closed form matches brute force over the
four ellipses; the optimal thrusts stay inside the two-thruster diamond (W4).

**Rounding.** With the 9D ε-rounded norm, each player's term deviates by at most √ε = 1e−3 from the exact ellipse
value (DR1 §6). With four players the bound is 4√ε. Where both P2's and P3's costates are near zero (both far away),
H carries about −2e−3, i.e. roughly 2 mm of V per second of horizon. Still far below the 0.05 m gates, but it grows
with the number of pursuers, which favours a smaller ε or the exact norm with a guarded gradient in the 21D trainer.

## 6. Symmetries

**S, port/starboard reflection.** Flips Y_E, Y_2, Y_3, θ_E, θ_2, θ_3, every v and r, and every τ_r. ℓ and g are
unchanged, so V(Sz) = V(z).

**σ, swapping P2 and P3.** In P1's frame this is a plain index permutation: (q_2, θ_2, ν_2) ↔ (q_3, θ_3, ν_3). It is
linear, σ∘σ = id, and it maps the dynamics onto themselves with τ_2 ↔ τ_3.

**Π, exchanging P1 and P2.** Re-express the state in P2's frame (DR1 §7, now carrying P3 along):

    q'_E = R(θ₂)ᵀ (q_E − q_2) ,  q'_2 = −R(θ₂)ᵀ q_2 ,  q'_3 = R(θ₂)ᵀ (q_3 − q_2)
    θ'_E = wrap(θ_E − θ₂) ,      θ'_2 = wrap(−θ₂) ,    θ'_3 = wrap(θ_3 − θ₂)
    (ν₁, ν₂) → (ν₂, ν₁)

σ and Π generate all 6 permutations of the three pursuers (the group S3): σΠ is the 3-cycle, (σΠ)³ = id. With S
that gives a symmetry group of order 12, against 4 in 15D.

**Consequence for the network.** P1 is special only because it owns the reference frame. P2 and P3 enter
symmetrically, so the network can be built to be exactly invariant under σ (for example a shared encoder for the
(q_j, θ_j, ν_j) blocks of P2 and P3, summed). That same encoder accepts one or two non-reference pursuers, which is the
route to initialising the 21D network from a trained 15D one. This is a design option, not tested here.

**Claim E4.** Dynamics are equivariant and ℓ, g, H invariant under S and σ; Π and σ are involutions, (σΠ)³ = id, ℓ
and g are invariant under Π, and Π maps trajectories to trajectories (W5, W6).

## 7. Nested reductions

**21D → 15D.** The 15 states [X_E, Y_E, X_2, Y_2, θ_E, θ_2, ν₁, ν₂, ν_E] evolve independently of P3, and their
right-hand side is exactly DR1's 15D model. With P3's costate entries zero, H₂₁ = H₁₅ exactly.

**21D → 9D.** Likewise the P1–E states reproduce the actual 9D source `drift0` + G·τ, and with P2's and P3's costates
zero, H₂₁ = H₉.

**Target and constraint.** If P3 is farther than any capture or clearance distance, min(d_1, d_2, d_3) = min(d_1, d_2)
and the pairs (1,3), (2,3) do not bind, so ℓ₂₁ = ℓ₁₅ and g₂₁ = g₁₅.

**Claim E5.** All three hold to machine precision (W3a, W3b, W3c). Together they mean the 21D equation restricted to
states where P3 cannot affect the game within the horizon is the 15D equation. At the value level this gives the
acceptance tests for a trained 21D network: V₂₁ = V₁₅ when P3 cannot reach anyone within T (worst-case speed bound),
and usually V₂₁ ≤ V₁₅ when P3 is merely present (an extra pursuer usually helps the team; see the caveat below).

**Caveat (new in 21D, and already present in 15D).** "An extra pursuer can only help" is not automatic in a
reach-avoid game: the extra pursuer adds two new pairs that must stay clear, and the evader may exploit that. V₂₁ ≤ V₁₅
holds when P3 can always stay away from P1 and P2 (e.g. P3 far away and able to idle); it is a test, not a theorem, in
crowded configurations.

## 8. Value structure

Unchanged from DR1 §9: V(z, t) = max{ g(z), ℓ(z) + t·N(z, t) }, N ≥ 0. The structure is algebraic in (ℓ, g, N) and
does not depend on the dimension; W8 re-runs the DR1 V8 check with the 21D ℓ and g on random states.

Kinks are more numerous than in 15D: ℓ is non-smooth where E is equidistant from two or three pursuers, and g where
the closest pair changes. These are the expected failure surfaces to test after training.

## 9. Verification checks (pass thresholds fixed before running)

Convergence criteria from DR1 §10 are used from the start for rollout checks.

| ID | Check | Pass if |
|---|---|---|
| W1 | Symbolic: P1-frame derivative of a generic boat j minus the §1 formula (applies to E, 2, 3) | SymPy gives exactly 0 |
| W2 | Global four-boat RK4 rollout (20 s, random time-varying controls in U) vs 21D RK4 rollout | error < 1e−6 at dt 0.01 and falls > 10× when dt is halved |
| W3a | 21D right-hand side restricted to the 15 DR1 states vs DR1 `f15`; restricted to the 9 P1–E states vs the actual 9D `drift0` + G·τ (20,000 random states and controls) | < 1e−12 for both |
| W3b | H₂₁ with P3 costate = 0 vs DR1 `H15`; with P2 and P3 costate = 0 vs H₉ from the 9D source (exact norm) | < 1e−12 for both |
| W3c | ℓ₂₁, g₂₁ vs DR1 ℓ₁₅, g₁₅ with P3 placed ≥ 100 m away | exactly 0 |
| W4 | Closed-form H vs brute force over four ellipse boundaries (3000 points each); min-max vs max-min on a 24⁴ grid; optimal thrusts inside the diamond; ε-rounding deviation | H error < 1e−4; gap < 1e−10; violation ≤ 1e−9 N; deviation ≤ 4√ε |
| W5 | Reflection S: f(Sz, Sτ) = S f(z, τ); ℓ, g, H invariant | < 1e−12 |
| W6 | σ: involution, f equivariant, ℓ/g/H invariant. Π: involution, ℓ/g invariant, rollout equivariance. (σΠ)³ = id | < 1e−12 for exact identities; rollout as W2 |
| W7 | (a) recursion = outcome functional on 10,000 random paths and the DR1 event cases; (b) ℓ, g from z vs from world positions on 20,000 random four-boat scenes, half placed near the R_c / R_PP boundaries | (a) exact; (b) < 1e−12 and identical signs |
| W8 | Value structure with the 21D ℓ, g: terminal, bounds, completeness | exact (as DR1 V8) |

## 10. Open items

1. The DR1 open items still apply: ExactBC comparison of §8, domain and sampling design, the pairwise baseline.
2. Baseline for 21D: three copies of the 9D network and, once trained, the 15D network applied to each pursuer pair.
3. Decide whether to build σ-invariance into the network (§6), which also enables 15D → 21D initialisation.
4. The ε-rounding bias grows with the number of pursuers (§5); pick ε before the 15D pilot so both stages match.
