# Two pursuers, one evader: the 15D reach-avoid HJI game

Claude, 2026-12-07, task DR1. This is a derivation only. No training, physics, controller or MAVSIM code was changed.
Every numbered claim below is checked by `verify_derivation.py`. Section 10 lists each check with its pre-registered
pass threshold; `RESULTS.md` holds the outcome.

Sources:
- The 9D game: `experiments/madr_3s_20261108/source/{config,hydrodynamics,vessel_dynamics}.py`.
- The reach-avoid theory: Fisac, Chen, Tomlin, Sastry, *Reach-Avoid Problems with Time-Varying Dynamics, Targets and
  Constraints*, HSCC 2015, arXiv:1410.6445. Eq. (4) is the outcome, Eqs. (16) the Hamiltonians, and Thm 3.7 / Eq. (17)
  the variational inequality; these were read from the arXiv v2 full text.

## 0. Conventions (identical to the 9D code)

- Time: t ∈ [−T, 0], where t = −(time-to-go). The terminal condition is at t = 0, and the equation is solved backward
  in time.
- Sign of V: V > 0 means the evader keeps clear; V ≤ 0 means capture is guaranteed.
- Player names: the pursuers P1 and P2 form a team, which is Fisac's player I (the minimiser, the one trying to reach
  the target). The evader E is player II (the maximiser).
- The three boats share the frozen no-Coriolis Sookshma plant. That is an assumption to replace with per-boat
  calibration later (PLAN.md §E).

## 1. One boat

For boat k ∈ {1, 2, E}, the pose is η_k = (x_k, y_k, ψ_k) and the body velocity is ν_k = (u_k, v_k, r_k).

    ẋ_k = u_k cos ψ_k − v_k sin ψ_k ,   ẏ_k = u_k sin ψ_k + v_k cos ψ_k ,   ψ̇_k = r_k
    M ν̇_k = −D(ν_k) + (τ_u,k , 0 , τ_r,k)ᵀ          (no Coriolis; D = theta_anneal damping, hydrodynamics.py)
    ⇒  ν̇_k = f₀(ν_k) + G τ_k ,   G = [[1/M11, 0], [0, −M23/Δ], [0, M22/Δ]],   Δ = M22·M33 − M23·M32

The input set U is the ellipse inscribed in the two-thruster diamond, with centre (FMAX, 0) and semi-axes
α_u = FMAX/√2 and α_r = ARM·FMAX/√2. All three boats have the same U.

## 2. Removing translation and rotation: 18 → 15 states

The game does not change if the whole scene is translated or rotated, so we express everything in P1's body frame. Let
R(ψ) be the planar rotation matrix and J = [[0, −1], [1, 0]]. For j ∈ {E, 2}:

    q_j = R(ψ₁)ᵀ (p_j − p₁)          (position of j in P1's body frame)
    θ_j = wrap(ψ_j − ψ₁)

The state vector, with its index layout, is:

    z = [ X_E, Y_E, X_2, Y_2, θ_E, θ_2, u_1, v_1, r_1, u_2, v_2, r_2, u_E, v_E, r_E ]      (15)
          0    1    2    3    4    5    6    7    8    9    10   11   12   13   14

Differentiating, and using d/dt R(ψ₁)ᵀ = −r₁ J R(ψ₁)ᵀ and R(ψ₁)ᵀ R(ψ_j) = R(θ_j):

    q̇_j = R(θ_j) (u_j, v_j)ᵀ − (u_1, v_1)ᵀ − r_1 J q_j

Written out in components:

    Ẋ_j = u_j cos θ_j − v_j sin θ_j − u_1 + r_1 Y_j
    Ẏ_j = u_j sin θ_j + v_j cos θ_j − v_1 − r_1 X_j
    θ̇_j = r_j − r_1
    ν̇_k = f₀(ν_k) + G τ_k            (k = 1, 2, E)

18 − 3 = 15 is the minimum: three planar rigid bodies modulo SE(2). The network input is 16 values (z plus t). If each
angle is entered as its cos and sin, as in 9D, that becomes 18 features.

**Claim D1.** These equations equal the global three-boat dynamics transformed into P1's frame. Checked symbolically
(V1) and with rollouts (V2).

## 3. Target and constraint (Fisac's convention: ≤ 0 means "inside")

    d_1 = |q_E|                (P1 to E)
    d_2 = |q_E − q_2|          (P2 to E)
    d_12 = |q_2|               (P1 to P2)

    ℓ(z) = min(d_1, d_2) − R_c        target:      ℓ ≤ 0  ⇔ either pursuer has captured E
    g(z) = R_PP − d_12                constraint:  g ≤ 0  ⇔ the pursuers are clear of each other

R_c (capture radius) = 1.0 m and R_PP (pursuer–pursuer clearance) = 1.5 m, owner-confirmed 2026-12-08 (simulation
only). These are centre-distance approximations. A swept-hull test comes later (PLAN.md §5).

## 4. Outcome and value (Fisac Eq. 4 and Eq. 7)

    𝒱(z, t; τ₁τ₂(·), τ_E(·)) = min_{s ∈ [t, 0]} max{ ℓ(z(s)),  max_{r ∈ [t, s]} g(z(r)) }

The team minimises, the evader maximises, and V is the game value. 𝒱 ≤ 0 exactly when E is captured at some time s
while the pursuers stayed clear on the closed interval [t, s]. The resulting event rules:
- If capture and a pursuer–pursuer violation happen at the same instant, it counts as no capture. This is the
  conservative rule PLAN.md §1 asked for, and it follows from the closed interval.
- ℓ = 0 counts as capture, and g = 0 counts as still clear.
- A pursuer–pursuer violation after the capture is irrelevant.
- The evader may legitimately try to make the pursuers collide. That is part of the game.

Dynamic programming on the outcome gives the recursion, with time-to-go h:

    V(z, h) = max{ g(z),  min{ ℓ(z),  V(z(dt), h − dt) } } ,      V(z, 0) = max{ ℓ(z), g(z) }

**Claim D2.** The recursion and the functional agree, including all the event rules above (V7).

## 5. The HJI equation (Fisac Thm 3.7, Eq. 17, written in our time variable)

    max{  min{ ∂_t V + H(z, ∇V),  ℓ(z) − V },   g(z) − V  } = 0 ,       V(z, 0) = max{ ℓ(z), g(z) }

Without P2 the constraint never binds (g → −∞). The equation then becomes min{∂_t V + H, ℓ − V} = 0, which is exactly
`game_vi_residual` in the 9D `vessel_dynamics.py`. The new term is g − V, from the pursuer–pursuer constraint. It is not
a third player added to the old equation; this matches PLAN.md §2.

What the equation says in each region:
- Where g < V < ℓ, the boats are still playing: ∂_t V + H = 0.
- Where V = ℓ, the target binds: ∂_t V + H ≥ 0.
- Where V = g, the constraint binds: min{∂_t V + H, ℓ − V} ≤ 0.

## 6. Hamiltonian and optimal controls

The dynamics are f(z, τ) = f₀(z) + B₁τ₁ + B₂τ₂ + B_Eτ_E. Each boat's thrust enters only its own ν̇_k, through G, so the
Hamiltonian splits into separate terms:

    H(z, p) = p·f₀(z) + min_{τ₁∈U} c₁·τ₁ + min_{τ₂∈U} c₂·τ₂ + max_{τ_E∈U} c_E·τ_E
    c_k = ( p_{u_k} / M11 ,  (M22·p_{r_k} − M23·p_{v_k}) / Δ )

Over the ellipse, min c·τ = FMAX·c₀ − ρ(c) and max c·τ = FMAX·c₀ + ρ(c), where ρ(c) = √(σ₀c₀² + σ₁c₁²) and σ = α².

    pursuer k:  τ_k* = ( FMAX − σ₀c_{k,0}/ρ_k ,  −σ₁c_{k,1}/ρ_k )
    evader:     τ_E* = ( FMAX + σ₀c_{E,0}/ρ_E ,  +σ₁c_{E,1}/ρ_E )

**Claim D3.** Because H separates by player, H⁺ = H⁻ (Fisac Eq. 16a = 16b). The Isaacs condition holds, the upper and
lower values coincide, and the order of play does not matter. Checked by brute-force min-max = max-min over all three
control sets (V4).

**Team coordination.** Each pursuer's thrust reads only its own entries of ∇V. They still coordinate, because both read
the gradient of the same joint value V(z) over all 15 states. That is the difference from the PLAN.md §4B baseline of
two separate 9D values.

**Finding (rounding).** The 9D code rounds the norm as ρ = √(σ₀c₀² + σ₁c₁² + ε), with ε = 1e−6. Compared with the
exact ellipse value, each player's term is off by at most √ε = 1e−3. The error is largest where that player's costate
vanishes and negligible elsewhere.
- In 9D, both players' costates are rarely near zero.
- In 15D, P2's costate is about 0 over wide regions (P2 far away or irrelevant). There H carries an extra −1e−3
  (V3b), which works out to roughly 1 mm of V per second of horizon. That is far below the 0.05 m gates.
- My first proposal, ρ − √ε, is exact only at c = 0 and off by √ε everywhere else, so it was rejected by V4.

Options are to keep the 9D rounding and accept the ≤ 1e−3-per-player error, or to use a smaller ε. This is a
training-implementation choice to record, not a derivation error.

## 7. Symmetries (used as tests, and later as data augmentation or network averaging)

**S, port/starboard reflection.** It flips Y_E, Y_2, θ_E, θ_2 and every v and r, and flips each τ_r. Both ℓ and g are
unchanged, so V(Sz) = V(z). This needs a reflection-symmetric damping model. The parity-breaking coefficients
`Dy_u_absv` and `Dn_u_absr` are already 0.

**Π, exchanging P1 and P2.** Re-express the state in P2's frame:

    q'_E = R(θ₂)ᵀ (q_E − q_2)
    q'_2 = −R(θ₂)ᵀ q_2
    θ'_E = wrap(θ_E − θ₂)
    θ'_2 = wrap(−θ₂)
    (ν₁, ν₂) → (ν₂, ν₁)

Π∘Π = id. The exchange swaps d₁ and d₂ and leaves d₁₂ unchanged, so ℓ and g are unchanged, and V(Πz) = V(z) if the
boats and radii are identical. Π is a nonlinear map on z.

Together, {id, S, Π, SΠ} is a symmetry group of order 4.

**Claim D4.** The dynamics are equivariant under S and Π, and ℓ, g and H are invariant (V5, V6).

## 8. Reduction to the 9D game

The states (X_E, Y_E, θ_E, ν₁, ν_E) evolve independently of P2's states. Reordered as
[X, Y, ψ, u_e, v_e, u_i, v_i, r_e, r_i], their right-hand side equals the 9D `drift0` plus the 9D control terms.

**Claim D5.** This holds to machine precision. It is checked against the actual 9D source code (V3a).

If P2 cannot affect the game within the horizon T, the 15D value equals the 9D value. The condition is that P2 cannot
reach within R_PP of P1 and cannot reach within R_c of E in time T, using worst-case speed bounds. If P2 is merely far
from P1, V₁₅ ≤ V₉ (P2 can only help). Both are acceptance tests for a trained 15D network, not for this derivation.

## 9. Proposed value structure for the network

The current 9D structure is V = ℓ − τ·N with N ≥ 0. The proposed extension is:

    V(z, t) = max{ g(z),  ℓ(z) + t·N(z, t) } ,        N = softplus(·) ≥ 0,  t ≤ 0

(1) At t = 0 it gives V = max(ℓ, g) exactly, which is the terminal condition.

(2) Two necessary conditions hold by construction:
- V ≥ g, which is the third branch of the equation;
- V ≤ max(ℓ, g), which follows from the recursion.

(3) It can represent every function that satisfies (2). If V > g, then V ≤ ℓ, so take N = (ℓ − V)/(−t) ≥ 0. If V = g,
take N large.

**Claim D6.** Checked in V8.

What remains for the loss is the equation residual of §5. This structure is my construction and must be compared with
the reach-avoid exact-boundary construction in the ExactBC paper before it is used. That comparison is not done yet;
see the open items.

Kinks: ℓ = min(d₁, d₂) is not smooth where E is equidistant from both pursuers, and the max with g is not smooth where
the constraint becomes active. ∇V exists almost everywhere. At a kink the optimal controls can tie, as at the 9D
head-on symmetry state. A log-sum-exp smoothing would change the game, so it is not used. Kink ties are flagged as a
known failure mode to test.

## 10. Verification checks (pass thresholds fixed before running)

| ID | Check | Pass if |
|---|---|---|
| V1 | Symbolic: P1-frame derivative of the global kinematics minus the §2 formula | SymPy simplifies to exactly 0 |
| V2 | Global three-boat RK4 rollout (20 s, dt 0.01, random time-varying controls in U) vs the 15D RK4 rollout | max |z error| < 1e−8 |
| V3a | 15D drift and control terms restricted to the 9 P1–E states vs the actual 9D `drift0` + G·τ, on 20,000 random states | max error < 1e−12 |
| V3b | H₁₅(z, p with all P2 entries 0) vs H₉ | 0 with ρ_ε; the naive ε gives −1e−3 (documents the bias) |
| V4 | Closed-form H vs brute force over the three ellipse boundaries (3000 points each); joint min-max vs max-min on a 60³ grid; optimal controls inside the thruster diamond | H error < 1e−4; gap < 1e−10; violation ≤ 1e−9 N |
| V5 | Reflection S: f(Sz, Sτ) = S f(z, τ); ℓ, g, H invariant | < 1e−12 |
| V6 | Exchange Π: Π∘Π = id; ℓ, g invariant; Π(rollout of z) = rollout of Πz with swapped controls | < 1e−12 for the first two; < 1e−8 over a 20 s rollout |
| V7 | Recursion = outcome functional on 10,000 random discrete paths; hand-built event cases (simultaneous, post-capture violation, boundary equality) | exact equality; all cases as in §4 |
| V8 | Value structure: terminal, bounds and completeness | exact |

**Thresholds changed after the first run.** They are recorded here so they are not hidden.
- **V2 and V6.** The first-run errors were 3.3e−8 and 5.2e−8. These are RK4 truncation differences between two
  coordinate systems, with positions reaching about 36 m. The criterion is now: error < 1e−6 at dt 0.01, and the error
  must fall by more than 10× when dt is halved. Exact equations give about 16× (4th order); a modelling error would
  not shrink. Observed ratios: 16.0 and 16.1.
- **V3b and V4.** The pre-registered "ρ − √ε is exact" was wrong (§6 finding). They now compare the exact ellipse norm
  with brute force, and bound the 9D rounding's deviation by 3√ε.

## 11. Open items

1. ~~Owner: choose R_c and R_PP.~~ Resolved 2026-12-08: the owner kept R_c = 1.0 m and R_PP = 1.5 m between centres
   (boat length 1.0 m), simulation only.
2. Owner: decide whether evader–pursuer hull contact without capture needs its own event. Proposed: no, because capture
   (R_c ≥ hull) happens first.
3. Literature: compare §9 with the ExactBC reach-avoid construction and with DeepReach's reach-avoid loss.
4. Domain: the 15D sampling box and the curriculum, which sets 18 normalisation bounds. This is a training-design
   step, not part of the derivation.
5. Before any 15D training, the PLAN.md §4B pairwise-9D baseline is still the comparator.
