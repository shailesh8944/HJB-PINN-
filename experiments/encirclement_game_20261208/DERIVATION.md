# The encirclement game: three pursuers contain, one evader escapes (21D)

Claude, 2026-12-08, task DR3. This is a derivation plus checks. No training, physics, controller or MAVSIM code was
changed. It builds on DR2 (`experiments/four_vessel_derivation_20261208/`): the 21D state, dynamics, Hamiltonian,
optimal thrusts and symmetries are unchanged. What changes is **who wins**. Section 8 fixes the pass criteria before
the checks are run.

## 0. The owner's decisions (2026-12-08, recorded in DECISIONS.md)

- Start: the three pursuers on the corners of an equilateral triangle, the evader at its centre.
- The evader escapes by leaving the triangle formed by the pursuers' **current** positions, before being captured.
- If the horizon ends with the evader still inside, not captured, and the pursuers clear of each other, the
  **pursuers win** (containment).
- All four boats are identical. R_c = 1.0 m, R_PP = 1.5 m. A pursuer collision is still a team loss.
- Start scenarios sweep the triangle side over 3–8 m.

## 1. The escape function g_esc

Pursuer positions in P1's frame: a = q_1 = 0, b = q_2, c = q_3; the evader is at e = q_E. For each edge (from vertex
P to vertex Q) take the signed distance of e from the edge's line:

    h_PQ(e) = cross(Q − P, e − P) / |Q − P| ,         cross(x, y) = x₁y₂ − x₂y₁
    s = sign( cross(b − a, c − a) )                  (+1 if a, b, c run anticlockwise, −1 if clockwise)

    g_esc(z) = − min( s·h_ab , s·h_bc , s·h_ca )

g_esc ≤ 0 exactly when E is inside the triangle (or on its edge), and g_esc > 0 when it is outside. Inside, −g_esc
is the distance to the nearest edge; outside, g_esc is the distance past the most-violated edge line. Units are
metres, like ℓ and g_PP.

**Degenerate triangles.** When the three pursuers become collinear the orientation s flips. g_esc stays continuous
there: at zero area all three edge lines coincide, and for any E off that line one edge has E on its outer side for
either s. So min(s·h) = −dist(E, line) from both sides of the flip. This is checked (X3).

**Lipschitz.** h_PQ is Lipschitz in all positions as long as |Q − P| stays away from 0. The clearance constraint
keeps pursuers at least R_PP = 1.5 m apart wherever the game is still being played, so g_esc is Lipschitz there, as
Fisac's theorem requires. Where pursuers are closer than R_PP the value is already decided (V = g), so g_esc's
behaviour there does not matter.

## 2. Who wins: the outcome

Avoid set (the evader has won if the state ever enters it):

    g(z) = max( g_PP(z), g_esc(z) ) ,    g_PP = R_PP − min(d_12, d_13, d_23)

g ≤ 0 means the pursuers are clear **and** E is still inside. The pursuer team wins in two ways:
- **Capture:** ℓ ≤ 0 at some time s, with g ≤ 0 on the whole closed interval [t, s].
- **Containment:** g ≤ 0 on the whole interval [t, 0], with no capture needed.

As a single number for the team to minimise (Fisac Eq. 4, plus a terminal containment option):

    𝒱 = min{  min_{s∈[t,0]} max( ℓ(s), max_{r∈[t,s]} g(r) ) ,   max_{r∈[t,0]} g(r)  }

This is Fisac's outcome with the target replaced by −∞ at the final instant, so the terminal term reduces to the
running maximum of g. The event rules that follow:
- Capture and escape at the same instant: the evader wins (closed interval, as with collisions in DR1).
- Escape before capture: the evader wins, even if a pursuer reaches E afterwards; the game ended at the escape.
- E still inside and uncaught at the end, pursuers clear: the pursuers win.
- E escaping exactly at the final instant: the evader wins (g > 0 at t = 0).
- A pursuer collision at any time before capture or the end: the evader wins.

## 3. Recursion and HJI equation

Dynamic programming on §2 (time-to-go h):

    V(z, h) = max{ g(z), min{ ℓ(z), V(z(dt), h − dt) } } ,       V(z, 0) = g(z)

This is the DR1 recursion with **one change: the terminal condition is g instead of max(ℓ, g).** The continuous
equation keeps Fisac's form on t < 0, with the new terminal condition:

    max{ min{ ∂_t V + H(z, ∇V), ℓ(z) − V }, g(z) − V } = 0 ,       V(z, 0) = g(z)

H is DR2's Hamiltonian, unchanged: escape and containment change the boundary conditions, not the dynamics or
the thrust limits.

**Claim F1.** The recursion equals the outcome of §2, including every event rule (X4, exact on discrete paths). The
continuous form follows by the same dynamic-programming argument as Fisac Thm 3.7 with a time-dependent target
(ℓ for t < 0, −∞ at t = 0). That step is argued, not separately proved here.

## 4. Value structure for the network

DR1's structure V = max(g, ℓ + tN) gives max(ℓ, g) at t = 0, which is now the wrong terminal condition. The bounds
still hold: g ≤ V ≤ max(ℓ, g) at every t, and V = g at t = 0. A structure that satisfies them for any network
output N ≥ 0:

    V(z, t) = max{ g(z),  min{ ℓ(z),  g(z) + (−t)·N(z, t) } } ,     N = softplus(·) ≥ 0,  t ≤ 0

- **At t = 0:** max(g, min(ℓ, g)) = g. Exact.
- **Bounds:** V ≥ g; V ≤ max(g, ℓ).
- **Complete:** any V in [g, max(ℓ, g)] is reachable. Take N = (V − g)/(−t) ≥ 0, or N = 0 when V = g.

Reading it: (−t)·N is how far above "contained" the evader can push the outcome with (−t) seconds left; it is capped
at ℓ, because a capture would end the game. In DR1 the network pulled V down from ℓ; here it pushes V up from g.

**Claim F2.** Checked in X5.

## 5. Symmetries

The set "E inside the pursuers' triangle" does not change if the pursuers are relabelled or the scene is mirrored,
so g_esc is invariant under all 12 symmetries of DR2 (reflection × pursuer permutations). The triangle start is
additionally symmetric under rotation by 120° about the centre, which is a pursuer relabelling, so the evader's
start heading only needs sweeping over 0–60°.

**Claim F3.** g_esc invariant under S, σ and Π, and equal to the world-frame computation (X2).

## 6. Consequences for the staged plan (important)

1. **Two pursuers cannot encircle.** With two pursuers the "triangle" is a line segment, and E is never inside it.
   So the encirclement game exists only in 21D. A 15D stage can still teach the network capture, pursuer clearance
   and coordination (the DR1 game), but not containment.
2. **The nested-reduction tests of DR2 no longer apply to this game.** Moving P3 far away does not reduce it to
   15D; it makes a huge triangle. The acceptance tests for a trained network have to be replaced with
   containment-specific ones: the scenario sweep (§7), mirror and relabelling consistency, best-response
   exploitability, and the rough escape threshold below.
3. **The sampler needs an escape band.** SD1 targets ℓ ≈ 0 and g_PP ≈ 0, not g_esc ≈ 0. X8 measures how often SD1
   samples land near the triangle's edges; a revision of SD1 will follow if it is too rare.

## 7. Start scenarios

Triangle side s ∈ {3, 4, 5, 6, 7, 8} m. Pursuers on the corners, facing the centre; evader at the centre with heading
∈ {0°, 15°, 30°, 45°, 60°} relative to the direction to P1. All boats at rest. That is 30 scenarios. At the start:
ℓ = s/√3 − R_c, g_PP = R_PP − s, g_esc = −s/(2√3) (the inradius).

**Rough escape threshold (point-mass estimate, not a result).** Identical top speeds, evader running straight to the
middle of an edge and the two nearest pursuers running to the same point: capture is possible only if
s ≤ R_c / (1/2 − 1/(2√3)) = **4.73 m**. Real boats start at rest and must turn, which shifts this. Finding the true
threshold is what the trained value should do; the sweep brackets the estimate on both sides.

## 8. Checks (pass criteria fixed before running)

| ID | Check | Pass if |
|---|---|---|
| X1 | Inside test: sign of g_esc vs an independent barycentric test on 200,000 random scenes (half placed within 1e−3 m of an edge); \|g_esc\| inside equals the distance to the nearest edge segment | 0 sign disagreements; distance error < 1e−12 |
| X2 | g_esc invariant under S, σ, Π, and equal to the world-frame computation | < 1e−12 |
| X3 | Continuity through collinear pursuers: sweep P3 across the P1–P2 line in 1e−6 m steps on 2,000 scenes | largest jump in g_esc ≤ 1e−5 m per 1e−6 m step |
| X4 | Recursion with V(·,0) = g vs the §2 outcome on 10,000 random paths; the 7 event cases of §2 | exact; all cases correct |
| X5 | Structure of §4: terminal, bounds, completeness, N ≥ 0, with the 21D ℓ and g | exact |
| X6 | Lipschitz: finite-difference gradient of g_esc on scenes with pursuers ≥ R_PP apart | ≤ 1 + 2·D/R_PP, D = largest vertex–evader distance |
| X7 | The 30 start scenarios: ℓ, g_PP, g_esc equal the §7 formulas; all fit the box in every pursuer's frame; rotating a start by 120° gives the same ℓ, g | < 1e−12; all fit |
| X8 | Information only: share of SD1 samples with E inside the triangle, and with \|g_esc\| ≤ 0.5 | reported, no threshold |
