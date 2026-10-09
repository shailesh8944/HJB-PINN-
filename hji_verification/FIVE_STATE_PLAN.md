# Five-state KCS Nomoto HJI plan

## Objective

Extend the validated three-state KCS differential game by making each vessel's
yaw rate a dynamic state. Keep the paper-faithful DeepReach method that passed
the analytical three-state comparison. Do not introduce grid or analytical
labels into training.

## State and controls

Use normalized state

\[
z=(x/R,\;y/R,\;\psi,\;q_e,\;q_p),
\]

where `q_e` and `q_p` are the evader and pursuer yaw rates divided by the KCS
steady maximum yaw rate. The normalized rudder commands are

\[
u_e,u_p\in[-1,1].
\]

Choose the turn-radius scale

\[
R=U/(K\delta_{\max}),
\]

and normalized time `tau=t U/R`. The dimensionless Nomoto time constant is

\[
\bar T=T U/R=T K\delta_{\max}.
\]

The first run uses the deterministic Nomoto-I formulation applied to KCS by
Lotovskyi et al. (2026), DOI `10.1201/9781003795490-16`. That study samples
rudders over `[-35,35] deg` and validates the KCS response with a 35-degree
SIMMAN turning circle at 24 kn. Its published regressions give
`K=0.0703185 1/s`, `T=34.2848522 s`, and `Tbar=1.4727106`.

## Five-state dynamics

For identical vessels,

\[
\begin{aligned}
x' &= -1+\cos\psi+q_e y,\\
y' &= \sin\psi-q_e x,\\
\psi' &= q_p-q_e,\\
q_e' &= (u_e-q_e)/\bar T,\\
q_p' &= (u_p-q_p)/\bar T.
\end{aligned}
\]

The terminal collision function remains

\[
\ell(z)=\sqrt{x^2+y^2}-\beta.
\]

## Hamiltonian

For gradient

\[
p=(V_x,V_y,V_\psi,V_{q_e},V_{q_p}),
\]

and the same evader-maximizes, pursuer-minimizes convention as the validated
three-state game,

\[
\begin{aligned}
H={}&V_x(-1+\cos\psi)+V_y\sin\psi
 +V_\psi(q_p-q_e)\\
&-\frac{V_{q_e}q_e}{\bar T}
 -\frac{V_{q_p}q_p}{\bar T}
 +\frac{|V_{q_e}|}{\bar T}
 -\frac{|V_{q_p}|}{\bar T}.
\end{aligned}
\]

The optimal normalized rudder commands are

\[
u_e^*=\operatorname{sign}(V_{q_e}),\qquad
u_p^*=-\operatorname{sign}(V_{q_p}).
\]

## DeepReach architecture

- Inputs: `(tau, x_norm, y_norm, psi_norm, q_e, q_p)`.
- Exact terminal form: `V=ell+25*tau*N_phi`.
- Four sine hidden layers, 512 units each, `w0=30`.
- Adam learning rate `2e-5`.
- Original max-form BRT residual `max(V_tau-H, V-ell)`.
- Uniform collocation sampling; no encounter replay in the reference run.
- Start with 65,000 points per update and measure held-out residual coverage.
- Curriculum from zero to the full horizon over 100,000 steps.
- Save ten checkpoints and use two independent seeds for the final result.

## State domain

Initial normalized bounds:

| State | Bound |
|---|---:|
| `x/R` | `[-1.5, 4.0]` |
| `y/R` | `[-2.5, 2.5]` |
| `psi` | `[-pi, pi]` |
| `q_e` | `[-1, 1]` |
| `q_p` | `[-1, 1]` |
| `tau` | `[0, 2.5]` initially |

The spatial bounds keep the reachable boundary away from artificial domain
edges. The rate bounds follow the normalized steady rudder limits.

## Verification gates

1. **Algebra tests:** compare the closed-form Hamiltonian with explicit sampled
   min-max controls.
2. **Terminal test:** verify `V(z,0)=ell(z)` to numerical precision.
3. **Symmetry tests:** reflect `y`, `psi`, `q_e`, and `q_p` and confirm equal
   value predictions.
4. **Three-state limit:** train a small-`Tbar` case and compare its zero level
   set with the frozen three-state reference. This replaces a five-dimensional
   grid test.
5. **Held-out HJI tests:** report uniform and near-zero-level residual means,
   95th percentiles, and worst heading/rate bins.
6. **Closed-loop game rollouts:** use gradient-derived rudder commands and
   check that predicted unsafe states reach the collision disk under saddle
   play.
7. **Seed agreement:** compare zero-level slices and rollout outcomes for two
   independently trained seeds.

## Execution sequence

1. Record the verified KCS Nomoto constants and nondimensionalize them.
2. Implement five-state dynamics, Hamiltonian, and algebra tests.
3. Run a 2,000-step accelerated wiring experiment.
4. Run the small-`Tbar` three-state-limit verification.
5. Train one full realistic-`Tbar` seed.
6. Inspect residual bins and closed-loop rollouts.
7. Train the second seed and produce final five-state comparison figures.
