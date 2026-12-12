# Exact-initial-slope experiment and domain audit — 16 October 2026

## Scope and preservation

The user authorized implementation of the mathematical audit's next steps.
The confirmed full damping, coupled added mass and effective-mass Coriolis
remain unchanged. `train_overnight.py` SHA256 is
`1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c`.
The original validator calculations, thresholds and 2/4/8 m probes are
unchanged. Only its checkpoint loader recognizes the new explicit architecture
tag. Old checkpoints remain readable. No accepted model has been replaced.

The separate `Deep reachability/Documents/PROBLEM_STATEMENT.md` describes an
older no-Coriolis experiment. Its physics description is not the specification
for the current confirmed model. This audit does not adopt that description.

## Domain audit: expanding the box is not yet justified

The existing state limits are sampling bounds, not physical walls. We tested
4,096 uniformly drawn initial body states and all eight body-box corners under
32 admissible ellipse-boundary control angles, plus center-thrust and switched
control cases. These are diagnostic integrations, never training labels or
training samples. The corner schedules remain constant even in the switched
test; the randomly drawn initial states receive switched controls.

At constant center thrust, 12.2314% of the new uniform body-state sample leaves
the original box during 1.5 seconds. RK4 steps of .005 and .0025 s agree on
this fraction, with final-state differences below 4.1e-7. This is a new sample
and should not be confused with the earlier audit's 11.2305% sample estimate.

A stronger counterexample starts inside the closed original box at
`(u,v,r)=(1.2,0.6,-1.5)`. Constant force 26.7721545 N and yaw moment
-1.874050815 Nm lie on the prescribed ellipse, corresponding to physical
thruster forces 8.9240515 and 17.848103 N. Adaptive DOP853 at relative
tolerances 1e-8 and 1e-10 and implicit Radau at 1e-9 all reach the diagnostic
100-unit body-coordinate cutoff at **1.38847327 seconds**, within 2.5e-9 s
of one another. Sway is 100 m/s at that cutoff. We stop diagnostics there;
this is not a physical velocity cap and does not modify the model. Agreement
demonstrates rapid growth, not a mathematical proof of finite-time blow-up.

For the nearby interior state `(1.19,.59,-1.49)`, both solvers instead reach
1.5 s with approximately `(-2.73463,4.02767,-2.55325)`, also far outside the
sampling box. Thus domain escape is not limited to exact corner states.

The energy calculation uses the symmetric part of the stored, slightly
nonsymmetric mass matrix: E=nu^T M_sym nu / 2. Its derivative is decomposed
using the actual inverse coupled mass matrix. Along the corner trajectory:

| Time (s) | Damping contribution to dE/dt (W) | Thrust contribution (W) |
|---:|---:|---:|
| 0 | -145.26 | 34.94 |
| 0.5 | +57.89 | -7.71 |
| 1.0 | +107.68 | -36.33 |
| 1.3 | +1316.65 | -52.34 |
| 1.38 | +123771.68 | -99.62 |

The polynomial damping contribution supplies energy along this escaped
trajectory. This is a numerical property of the confirmed equations; no
coefficient, sign, or Coriolis term was changed. Within the original box,
only 0.14572% of a separate 131,072-point uniform body sample has positive
damping energy contribution, with maximum 1.75 W. The very large injection
above occurs after leaving that box.

Term-by-term decomposition identifies the sway coupling `148.983*v^2*r` as
the largest energy-supplying term along this particular escaped trajectory.
At 1.3 s it contributes about +4050 W, opposed by about -2737 W from the
`66.2334*v^3` sway term, with the other terms giving net damping contribution
+1316.65 W. The decomposition sums to the full coupled-mass energy derivative
within 1e-7 W. This isolates a mechanism in extrapolated states, not a reason
to remove a fitted term or change the user-confirmed physics.

Consequences:

- A modest empirical halo cannot yet be treated as a justified closed domain.
- Rotation alone can map an original position-square corner to a coordinate
  magnitude of sqrt(2)*15=21.213 m; velocity expansion alone is insufficient.
- We need an explicit model-validity range and a mathematically specified
  treatment of exiting states before calling a longer-horizon solution valid.
  Absorbing, state-constrained or unknown-value boundaries change or qualify
  the problem and must not be silently substituted for the original game.
- This domain issue does **not** establish the cause of the local 0.05 residual
  plateau. Optimization of the same local HJI is tested independently below.

Full results and reproducing diagnostic programs:
`outputs/deepreach_domain_buffer_audit_20261016/`.

## Exact initial slope implementation

Let rho=sqrt(X^2+Y^2+1e-12). At tau=0 the terminal cost has only position
derivatives, and the rotating-frame terms cancel in its radial derivative:

```
s0(z) = min(0, [X*(ue*cos(psi)-ve*sin(psi)-ui)
                +Y*(ue*sin(psi)+ve*cos(psi)-vi)] / rho)
V(z,tau) = ell(z) + tau*s0(z) + 25*tau^2/(tau+0.5)*N(z,tau/20)
```

Both the correction and its time derivative vanish at zero time. Hence terminal
value and initial slope are enforced for every network weight. The analytic
slope is differentiated in state space; no detached validator target appears
inside the forward pass. The kink at zero radial speed is retained, not
smoothed. Its consequences for fitting later times are an experimental risk.

Implemented in `deepreach_first_order_9d.py`. Checkpoint tag
`exact_initial_slope_v1` and a distinct buffer prevent silently interpreting
these weights with the old value formula. Production gated training has not
been changed to promote or resume this new architecture.

Independent tests on 2,048 double-precision states give exact terminal value,
zero nuisance terminal gradient, initial-slope maximum error 3.78e-15, and
maximum finite-difference disagreement across all ten physical inputs 2.51e-9.
Switching-surface derivatives are finite, HJI parameter backpropagation works,
and float32 serialization preserves outputs exactly. An AST comparison proves
all validator code except the loader is unchanged from the saved baseline.

## Matched bounded optimization screen

Service: `hji9d-deepreach-first-order-screen.service`.
Artifacts: `outputs/deepreach_first_order_matched_20261016/`.

Two **new, from-scratch** models use identical raw SIREN weights (verified by
hash), identical uniform random streams and 500 updates each at fixed 1.5 s.
Their initial value functions differ intentionally because the parametrization
differs. This is not a continuation of the previously trained checkpoint and
not a direct comparison with its residual of about .0526.

Both use 512 neurons, four sine layers, 131,072 state/time points per update,
2,000 uniform-state zero-time points, learning rate 5e-6, periodic heading,
20 s input time normalization, structure weight .1, worst-5% tails, structure
Huber beta .01 and the same .5 slow-yaw VI weighting. The control retains the
soft slope term of weight .5 and Huber beta .05. The exact-slope arm removes
that training penalty because the identity enforces it; **all slope validation
checks remain**. Draws are uniform; the reweighted objective is experimental,
not the unchanged published DeepReach objective.

Original-domain validation runs at updates 0, 250 and 500; at 500 it also runs
fresh seeds 947201–947203. Raw PDE, obstacle and masked-continuation errors are
logged separately. No branch-based extra training penalty is added in this
experiment. There is no horizon promotion or automatic budget extension.
Any improvement in this short screen is preliminary; 500 cold-start updates
cannot establish eventual convergence or a valid recovered 1.5 s solution.

Launch arguments and source snapshots are immutable. The run uses its snapshot
imports, so later workspace edits cannot change this experiment midway.

## Completed screen: improvement in residuals, no accepted candidate

Both arms completed 500 updates and stopped normally. The final generator
states match exactly, in addition to the initial raw-network hashes. Original
validation-seed results are:

| Metric | Cold-start control | Exact initial slope | Limit |
|---|---:|---:|---:|
| Uniform VI L1 | .397189 | .288610 | .05 |
| Head-on VI L1 | .363335 | .153018 | .05 |
| Oblique VI L1 | .301734 | .128874 | .05 |
| Initial-slope uniform MAE | .292551 | 8.54e-8 | .1 |
| Obstacle violation p99 | .173836 | .145763 | .01 |
| Monotonic violation p99 | .087222 | .077086 | .01 |
| Horizon collision-disk false-safe fraction | 0 | .0371094 | 0 |

The exact-slope model reduces uniform VI by 27.3% and head-on VI by 57.9%
against the equal-budget cold-start control. These are endpoint comparisons,
not proof of a higher asymptotic convergence rate. It passes every slope check,
terminal check, periodicity, value-floor and domain-edge check. It still fails
all three VI limits, obstacle, monotonicity, and collision-disk checks.

On fresh seeds 947201–947203, exact-slope uniform VI is .292764, .284861 and
.280633, against control .419947, .393495 and .412833. Its head-on errors are
.153271, .148552 and .156224; oblique errors .131014, .135185 and .135231.
All fresh evaluations repeat the same six failures. In particular, 2.44%,
3.125% and 2.44% of sampled already-colliding states are falsely positive at
the horizon; the control has zero on those samples. Enforcing the initial
slope does not enforce the obstacle inequality at later times. This is a
material regression that prevents selecting this model as a replacement.

The control fails all three slope checks, all three VI checks, obstacle and
monotonicity at the original and fresh seeds. Neither model passes the gate.
The original extensively trained checkpoint is preserved and has much lower
VI than either short cold-start arm; these screens do not supersede it.

Full metrics: `outputs/deepreach_first_order_matched_20261016/comparison.json`.
Experimental candidate, **not accepted**:
`outputs/deepreach_first_order_matched_20261016/run/exact_slope/step00500.pt`.

No horizon was advanced, no validation limit was changed, and no further
automatic training was started. Next work must resolve the validity/boundary
question and investigate how to preserve obstacle behavior while retaining
the demonstrated source-slope benefit. A request for the damping fit's
validated surge/sway/yaw ranges is pending with the user; a defensible larger
training domain cannot be selected from the current rollout envelope alone.
