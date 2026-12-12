# Mathematical diagnosis of the 9D ASV HJI training

16 October 2026. This is a read-only mathematical and numerical investigation.
No model was promoted, no training service was started, and no physical
constant, training objective, or validation limit was changed in this audit.

## Conclusion and strength of evidence

There is no evidence here of a wrong time sign, broken input chain rule,
incorrect analytical control optimization, or float32 precision causing the
0.05 residual gate failure. There is strong evidence of an optimization problem
in a differential operator with disparate scales, a max residual that can hide
large negative PDE defects, and finite-domain coverage that is not sufficient
to contain all physical evolutions from the sampled box. These are different
issues: the boundary finding is a correctness concern even for a network that
passes the finite gates. It has not been proven to cause the current residual
plateau. A finite training budget also does not prove that the network lacks
capacity or that further optimization cannot succeed.

The strongest new implementation direction to test is an exact initial-slope
parametrization, with explicit PDE/obstacle branch diagnostics and a justified
training-domain buffer. Another arbitrary change of penalty weights is not
supported by the experiments so far.

## 1. Equation and signs

Use time remaining tau >= 0 and the physical state
z = (X,Y,psi,u_e,v_e,u_i,v_i,r_e,r_i). The terminal distance is

    ell(z) = sqrt(X^2 + Y^2 + 1e-12) - R,  R = 1 m.

The implemented BRT equation is

    max(a,b) = 0,
    a = V_tau - H(z, grad_z V),
    b = V - ell,
    V(z,0) = ell(z).

For negative physical time t = -tau this becomes
min(V_t + H, ell - V) = 0. This matches equation (8) of the DeepReach paper
and the public implementation's positive-time `minWith='target'` residual.
The Hamiltonian is max over evader thrust and min over pursuer thrust.
The independent control sets and additive control channels permit the two
optimizations to commute. The coupled input column for yaw torque is
(-M23/Delta, M22/Delta) in sway/yaw, as used in the code.

Checks against the actual implementation:

- Analytical Hamiltonian versus a 3,000-angle input sweep on 100 random states
  and costates: maximum difference 8.40e-6. The sweep is itself discrete and
  the implementation rounds the norm corner, so this is not an exact identity
  test or a bound over every state.
- Max/min ordering difference: 3.55e-15; thruster-bound violation: zero.
- Physical input derivatives versus central finite differences, 64 double-
  precision points and all 10 coordinates: maximum difference 1.44e-9.
- Same saved model evaluated in float32 versus float64, 4,096 points:
  mean residual difference 2.89e-7, maximum 2.72e-6.

The `.detach()` on the physical drift in `game_hamiltonian` does not remove
its contribution to parameter gradients: the drift has no network parameters,
and differentiation through grad_z V remains active. It would matter when
computing spatial derivatives of H itself; this audit differentiates the
physical drift directly for its Jacobian calculation.

## 2. Why learning the terminal value does not teach control response

At tau=0, grad ell has only X and Y components. Thrust enters acceleration
states, so every control costate coefficient is exactly zero there. In
addition, the rotating-frame terms cancel in the radial derivative:

    X*(r_i*Y) + Y*(-r_i*X) = 0.

Consequently,

    H0(z) = [X*(u_e cos psi - v_e sin psi - u_i)
             + Y*(u_e sin psi + v_e cos psi - v_i)] / rho,
    rho = sqrt(X^2 + Y^2 + 1e-12),
    s0(z) = V_tau(z,0+) = min(H0(z),0).

This identity agreed with the implemented Hamiltonian within 3.77e-15 on
4,096 double-precision states. For the operational head-on state with both
surge speeds 0.8 m/s, s0 = -1.6 m/s at 2, 4 and 8 m to rounding accuracy.
It is independent of instantaneous thrust, damping, added mass and Coriolis.
Those physics enter the later evolution and the higher-order time behavior.
Passing a terminal-slope check therefore cannot validate the later control
response of the full 9D system.

This also explains why a good 3D benchmark or a correct collision disk is
insufficient: the network must learn how velocity-state derivatives propagate
the effect of forces into position and then into future collision risk.

## 3. The differential operator amplifies derivative errors

Each vessel obeys the confirmed equation

    nu_dot = M^{-1} [B*u - C(nu)*nu - D(nu)*nu].

The full polynomial damping and coupled acceleration dynamics are retained.
For a conceptual normalized coordinate xi = D^{-1}(z-m), with D the state
half-ranges, grad_z V = D^{-1} grad_xi V. Locally,

    delta H approximately equals (D^{-1} f_star)^T delta(grad_xi V).

The local worst-direction amplification norm ||D^{-1} f_star|| had a 95th
percentile of 14.71 /s in 65,536 uniform states evaluated with the final model.
Thus small spatial-derivative errors can substantially affect the PDE. This
is a sensitivity measurement, not a measurement of the unknown true gradient
error or proof that every perturbation attains the bound.

At admissible center thrust, 95th-percentile normalized rates were about
1.05 /s for X/Y, 3.37 /s for surge, 2.90 /s for sway and 11.2 /s for yaw.
The normalized body-dynamics Jacobian had 95th-percentile operator norm
34.34 /s and maximum 46.49 /s on 4,096 states. Its reciprocal suggests local
variation scales of a few hundredths of a second; it is not a universal
relaxation time, a time-step requirement, or proof of trajectory instability.

The network normalizes time by 20 seconds while currently fitting only
[0,1.5], a feature interval of [0,0.075]. This is not a chain-rule bug and
does not restrict the function class: rescaling the first-layer time weights
can preserve exactly the same function. It changes optimization conditioning.
Time rescaling alone already failed to solve an earlier bounded 1-second
screen, so it should not be presented as a guaranteed fix.

The current ansatz is

    V = ell + 25*tau*N(xi,tau/T).
    V_tau = 25*N + 25*(tau/T)*N_s.
    grad_z V = grad ell + 25*tau*D^{-1} grad_xi N

(with the appropriate cos/sin chain rule for heading). As tau grows, the
spatial derivative term is multiplied by tau and by the physical drift in H.
The terminal regime can therefore look accurate while finite-time residuals
grow. On the final checkpoint, fresh diagnostic mean VI errors in consecutive
0.3-second bins were 0.02537, 0.04573, 0.05045, 0.06093 and 0.07877.

## 4. The max residual has a masking mechanism

The equation max(a,b)=0 is correct. It is equivalent to a<=0, b<=0, and at
least one branch being zero. In a strict continuation region b<0, it requires
a=0. However, the numerical loss |max(a,b)| can be small even with large
negative a if b is closer to zero. A real sample from the final checkpoint:

    a = -0.44098, b = -0.01493,
    |max(a,b)| = 0.01493.

When a<b, the derivative of this loss with respect to a is zero (away from
the branch tie). That sample directly trains the obstacle gap instead of the
PDE branch. This is an optimization weakness at finite tolerance, not an
algebraic error in the variational inequality.

On 65,536 independent uniform states/times at the final checkpoint:

- 10.39% had b < -0.01 and a < b, so the PDE branch was masked despite a
  nontrivial negative model obstacle gap.
- In that subset, mean |a| was 0.37165, but mean |max(a,b)| was 0.08525.
- Across all states with b < -0.01, mean |a| was 0.15618.
- Global mean max-form residual was 0.05234; p95 was 0.22716 and p99 0.40152.

The 2,500-update checkpoint had an even larger masked fraction (16.37%),
with masked PDE mean 0.46962 versus max-residual mean 0.06480. Its passing
obstacle gate therefore did not mean that its evolution equation was accurate.

The two raw branches also have different physical units: a is value/time,
b is value. The current numerical max implicitly chooses a time scale. An
explicit dimensionless form is max((t_ref/L_ref)*a, b/L_ref). Positive
constant scaling preserves the exact complementarity zero set but changes
finite-error gradients and relative penalties. It must be documented and
validated using the original physical-unit checks, never used to hide failure.

## 5. Soft penalties and sampling explain only part of the difficulty

The original objective adds uniform/regime VI, worst-tail obstacle and
monotonicity penalties, and a worst-tail initial-slope penalty. The slope term
uses the worst 5% of 2,000 source states: only 100 states determine that part
of the update. The current 50/50 yaw weighting gives a group occupying 1/36
of the yaw box half of the VI weight. Its per-sample weight is approximately
35 times the weight outside that group. These choices can make a few regimes
or source points dominate despite a large uniform batch.

Earlier probes measured opposing raw gradients. But it would be incorrect
to claim every subsequent update is opposed to HJI learning. On the final
checkpoint's next saved-RNG 131,072-point batch, the combined-versus-uniform
gradient cosine was +0.773. The actual saved-Adam update had negative local
first-order changes for all measured component losses. Gradients still had
different scales (uniform VI norm 12.26, weighted structure 28.41, weighted
slope 22.29), but this particular step was locally aligned. These are local
estimates, not a validation result or proof of future convergence.

The 3,000-update recovery drew 393,216,000 state samples, including 6,000,000
zero-time source samples. The batch is resampled every update; the model is
not repeatedly training on a fixed set of only 131,072 points. More points
can reduce sampling noise, but cannot by themselves repair a missing boundary
treatment, branch masking, or poor loss conditioning.

## 6. The finite training box is not dynamically closed

The current velocity box is u in [-0.2,1.2], v in [-0.6,0.6], r in [-1.5,1.5].
At the valid boundary state (u,v,r)=(1.2,0.6,1.5), the confirmed equations give

    u_dot in [5.86205,7.02416] m/s^2

over the admissible surge-thrust range. Every admissible choice points out of
the box. On sampled upper-surge faces, approximately 27% of states had
unavoidable outward instantaneous flow. Around 34–36% of sampled sway-boundary
states also had unavoidable outward flow. Position-box boundaries can be
crossed through rotating-frame kinematics. Yaw-rate faces were inward in this
sample. This analysis does not change or dispute the user-confirmed dynamics.

As an independent physical integration check, 4,096 uniformly drawn body
states were evolved under constant admissible center thrust (FMAX,0). By
1.5 seconds, 11.23% had left the velocity box at some point. RK4 at dt=0.005
and 0.0025 seconds gave the same sampled exit fraction; maximum endpoint
refinement difference was 3.67e-7. These are diagnostic rollouts, not training
samples, labels, collision-policy tests or adversarial worst-case estimates.

For the positive-lookback PDE, physical forward exits expose dependencies
outside the trained domain. A globally specified dynamics/terminal problem is
not made ill-posed by this observation, but residual training confined to a
box without appropriate boundary information need not identify its global
solution. It is possible to reduce the interior residual while still having
incorrect boundary-dependent values. The measured exits do not prove that
this is what caused the current 0.05 gate failure.

The existing box should remain the validation region. Determine an appropriate
training buffer and boundary treatment under the same physics; do not shrink
tests or silently clip velocities. If the box is instead intended as a hard
physical state constraint, that must be modeled explicitly as part of the
control problem. A calibrated model's validity outside the box also needs to
be respected when choosing a buffer.

## 7. An exact initial-slope representation to test next

Use the known source slope s0(z) above, rather than asking a penalty to learn it:

    V_theta(z,tau) = ell(z) + tau*s0(z) + S*b(tau)*N_theta(z,tau),
    b(tau) = tau^2/(tau+tau_c), tau_c > 0.

Because b(0)=b'(0)=0, both V(z,0)=ell and V_tau(z,0)=s0 are exact for any
network parameters. The network learns the departure from first-order
physical evolution. The rational blend avoids a tau^2 multiplier at long
horizons. S and tau_c are conditioning choices that require controlled tests.

A prototype identity check with S=25 and tau_c=0.5 seconds gave terminal
error zero, nuisance-gradient error zero, and source-slope maximum error
3.33e-15 over 4,096 points. Physical input derivatives agreed with finite
differences to 2.49e-9. This prototype has not been trained or accepted.

Implementation matters: s0 must remain differentiable with respect to z.
Inserting the current detached `terminal_slope` target into the forward pass
would omit tau*grad_z(s0) and would be incorrect. The analytic s0 has a kink
where radial velocity crosses zero; its piecewise derivative is defined
almost everywhere, but the switching surface requires careful testing. The
ansatz does not automatically enforce obstacle, monotonicity, or value-floor
conditions. It is a new model parametrization and cannot simply load an old
checkpoint as if the represented function were unchanged.

## 8. Recommended experiment order

1. Resolve finite-domain coverage first: keep the original validation region,
   derive a justified training buffer/boundary treatment, and test sensitivities
   to it. Preserve the confirmed physics and uniform training draws.
2. Test the first-order exact representation against the current architecture
   under matched sample/update budgets. Its exact identities remove the need
   for the source-slope training penalty, while retaining that validation check.
3. Log PDE and obstacle branches separately. Test an additional correctly
   scaled PDE equality term only in clear model continuation regions, while
   retaining the original VI and validator. This uses the same uniform draws;
   it is an explicit objective modification, not targeted sampling. A selector
   based on the predicted gap can itself be gamed by moving back toward the
   obstacle, so this needs an ablation and independent checks. Do not impose
   a=0 indiscriminately at obstacle contact, where the VI permits a<0.
4. Compare gradient statistics after the structural changes. Preserve Adam
   state for unchanged continuation; change learning rate or weights only with
   a matched test. Increasing network size or sampling is a later capacity/noise
   experiment, not an established remedy for the issues measured here.
5. Keep progression gated at 1.5 seconds until every original check passes;
   use fresh validation and operational-distance rollouts before trusting the
   learned controller. Finite residual gates are not safety certification.

None of these hypotheses justifies weakening a gate. No new training was
launched as part of this mathematical audit.

## DeepReach comparison and sources

DeepReach's 10D narrow-passage example uses two kinematic bicycle models with
direct acceleration and steering-rate inputs, rather than the ASV's coupled
polynomial acceleration drift. It also has indirect control effects through
velocity and steering states, so that feature is not unique to the ASV. The
paper reports 60,000 pretraining and 100,000 curriculum updates for that case.
Dimension count alone does not establish equal approximation difficulty or
equal training budgets. This is consistent with the paper's emphasis on value-
function complexity. The paper's empirical success does not guarantee that a
different dynamics, objective and finite training domain will pass these gates.

- [DeepReach paper, equations (8), (9), (18) and section VI-D](https://arxiv.org/pdf/2011.02082)
- [Official DeepReach max-form loss implementation](https://github.com/smlbansal/deepreach/blob/public_release/utils/losses.py)
- [Wang, Teng and Perdikaris: gradient pathologies in PINNs](https://arxiv.org/abs/2001.04536)

The last reference supports the general need to examine composite-loss
gradients. The specific numbers and diagnoses here come from this repository's
saved ASV models, not from extrapolating that paper's results.

Reproducible artifacts: `outputs/deepreach_math_audit_20261016/` contains
`audit.py`, `results.json`, `domain_check.py`, `domain_rollouts.json`,
`algebra_checks.json`, `first_order_identity.py`, and `first_order_identity.json`.
Physics SHA256 remains
`1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c`.
