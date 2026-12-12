# Mandatory pretraining acceptance gate

No new DeepReach training may begin until every mandatory item below passes.
The purpose is to make the learned policy use the same state, actuator, and
plant conventions as the simulator and the two physical vessels.

## A. Coordinate and sign contract

- Freeze NED/ENU convention and body axes.
- Verify positive yaw, heading wrapping, and port/starboard labels using a
  single-thruster pulse on each vessel.
- Verify the relative state definition
  `[X,Y,psi_rel,u_E,v_E,u_P,v_P,r_E,r_P]` from recorded poses.
- Unit-test inertial-to-body and body-to-relative transformations, including
  the 90/270-degree reflection pair.
- Acceptance: analytic and finite-difference derivatives agree and every
  physical pulse produces the predicted sign in surge and yaw.

## B. Actuator model

- Measure command-to-RPM and RPM-to-thrust at the actual 16 V operating point.
- Identify dead band, saturation, rise/fall time, forward/reverse asymmetry,
  rate limits, and port/starboard mismatch.
- Verify the moment arm and allocation
  `tau_u=F_port+F_starboard`, `tau_r=d(F_port-F_starboard)`.
- Acceptance: held-out thrust and yaw-moment predictions meet a declared error
  tolerance and commands never exceed physical or simulator limits.

## C. Inertia and Coriolis convention

- Reconcile `Y_rdot` and `N_vdot`; the final kinetic-energy matrix must be
  symmetric positive definite.
- Trace whether rigid-body, added-mass, or total Coriolis was subtracted before
  fitting the damping polynomial.
- Select the convention from the identification derivation and measured data,
  not from which model produces the smoothest capture contour.
- Acceptance: `M=M^T`, all eigenvalues are positive, and
  `nu^T C(nu) nu=0` to numerical precision.

## D. Hydrodynamic identification

- Refit or verify damping using measured straight-line, turning, zig-zag, and
  free-decay records from both vessels.
- Enforce the required port/starboard parity in the regression basis.
- Hold out complete manoeuvres rather than random samples from the same run.
- Acceptance: finite trajectories, dissipative behavior over the operating
  domain, bounded prediction errors, and matched left/right turns after
  accounting for measured actuator asymmetry.

## E. Plant-validation manoeuvres

Run identical commands in the mathematical model, MAVSIM, and physical vessel:

1. zero-command drift;
2. equal-thrust acceleration and coast-down;
3. isolated port and starboard pulses;
4. constant-radius left and right turns at several commands;
5. zig-zag manoeuvres;
6. mixed surge/yaw sequences representative of pursuit control.

Acceptance metrics must include trajectory RMSE, heading RMSE, velocity RMSE,
yaw-rate RMSE, final displacement error, and uncertainty intervals. Thresholds
must be fixed before evaluating the held-out records.

## F. Numerical implementation

- NumPy, PyTorch, and deployment/MAVSIM derivatives must agree on the same
  states and commands.
- Verify integration convergence at progressively smaller time steps.
- Check domain invariance or explicitly classify domain exits as failures.
- Acceptance: implementation differences are negligible relative to the
  experimental model error and rollout conclusions do not change with the
  accepted time step.

## G. Differential-game mathematics

- Derive the global 9D relative drift from the frozen single-vessel plant.
- Verify Hamiltonian control derivatives by finite differences.
- Verify min-max and max-min values over the complete actuator set.
- Verify terminal condition, obstacle branch, monotonicity, reflection, and
  costate transformations.
- Acceptance: all structural checks pass on broad independent samples.

## H. Only then train

- Assign the frozen physics, actuator, coordinate, domain, and terminal files a
  joint immutable hash.
- Train from scratch over the full domain; do not transfer a no-Coriolis value
  network into a different plant and describe it as equivalent.
- Preserve two independent seeds and immutable checkpoints.

## G2. Costate identifiability

For every costate component entering a control switching function, measure how
strongly perturbing or suppressing that component changes the operational HJI
residual. Report the signal relative to the achieved independent residual
error, stratified by state region and active VI branch.

Acceptance: the signal-to-error ratio exceeds 1 for every control-relevant
component, including the coupled yaw direction
`(M22*lambda_r-M23*lambda_v)/Delta`. A component below this level is not
identified by the objective, regardless of optimizer duration.

Recompute this under the frozen full plant; measurements from a no-Coriolis
checkpoint are diagnostic evidence only.

## G3. Analytic-state gate

Use states with an independently derivable game value. For parallel tail chase
with equal vessel velocities, zero sway/yaw rates, relative heading zero, and
identical admissible controls, verify the invariant/symmetry argument and its
value before fixing a numerical target.

Acceptance: the learned value, nuisance costates, and raw yaw commands agree
with the independently derived solution over the declared separation and speed
range. The two vessels must return zero antisymmetric yaw command on the exact
symmetric state.

## I. Post-training release gate

Training loss is not acceptance. Before experiments, require:

- held-out HJI-VI, terminal, obstacle, monotonicity, and symmetry checks;
- independent characteristic and exploitability audits;
- eight-heading boundary/topology analysis with no hidden islands;
- closed-loop rollout convergence at multiple time steps;
- Monte Carlo tests with parameter and sensor uncertainty;
- software-in-the-loop and hardware-in-the-loop tests;
- conservative command limits and an independent emergency stop for initial
  real-vessel trials.

## I2. Raw-policy reflection gate

Boundary/value reflection does not imply policy reflection. On a
reflection-closed state set, separately verify reflected surge commands and
opposite yaw moments for both players. Report absolute command errors and the
fraction of the full actuator range. This gate must pass independently of
capture-contour symmetry.

Any failed mandatory item blocks promotion. Results may be retained as
diagnostic evidence but cannot support a validated-boundary or safe-policy
claim.
