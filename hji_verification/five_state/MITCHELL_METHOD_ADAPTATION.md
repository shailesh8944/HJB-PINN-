# Mitchell's almost-analytic BRT method and its KCS adaptation

## 1. What the paper solves

Mitchell's ARCH 2020 benchmark studies two identical Dubins cars. In the
evader-fixed body frame the state is `z=(x,y,psi)` and the normalized dynamics
are

\[
\dot x=-1+\cos\psi+\omega_e y,\quad
\dot y=\sin\psi-\omega_e x,\quad
\dot\psi=\omega_p-\omega_e,
\]

with instantaneous yaw controls in `[-1,1]`. Capture occurs when
`sqrt(x^2+y^2)<=beta`.

The solution is **almost analytic**: every constant-control trajectory is
closed form. Only the crossover where the two barrier branches meet needs a
numerical solution of two nonlinear trigonometric equations.

## 2. The paper's construction

For each fixed relative-heading slice:

1. Parameterize contact points on the capture circle.
2. Trace optimal trajectories backward from those contacts.
3. Use three constant-control segment types: opposite turns, equal turns, and
   a straight pursuer.
4. Join at most two segments using the Merz switch rules.
5. Equate the `(x,y)` endpoints of a left and right trajectory.
6. Solve those two equations for the two durations.
7. Reject combinations that violate the physical duration constraints.
8. Sample the remaining one-parameter families and close the slice with the
   active half of the capture circle.

The MATLAB implementation is in
`arch-2020-benchmark/Code/Analytic/EvaderOrigin`. Its crossover formulas are
already ported to `hji_verification/evaluate.py`, which supplies the independent
analytical curve for our validated three-state comparison. Training never
loads that curve.

## 3. What transfers to five-state KCS

Our KCS state is `z=(x,y,psi,q_e,q_p)`. Rudder commands act through Nomoto
dynamics:

\[
\begin{aligned}
x'&=-1+\cos\psi+q_e y, &q_e'&=(u_e-q_e)/\bar T,\\
y'&=\sin\psi-q_e x,   &q_p'&=(u_p-q_p)/\bar T,\\
\psi'&=q_p-q_e.
\end{aligned}
\]

We can transfer the following ideas exactly:

- the relative coordinates and cylindrical capture target;
- backward propagation from a parameterized contact manifold;
- piecewise constant bang controls;
- exact state propagation on fixed-control segments;
- numerical root finding for switches and intersections;
- reflection symmetry to halve the sampled domain;
- fixed-state slices for comparison with the PINN zero level set.

## 4. What cannot be copied

The three segment types and eight branch combinations rely on yaw rate being
the direct control. A KCS rudder does not change yaw rate instantaneously.
Consequently:

- `u_p=0` does not imply a straight pursuer when `q_p!=0`;
- `crossX.m` and `crossY.m` are not KCS equations;
- the Merz switch-pattern list is not proven complete in five states;
- every candidate must pass new costate switch and transversality tests.

The paper itself says there is no obvious extension of its analytical solution
to the higher-dimensional cases. Our Nomoto extension also changes the
dynamics, rather than merely changing coordinates.

## 5. Five-state characteristic equations

For `p=grad V`, the saddle rudders away from switches are

\[
u_e^*=\operatorname{sign}(p_{q_e}),\qquad
u_p^*=-\operatorname{sign}(p_{q_p}).
\]

Thus the switch functions are `S_e=p_qe` and `S_p=p_qp`. At every proposed
evader switch require `S_e=0`; at every proposed pursuer switch require
`S_p=0`. The costates satisfy

\[
\begin{aligned}
p_x'&=q_ep_y, &p_y'&=-q_ep_x,\\
p_\psi'&=p_x\sin\psi-p_y\cos\psi,\\
p_{q_e}'&=-(p_xy-p_yx-p_\psi)+p_{q_e}/\bar T,\\
p_{q_p}'&=-p_\psi+p_{q_p}/\bar T.
\end{aligned}
\]

At collision contact angle `alpha`,

\[
z_c=(\beta\cos\alpha,\beta\sin\alpha,\psi_c,q_{e,c},q_{p,c}),
\]

and the target-normal condition is

\[
p_c=\lambda(\cos\alpha,\sin\alpha,0,0,0).
\]

For a free interior contact time, also require `H(z_c,p_c)=0`. These equations,
the selected slice constraints, total duration, and every switch condition
form the nonlinear multiple-shooting residual.

## 6. Code now available

`analytical_segments.py` contains exact yaw-rate and heading formulas plus
high-accuracy quadrature of the analytical complex position integral.

`shooting_reference.py` adds:

- contact state and target-normal costate construction;
- the Hamiltonian and pointwise saddle rudders;
- state-costate characteristic dynamics;
- backward propagation of proposed bang segments;
- a check against the independent exact state flow;
- switch residual extraction; and
- the five-state reflection symmetry.

This is the machinery needed by a nonlinear shooting solver. It deliberately
does not call an arbitrary bang sequence an analytical solution.

## 7. Boundary-generator sequence

1. **No switches:** sample contact variables and propagate all four bang pairs
   backward. Retain only candidates meeting a requested
   `(psi,q_e,q_p,tau)` slice and the Hamiltonian conditions.
2. **One switch:** enumerate which vessel switches. Solve for contact variables
   and two durations, including the corresponding zero switch function.
3. **Two switches:** enumerate both switch orders and solve the full residual.
4. **Expand patterns only when needed:** add a switch where lower-switch
   families leave a gap or violate the saddle control signs.
5. **Select the barrier:** reject negative durations, wrong control signs,
   missed first contacts, and dominated characteristics.
6. **Compare with PINN:** plot retained `(x,y)` points against `V=0` at the
   identical `(psi,q_e,q_p,tau)` and report mean and 95th-percentile distances.

This reference is semi-analytic and grid-free. State segments are analytical;
only switch variables and branch intersections are solved numerically, which
is the same division of work used by Mitchell's almost-analytic solution.
