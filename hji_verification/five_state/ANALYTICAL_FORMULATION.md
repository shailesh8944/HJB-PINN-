# Analytical formulation of the five-state KCS HJI game

## 1. Physical vessel model

For each identical KCS vessel, retain constant surge speed `U` and first-order
Nomoto yaw dynamics:

\[
\dot X_i=U\cos\chi_i,\qquad
\dot Y_i=U\sin\chi_i,\qquad
\dot\chi_i=r_i,
\]

\[
T\dot r_i+r_i=K\delta_i,
\qquad \delta_i\in[-\delta_{\max},\delta_{\max}].
\]

The verified reference values are

\[
U=24\ {\rm kn}=12.3466667\ {\rm m/s},\quad
K=0.0703185216\ {\rm s^{-1}},\quad
T=34.2848522\ {\rm s},\quad
\delta_{\max}=35^\circ=0.6108652382\ {\rm rad}.
\]

The constant-speed steady yaw-rate scale is

\[
r_{\max}=K\delta_{\max}=0.0429551405\ {\rm rad/s}
=2.46114826^\circ/{\rm s}.
\]

## 2. Relative coordinates

Let `e` denote the evader and `p` the pursuer. Define the relative position of
the pursuer from the evader, expressed in the evader body frame,

\[
\begin{bmatrix}X\\Y\end{bmatrix}
=R(-\chi_e)
\left(
\begin{bmatrix}X_p\\Y_p\end{bmatrix}
-
\begin{bmatrix}X_e\\Y_e\end{bmatrix}
\right),
\qquad
\psi=\chi_p-\chi_e.
\]

Differentiating the rotating-frame coordinates gives

\[
\begin{aligned}
\dot X&=-U+U\cos\psi+r_eY,\\
\dot Y&=U\sin\psi-r_eX,\\
\dot\psi&=r_p-r_e,\\
T\dot r_e+r_e&=K\delta_e,\\
T\dot r_p+r_p&=K\delta_p.
\end{aligned}
\]

The terms `r_e Y` and `-r_e X` arise because the relative frame rotates with
the evader.

## 3. Nondimensionalization

Choose

\[
R=\frac{U}{K\delta_{\max}}=287.431645\ {\rm m}=1.24970L_{pp}
\]

and define

\[
x=\frac XR,\quad y=\frac YR,\quad
q_e=\frac{r_e}{K\delta_{\max}},\quad
q_p=\frac{r_p}{K\delta_{\max}},\quad
u_i=\frac{\delta_i}{\delta_{\max}},
\]

\[
s=t\frac UR=tK\delta_{\max}.
\]

Thus `u_e,u_p in [-1,1]`, and one normalized time unit equals
`R/U=23.2801008 s`. The normalized Nomoto time constant is

\[
\bar T=T\frac UR=TK\delta_{\max}=1.4727106415.
\]

With prime denoting differentiation with respect to `s`, the five-state system
is

\[
\boxed{
\begin{aligned}
x'&=-1+\cos\psi+q_ey,\\
y'&=\sin\psi-q_ex,\\
\psi'&=q_p-q_e,\\
q_e'&=\frac{u_e-q_e}{\bar T},\\
q_p'&=\frac{u_p-q_p}{\bar T}.
\end{aligned}}
\]

## 4. Collision target and value function

For normalized capture radius `beta`, define

\[
\ell(z)=\sqrt{x^2+y^2}-\beta,
\qquad z=(x,y,\psi,q_e,q_p).
\]

Therefore `ell<0` is collision, `ell=0` is the collision boundary, and
`ell>0` is separated. The benchmark uses `beta=0.5`.

For positive look-back horizon `tau`, use the lower game value

\[
V(z,\tau)=\sup_{\text{evader strategy}}\inf_{u_p}
\min_{0\le s\le\tau}\ell(z(s)).
\]

The evader maximizes separation and the pursuer minimizes it. The backward
reachable tube is

\[
\mathcal B(\tau)=\{z:V(z,\tau)\le0\}.
\]

At zero horizon,

\[
V(z,0)=\ell(z).
\]

## 5. Hamiltonian and analytical control optimization

Let

\[
p=\nabla_zV=(V_x,V_y,V_\psi,V_{q_e},V_{q_p}).
\]

Before optimizing the controls,

\[
\begin{aligned}
p\cdot f={}&V_x(-1+\cos\psi+q_ey)
+V_y(\sin\psi-q_ex)+V_\psi(q_p-q_e)\\
&+\frac{V_{q_e}}{\bar T}(u_e-q_e)
+\frac{V_{q_p}}{\bar T}(u_p-q_p).
\end{aligned}
\]

The Isaacs Hamiltonian is

\[
H(z,p)=\max_{u_e\in[-1,1]}\min_{u_p\in[-1,1]}p\cdot f.
\]

Because the two controls occur in separate linear terms, the optimization is
exact:

\[
u_e^*=\operatorname{sign}(V_{q_e}),\qquad
u_p^*=-\operatorname{sign}(V_{q_p}).
\]

Hence

\[
\boxed{
\begin{aligned}
H={}&V_x(-1+\cos\psi+q_ey)
+V_y(\sin\psi-q_ex)+V_\psi(q_p-q_e)\\
&-\frac{V_{q_e}q_e}{\bar T}
-\frac{V_{q_p}q_p}{\bar T}
+\frac{|V_{q_e}|}{\bar T}
-\frac{|V_{q_p}|}{\bar T}.
\end{aligned}}
\]

If

\[
A=V_xy-V_yx-V_\psi,
\]

then the same Hamiltonian can be grouped as

\[
H=V_x(-1+\cos\psi)+V_y\sin\psi
+q_eA+q_pV_\psi
-\frac{q_eV_{q_e}+q_pV_{q_p}}{\bar T}
+\frac{|V_{q_e}|-|V_{q_p}|}{\bar T}.
\]

## 6. Five-state HJI variational inequality

Using positive look-back time, the backward reachable-tube equation is

\[
\boxed{
\max\left\{V_\tau-H(z,\nabla V),\;V-\ell(z)\right\}=0,
\qquad V(z,0)=\ell(z).}
\]

There are two branches:

1. Outside the already reached collision tube, `V<ell` and `V_tau-H=0`.
2. Once collision is reachable earlier than the horizon, the obstacle branch
   `V=ell` prevents the tube from shrinking.

## 7. Analytical solution on one bang-control segment

Between control-switching times, `u_e` and `u_p` are constants in `{ -1,+1 }`.
Starting from `q_e0,q_p0,psi0`, the yaw-rate states are exactly

\[
q_i(s)=u_i+(q_{i0}-u_i)e^{-s/\bar T}.
\]

The relative heading is also exact:

\[
\boxed{
\psi(s)=\psi_0+(u_p-u_e)s
+\bar T\left[(q_{p0}-u_p)-(q_{e0}-u_e)\right]
\left(1-e^{-s/\bar T}\right).}
\]

Let `w=x+iy` and

\[
Q_e(s)=\int_0^s q_e(\sigma)d\sigma
=u_es+\bar T(q_{e0}-u_e)(1-e^{-s/\bar T}).
\]

The position dynamics become the scalar complex linear equation

\[
w'+iq_ew=-1+e^{i\psi}.
\]

Its exact integral solution is

\[
\boxed{
w(s)=e^{-iQ_e(s)}\left[
w_0+\int_0^s e^{iQ_e(\sigma)}
\left(-1+e^{i\psi(\sigma)}\right)d\sigma
\right].}
\]

The remaining one-dimensional integral can be evaluated through complex
incomplete-gamma functions or high-accuracy quadrature. This formula is an
analytical trajectory solution for every fixed bang-control segment.

## 8. Why there is no single five-state Merz formula

In the three-state Air3D/Merz game, yaw rates are controls and switch
instantaneously. In this five-state model, controls are rudder commands and yaw
rates have memory. The switching surfaces depend on `V_qe` and `V_qp`, which
are unknown parts of the five-dimensional value gradient.

Consequently, the global solution requires finding:

- the number and ordering of rudder switches;
- the switch times where `V_qe=0` or `V_qp=0`;
- the first collision time `s_c` in `[0,tau]`; and
- the contact point satisfying `x(s_c)^2+y(s_c)^2=beta^2`.

The five-state analogue of the analytical Merz boundary is therefore a
piecewise-analytical shooting problem, rather than a single explicit curve.

## 9. Costate equations for independent shooting verification

For physical forward trajectories under the saddle controls, Pontryagin's
equations give

\[
\begin{aligned}
p_x'&=q_ep_y,\\
p_y'&=-q_ep_x,\\
p_\psi'&=p_x\sin\psi-p_y\cos\psi,\\
p_{q_e}'&=-(p_xy-p_yx-p_\psi)+\frac{p_{q_e}}{\bar T},\\
p_{q_p}'&=-p_\psi+\frac{p_{q_p}}{\bar T}.
\end{aligned}
\]

At a collision contact point with `rho=sqrt(x^2+y^2)=beta`, the terminal
normal is

\[
p(s_c)=\lambda\left(\frac{x}{\rho},\frac{y}{\rho},0,0,0\right).
\]

For an interior free contact time, the additional transversality condition is
`H(s_c)=0`. Solving these state-costate equations backward from the contact
manifold generates a reference `V=0` boundary without a spatial grid and
without neural-network values.

## 10. Verification strategy

The independent five-state reference should therefore be constructed as:

1. analytical yaw-rate and heading evolution on each bang segment;
2. high-accuracy quadrature for the relative position integral;
3. multiple-shooting/root-finding for switch and collision conditions; and
4. comparison of the resulting `V=0` slices with the PINN.

This reference is semi-analytical: the dynamics, controls, and segment
solutions are analytical; only switching times and the one-dimensional
position integrals are solved numerically.
