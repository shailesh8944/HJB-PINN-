# Three-state ASV HJI verification

This directory verifies the HJI/DeepReach pipeline on a three-state
pursuit-evasion game for two identical autonomous surface vessels (ASVs). The
reduced dynamics admit an independent, almost-analytic Merz barrier. We can
therefore check the neural solution without a state-space grid and without
using analytical values during training.

The benchmark asks:

> If the ASV game is reduced to constant speed and directly controlled,
> symmetric yaw rate, does the neural HJI method reproduce the independently
> constructed capture boundary?

For the frozen seed-0 run, the mean PINN-to-analytical zero-contour error over
23 heading slices is `0.07136 m`. This verifies the numerical methodology for
the reduced game. The calibration is derived from a symmetry-corrected
numerical plant and is not independent sea-trial validation.

## 1. Physical assumptions and calibration

For this analytical benchmark, each vessel uses constant-speed Dubins
kinematics:

$$
\dot X_i=U\cos\psi_i,\qquad
\dot Y_i=U\sin\psi_i,\qquad
\dot\psi_i=\omega_i,
\qquad |\omega_i|\leq\omega_{\max},
$$

where $i\in\{E,P\}$ denotes evader and pursuer. Surge, sway, yaw-rate and
thruster transients are deliberately removed so an independent analytical
solution is available.

`calibrate_symmetry.py` reads `../config/vessel_config.yaml`, applies the local
`symmetry_override.yaml`, simulates equal and opposite turns, and writes
`calibration.json`. The production configuration is not changed. The local
benchmark sets

| Coefficient | Production value | Benchmark value |
|---|---:|---:|
| `Dy_u_absv` | 5.81447 | 0 |
| `Dn_u_absr` | -0.209728 | 0 |

At total surge force $12\,\mathrm{N}$ and yaw moment
$\pm1.2356379\,\mathrm{N\,m}$, the corrected model gives

$$
U=0.9386667404\ \mathrm{m/s},\qquad
\omega_{\max}=0.4550997087\ \mathrm{rad/s}.
$$

The positive and negative turn radii are identical:

$$
R=\frac{U}{\omega_{\max}}=2.0625518373\ \mathrm{m}.
$$

With collision radius $\rho=1\,\mathrm{m}$ and physical horizon
$T_f=10\,\mathrm{s}$,

$$
\beta=\frac{\rho}{R}=0.4848362993,
\qquad
\tau_f=\omega_{\max}T_f=4.5509970874.
$$

The separately calculated straight equilibrium speed is
$0.7780101948\,\mathrm{m/s}$. The reduction uses the turning resultant speed
so $R=U/\omega_{\max}$ reproduces the maneuver radius. This difference is a
known limitation of the constant-speed model.

## 2. Derivation of the three relative states

Let

$$
p_i=\begin{bmatrix}X_i\\Y_i\end{bmatrix},\qquad
h(\psi_i)=\begin{bmatrix}\cos\psi_i\\\sin\psi_i\end{bmatrix},
\qquad \dot p_i=Uh(\psi_i).
$$

Place the evader at the origin and express the pursuer position in the evader
body frame:

$$
r=\begin{bmatrix}x_d\\y_d\end{bmatrix}
=R(-\psi_E)(p_P-p_E),
\qquad
\theta=\psi_P-\psi_E,
$$

with

$$
R(\alpha)=
\begin{bmatrix}
\cos\alpha&-\sin\alpha\\
\sin\alpha& \cos\alpha
\end{bmatrix}.
$$

Thus $x_d$ is forward distance in the evader frame, $y_d$ is lateral
distance, and $\theta$ is pursuer heading minus evader heading.

Let $J=\left[\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right]$. Since

$$
\frac{d}{dt}R(-\psi_E)=-\omega_EJR(-\psi_E),
$$

differentiating the relative position gives

$$
\dot r=-\omega_EJr
+R(-\psi_E)U[h(\psi_P)-h(\psi_E)].
$$

In the evader frame,

$$
R(-\psi_E)h(\psi_E)=\begin{bmatrix}1\\0\end{bmatrix},\qquad
R(-\psi_E)h(\psi_P)=\begin{bmatrix}\cos\theta\\\sin\theta\end{bmatrix},
$$

and

$$
-\omega_EJr=\begin{bmatrix}\omega_Ey_d\\-\omega_Ex_d\end{bmatrix}.
$$

Therefore

$$
\boxed{
\begin{aligned}
\dot x_d&=-U+U\cos\theta+\omega_Ey_d,\\
\dot y_d&=U\sin\theta-\omega_Ex_d,\\
\dot\theta&=\omega_P-\omega_E.
\end{aligned}}
$$

The cross terms arise because the coordinate frame rotates with the evader.

### Nondimensionalization

Define

$$
x=\frac{x_d}{R},\quad y=\frac{y_d}{R},\quad
s=\omega_{\max}t=\frac{U}{R}t,
$$

$$
\nu_E=\frac{\omega_E}{\omega_{\max}},\qquad
\nu_P=\frac{\omega_P}{\omega_{\max}},
\qquad \nu_E,\nu_P\in[-1,1].
$$

Since $R=U/\omega_{\max}$, the normalized dynamics are

$$
\boxed{
\begin{aligned}
x'&=-1+\cos\theta+\nu_Ey,\\
y'&=\sin\theta-\nu_Ex,\\
\theta'&=\nu_P-\nu_E,
\end{aligned}}
\qquad z=(x,y,\theta),
$$

where prime denotes differentiation with respect to forward normalized time
$s$. These equations are implemented in `asv_problem.py` through their
Hamiltonian.

## 3. Capture target and value function

The normalized collision target is

$$
\mathcal T=\{(x,y,\theta):x^2+y^2\leq\beta^2\}.
$$

Its signed-distance function is

$$
\boxed{\ell(z)=\sqrt{x^2+y^2}-\beta.}
$$

Hence $\ell<0$ means collision, $\ell=0$ is the target boundary, and
$\ell>0$ means separation.

For available look-back horizon $\tau$, the lower-game value is conceptually

$$
V(z,\tau)=
\sup_{\nu_E(\cdot)}\inf_{\nu_P(\cdot)}
\min_{0\leq s\leq\tau}\ell(z(s)),
$$

with the usual nonanticipative strategy interpretation. The evader maximizes
separation; the pursuer minimizes it. The backward reachable tube is

$$
\boxed{\mathcal B(\tau)=\{z:V(z,\tau)\leq0\}},
\qquad V(z,0)=\ell(z).
$$

## 4. Hamiltonian and saddle controls

Let $p=\nabla_zV=(V_x,V_y,V_\theta)$. Taking the inner product
$p^\top f$ gives

$$
\begin{aligned}
p^\top f={}&V_x(-1+\cos\theta)+V_y\sin\theta\\
&+\nu_E\left(V_x\,y-V_y\,x-V_\theta\right)+\nu_PV_\theta.
\end{aligned}
$$

Define the evader switching function

$$
\boxed{A=V_x\,y-V_y\,x-V_\theta.}
$$

The Isaacs Hamiltonian is

$$
H(z,p)=\max_{\nu_E\in[-1,1]}
\min_{\nu_P\in[-1,1]}p^\top f.
$$

Because the inputs are separate and affine,

$$
\max_{\nu_E}\nu_EA=|A|,
\qquad
\min_{\nu_P}\nu_PV_\theta=-|V_\theta|.
$$

Therefore

$$
\boxed{
H=V_x(-1+\cos\theta)+V_y\sin\theta
+\left|V_x\,y-V_y\,x-V_\theta\right|-|V_\theta|.}
$$

Away from switching surfaces, the optimal controls are

$$
\boxed{
\nu_E^\star=\operatorname{sign}(A),\qquad
\nu_P^\star=-\operatorname{sign}(V_\theta).}
$$

At $A=0$ or $V_\theta=0$, the corresponding control is set-valued.
`test_math.py` compares the closed Hamiltonian with all four explicit control
corners; the maximum recorded algebra error is below $10^{-6}$.

## 5. HJI variational inequality

Using positive look-back time, the backward-reachable-tube equation is

$$
\boxed{
\max\left(V_\tau-H(z,\nabla V),\;V-\ell(z)\right)=0,
\qquad V(z,0)=\ell(z).}
$$

It contains two branches:

1. If $V<\ell$, the obstacle is inactive and $V_\tau-H=0$.
2. Once a state is included by an earlier collision, $V=\ell$ and
   $V_\tau-H\leq0$.

The obstacle makes the reachable set a tube: a state captured before the final
time remains included. `train.py` implements the convention literally:

```python
residual = torch.maximum(
    value_t - hamiltonian(z, grad),
    value - terminal(z),
)
```

Other papers may use backward physical time and an equivalent minimum form.
Signs from different conventions must not be mixed.

## 6. Independent almost-analytic Merz solution

### Why it is almost analytic

For two identical Dubins vehicles, the barrier is generated by
piecewise-constant extremal controls. Every constant-control segment has a
closed trigonometric solution. Only the left/right branch crossover requires a
two-variable nonlinear root solve. The construction uses neither a state grid
nor neural-network values.

At fixed $\theta$, the boundary consists of a left branch, a right branch,
their nonsmooth crossover, and an active capture-circle arc.

### Closed-form trajectory families

Let $z_0=(x_0,y_0,\theta_0)$, duration $t\geq0$, and
$\sigma\in\{-1,+1\}$. Direct integration gives the three families used in
`evaluate.py`.

**Family 1: opposite saturated controls.** With
$\theta_t=\theta_0+2\sigma t$,

$$
\begin{aligned}
x(t)&=x_0\cos t+\sigma[1-\cos t+y_0\sin t
+\cos\theta_t-\cos(\theta_0+\sigma t)],\\
y(t)&=y_0\cos t+\sin t-\sigma[x_0\sin t
+\sin\theta_t-\sin(\theta_0+\sigma t)].
\end{aligned}
$$

**Family 2: equal saturated controls.** Here $\theta_t=\theta_0$,

$$
\begin{aligned}
x(t)&=x_0\cos t+\sigma[1-\cos t+y_0\sin t
-\cos\theta_0+\cos(\theta_0+\sigma t)],\\
y(t)&=y_0\cos t+\sin t-\sigma[x_0\sin t
-\sin\theta_0+\sin(\theta_0+\sigma t)].
\end{aligned}
$$

**Family 3: pursuer straight and evader saturated.** With
$\theta_t=\theta_0+\sigma t$,

$$
\begin{aligned}
x(t)&=x_0\cos t-t\sin\theta_t
+\sigma(1-\cos t+y_0\sin t),\\
y(t)&=y_0\cos t-t\cos\theta_t
+\sin t-\sigma x_0\sin t.
\end{aligned}
$$

`two_stage` composes two such segments at a control switch.

### Terminal contact and crossover

An active parameterization of the capture-circle contact states is

$$
\boxed{
z_f(\psi)=
[-\beta\sin\psi,\;-\beta\cos\psi,\;2\psi]^T.}
$$

Retrograde propagation from these states generates the barrier branches. For a
fixed nonpositive heading, there are two possible left and two possible right
constructions. Their explicit endpoint maps are implemented by `cross_xy` as
$C_L^{(i)}(t_{2+})$ and $C_R^{(j)}(t_{2-})$. The crossover solves

$$
\boxed{C_L^{(i)}(t_{2+})-C_R^{(j)}(t_{2-})=0.}
$$

For the first case pair, the implied first-switch times are

$$
t_{1+}=2t_{2+}-(2\pi+\theta),\qquad
t_{1-}=2t_{2-}+\theta.
$$

Negative durations and switches outside their segment are rejected. The code
changes the left or right case and resolves until it finds a physically valid
pair.

### Complete analytical slice

For each heading, `barrier`:

1. solves the negative-heading case;
2. selects admissible left and right branches;
3. solves their crossover;
4. samples the closed-form one-stage or two-stage extremals;
5. closes the boundary with the active target-circle arc;
6. obtains positive headings by reflection;
7. swaps the plotted coordinates because the archived MATLAB convention is
   cross-track/along-track while this code is along-track/cross-track.

The analytical step `0.025` controls curve density only. It is not a spatial
grid. `barrier(theta)` constructs the published Merz barrier and has no horizon
argument. The PINN is compared at its full 10-second horizon, where its zero
contour closely approaches that barrier.

## 7. MATLAB-to-Python conversion

The source benchmark is in
`../arch-2020-benchmark/Code/Analytic/EvaderOrigin`.

| MATLAB role | Python function | Purpose |
|---|---|---|
| `crossX.m`, `crossY.m` | `cross_xy` | Explicit crossover coordinates |
| `crossover.m`, `equality.m` | `crossover` | Root solve and valid-case selection |
| `trajODE.m`, `optTraj.m` | `traj` | Closed-form extremal propagation |
| `optTraj2.m` | `two_stage` | Two-segment composition |
| `barrier.m` | `barrier` | Branches, reflection and target-arc closure |
| `plotSlices.m` | `evaluate.py:main` | Contours and geometric errors |

`train.py` never imports `evaluate.py`, analytical points, MATLAB results or
grid values. The reference is used only after training.

## 8. DeepReach/PINN architecture

The frozen run uses `DeepReachReferenceValue` with input
$(x,y,\theta,\tau)$. State coordinates are normalized over

$$
[-1.5,4.0]\times[-2.5,2.5]\times[-\pi,\pi].
$$

The network has four sine hidden layers, 512 neurons per layer, SIREN frequency
$\omega_0=30$, and one scalar output. Its value parameterization is

$$
\boxed{V_\phi(z,\tau)=\ell(z)+25\tau N_\phi(\widehat z,\tau).}
$$

Therefore $V_\phi(z,0)=\ell(z)$ for every set of weights: the terminal
condition is exact. The factor `25` scales the learned correction; it does not
change the target or dynamics. Automatic differentiation supplies
$V_\tau,V_x,V_y,V_\theta$.

```mermaid
flowchart LR
    A[Random state-time points] --> B[Normalize]
    B --> C[4 x 512 SIREN]
    C --> D[Value = ell + 25 tau N]
    D --> E[Automatic derivatives]
    E --> F[Hamiltonian and VI residual]
    F --> G[Adam update]
```

## 9. Collocation sampling and time curriculum

A collocation point $(x_i,y_i,\theta_i,\tau_i)$ is simply a location where the
HJI equation is enforced. It does not include an analytical target value.

At optimization step $k$ of $K=100{,}000$,

$$
\boxed{
\tau_{\max}^{(k)}=4.5509970874\frac{k}{100{,}000}.}
$$

| Step | Normalized horizon | Physical horizon |
|---:|---:|---:|
| 20,000 | 0.9102 | 2 s |
| 40,000 | 1.8204 | 4 s |
| 60,000 | 2.7306 | 6 s |
| 80,000 | 3.6408 | 8 s |
| 100,000 | 4.5510 | 10 s |

Every step draws 65,000 new spatial states uniformly from the reference box.
Time is uniform on $[0,\tau_{\max}^{(k)}]$, except that the final 1,000 samples
are forced to $\tau=0$. These source samples revisit the terminal surface;
the exact parameterization fixes the value there while the VI and time
derivative are still evaluated. The curriculum first learns close to the known
terminal condition and progressively extends to ten seconds.

## 10. Loss and optimization

For each collocation point,

$$
r_{\mathrm{VI}}=
\max(V_\tau-H(z,\nabla V),\;V-\ell(z)).
$$

The batch objective is

$$
\boxed{\mathcal L(\phi)=\sum_{i=1}^{65,000}|r_{\mathrm{VI}}^{(i)}|.}
$$

Adam uses learning rate $2\times10^{-5}$. The seed-0 run used 100,000 updates
and took about 3.28 hours on the recorded RTX A4000. The method is a PINN
because the equation and target supply the loss. It is DeepReach-style because
it uses a SIREN implicit value representation, automatic differentiation,
random collocation and a time curriculum.

## 11. Evaluation and results

For each fixed heading, evaluation samples the trained value on an $x$-$y$
plotting mesh and extracts $V=0$. This mesh is used only to draw the neural
contour. The analytical curve is generated independently.

For analytical points $A$ and neural points $P$, the symmetric Chamfer error
is

$$
d_{SC}=\frac12\left[
\frac1{|A|}\sum_{a\in A}\min_{p\in P}\|a-p\|_2+
\frac1{|P|}\sum_{p\in P}\min_{a\in A}\|p-a\|_2
\right].
$$

![Twenty-three heading comparison](results/independent_validation_seed0_100k/analytical_23_headings.png)

Each loop below is a fixed-heading boundary. Stacking the loops shows the full
three-state $V=0$ boundary.

![Three-dimensional comparison](results/independent_validation_seed0_100k/asv_brt_3d_clear.png)

The independent seed-0 test uses 250,000 held-out HJI points, 100,000
structural points, 100,000 horizon-nesting points, 23 headings, and 128
near-boundary closed-loop rollouts.

| Check | Result |
|---|---:|
| Held-out residual mean | 0.008996 |
| Held-out residual P95 | 0.02302 |
| Terminal maximum error | 0 |
| Mean 23-heading contour error | 0.07136 m |
| Worst-heading mean error | 0.16176 m |
| Reflection class disagreement | 0.603% |
| Heading-periodicity class disagreement | 3.168% |
| Capture-set nesting loss | 1.037% |
| Inside-set rollout capture rate | 70.31% |
| Outside-set rollout capture rate | 6.25% |
| Rollout classification accuracy | 82.03% |

The zero contour is close to the analytical barrier. The stricter rollout test
shows that difficult states just inside $V=0$ are not captured in every
simulation, so this checkpoint is a methodology benchmark rather than a safety
certificate. See `BASELINE_VALIDATION_REPORT.md` for the complete interpretation.

## 12. Reproduction

Run these commands from this directory.

```bash
# Calibration and algebra checks
../.kcs-verification-venv/bin/python calibrate_symmetry.py
../.kcs-verification-venv/bin/python test_math.py

# Full training
../.kcs-verification-venv/bin/python train.py \
  --allow-model-derived-calibration \
  --out results/symmetry_corrected_100k_seed0 \
  --steps 100000 --points 65000 --source-points 1000 \
  --checkpoint-every 10000 --log-every 100 \
  --seed 0 --device cuda

# Independent validation
../.kcs-verification-venv/bin/python validate_baseline.py \
  baselines/symmetry_corrected_3state_seed0_100k/seed0_step100000.pt \
  --out results/independent_validation_seed0_100k \
  --device cuda --heldout 250000 --structural 100000 \
  --nesting 100000 --rollouts-per-class 64

# Three-dimensional comparison
../.kcs-verification-venv/bin/python make_3d_comparison.py \
  baselines/symmetry_corrected_3state_seed0_100k/seed0_step100000.pt \
  --out results/independent_validation_seed0_100k/asv_brt_3d_clear.png \
  --device cuda --headings 21
```

## 13. File map

| Path | Purpose |
|---|---|
| `asv_problem.py` | Constants, target and Hamiltonian |
| `model.py` | SIREN value network and derivatives |
| `train.py` | Label-free HJI training |
| `evaluate.py` | Analytical construction and contour comparison |
| `calibrate_symmetry.py` | Local maneuver calibration |
| `calibration.json` | Dimensional and normalized constants |
| `test_math.py` | Hamiltonian, normalization and terminal checks |
| `validate_baseline.py` | Held-out, structural, contour and rollout tests |
| `make_3d_comparison.py` | Three-dimensional visualization |
| `BASELINE_VALIDATION_REPORT.md` | Validation report and acceptance gates |
| `baselines/symmetry_corrected_3state_seed0_100k` | Frozen checkpoint and source snapshot |

## 14. Scope and limitations

This benchmark supports the statement that the implemented DeepReach pipeline
learns a zero level set close to the Merz barrier for the symmetry-corrected,
equal-speed, directly yaw-rate-controlled three-state ASV game.

It does not prove that the corrected coefficients match sea trials, that the
full twin-thruster ASV behaves like a Dubins vehicle, that the raw value is
equally accurate far from $V=0$, or that the network is a certified safety
controller. The full model must restore surge, sway, yaw-rate and thruster
dynamics and use held-out PDE tests, reductions, symmetry checks,
characteristics and adversarial rollouts for validation.

## References

- A. W. Merz, *The Game of Two Identical Cars*, Journal of Optimization Theory
  and Applications, 9(5), 324-343, 1972.
- I. M. Mitchell, *A Robust Controlled Backward Reach Tube with (Almost)
  Analytic Solution for Two Dubins Cars*, 2020,
  [DOI 10.29007/mx3f](https://doi.org/10.29007/mx3f).
- S. Bansal and C. J. Tomlin, *DeepReach: A Deep Learning Approach to
  High-Dimensional Reachability*, 2021.
