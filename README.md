# Sookshma ASV HJI reachability

This repository computes collision backward reachable tubes for two
twin-thruster autonomous surface vessels (ASVs). Each vessel uses a coupled
three-degree-of-freedom manoeuvring model. The full pursuit-evasion problem has
nine relative states and is solved with a DeepReach-style physics-informed
neural network.

The final formulation is a two-player **Hamilton-Jacobi-Isaacs (HJI)** game.
The pursuer minimizes the value and tries to cause capture; the evader
maximizes it and tries to avoid capture. The danger set is $\{V\leq0\}$ and
the capture boundary is $\{V=0\}$.

The single-player HJB code in `src/hjb.py` is a special case with a fixed
evader policy. The full neural solver uses the HJI formulation in
`train_overnight.py` and `src/train_hji.py`.

## 1. Three-degree-of-freedom vessel model

For either vessel,

$$
\eta=\begin{bmatrix}x&y&\psi\end{bmatrix}^{\!\top},
\qquad
\nu=\begin{bmatrix}u&v&r\end{bmatrix}^{\!\top},
$$

where $u$, $v$, and $r$ are surge velocity, sway velocity, and yaw rate. The
kinematics are

$$
\dot\eta=
\begin{bmatrix}
\cos\psi&-\sin\psi&0\\
\sin\psi& \cos\psi&0\\
0&0&1
\end{bmatrix}\nu.
$$

The manoeuvring equation is

$$
\boxed{
M\dot\nu+C(\nu)\nu+D(\nu)\nu=\tau,
\qquad
\dot\nu=M^{-1}\!\left[\tau-C(\nu)\nu-D(\nu)\nu\right],}
$$

with generalized force

$$
\tau=\begin{bmatrix}\tau_u&0&\tau_r\end{bmatrix}^{\!\top}.
$$

### Mass, Coriolis, and damping

The full HJI solver uses

$$
M=
\begin{bmatrix}
M_{11}&0&0\\
0&M_{22}&M_{23}\\
0&M_{32}&M_{33}
\end{bmatrix}
=
\begin{bmatrix}
21.7200&0&0\\
0&29.2140&0.7626\\
0&0.7614&2.8632
\end{bmatrix}.
$$

Define $\Delta=M_{22}M_{33}-M_{23}M_{32}$. A yaw moment changes both sway and
yaw acceleration:

$$
\begin{bmatrix}\dot v\\\dot r\end{bmatrix}_{\tau_r}
=\frac{1}{\Delta}
\begin{bmatrix}-M_{23}\\M_{22}\end{bmatrix}\tau_r.
$$

The HJI implementation evaluates

$$
C(\nu)\nu=
\begin{bmatrix}
-(M_{22}v+M_{23}r)r\\
M_{11}ur\\
(M_{22}v+M_{23}r)u-M_{11}uv
\end{bmatrix}.
$$

The identified damping is $D(\nu)\nu=[X_D,Y_D,N_D]^\top$, where

$$
\begin{aligned}
X_D={}&D_{x,u}u+D_{x,u^2}u^2+D_{x,v^2}v^2+D_{x,r^2}r^2
 +D_{x,vr}vr+D_{x,u^3}u^3\\
&+D_{x,uv^2}uv^2+D_{x,ur^2}ur^2+D_{x,uvr}uvr+D_{x,|u|u}|u|u,\\[1mm]
Y_D={}&D_{y,v}v+D_{y,r}r+D_{y,uv}uv+D_{y,ur}ur+D_{y,v^3}v^3+D_{y,r^3}r^3\\
&+D_{y,u^2v}u^2v+D_{y,u^2r}u^2r+D_{y,v^2r}v^2r+D_{y,vr^2}vr^2
 +D_{y,|v|v}|v|v+D_{y,u|v|}u|v|,\\[1mm]
N_D={}&D_{n,v}v+D_{n,r}r+D_{n,uv}uv+D_{n,ur}ur+D_{n,v^3}v^3+D_{n,r^3}r^3\\
&+D_{n,u^2v}u^2v+D_{n,u^2r}u^2r+D_{n,v^2r}v^2r+D_{n,vr^2}vr^2
 +D_{n,|r|r}|r|r+D_{n,u|r|}u|r|.
\end{aligned}
$$

The coefficients are in `config/vessel_config.yaml`. The full run uses
`theta_anneal` for both vessels and subtracts this damping vector.

## 2. Physical twin-thruster set

The port and starboard thrusters are forward-only:

$$
0\leq F_p,F_s\leq F_{\max},
\qquad
F_{\max}=1.82\ \mathrm{kgf}\times9.80665
=17.848103\ \mathrm{N}.
$$

The lateral arm is $d=0.21\ \mathrm{m}$. The allocation and inverse allocation
are

$$
\boxed{
\tau_u=F_p+F_s,
\qquad
\tau_r=d(F_p-F_s),}
$$

$$
F_p=\frac12\left(\tau_u+\frac{\tau_r}{d}\right),
\qquad
F_s=\frac12\left(\tau_u-\frac{\tau_r}{d}\right).
$$

The exact feasible region in $(\tau_u,\tau_r)$ is a diamond:

$$
0\leq\tau_u\leq2F_{\max},
\qquad
|\tau_r|\leq d\min\!\left(\tau_u,2F_{\max}-\tau_u\right).
$$

Numerically,

$$
0\leq\tau_u\leq35.696206\ \mathrm{N},
\qquad
|\tau_r|\leq3.748102\ \mathrm{N\,m}.
$$

## 3. Ellipse used in the HJI Hamiltonian

The current HJI formulation uses a smooth ellipse contained inside the
physical thrust diamond. Every point in this ellipse maps to valid
forward-only port and starboard forces.

Its center and semi-axes are

$$
\bar\tau=
\begin{bmatrix}F_{\max}\\0\end{bmatrix},
\qquad
\alpha_u=\frac{F_{\max}}{\sqrt2}=12.620515\ \mathrm{N},
\qquad
\alpha_r=\frac{dF_{\max}}{\sqrt2}=2.650308\ \mathrm{N\,m}.
$$

With $\Sigma=\operatorname{diag}(\alpha_u^2,\alpha_r^2)$, the control set is

$$
\boxed{
\mathcal U_{\mathrm{ell}}
=\left\{\tau:\ (\tau-\bar\tau)^\top
\Sigma^{-1}(\tau-\bar\tau)\leq1\right\}.}
$$

Equivalently,

$$
\left(\frac{\tau_u-F_{\max}}{\alpha_u}\right)^2
+\left(\frac{\tau_r}{\alpha_r}\right)^2\leq1.
$$

This is a conservative actuator approximation. The current model holds the
ellipse constant with speed and uses the static T200 16 V force limit.

## 4. Nine-state relative game

The pursuer is denoted by $i$ and the evader by $e$. The evader position is
expressed in the pursuer body frame:

$$
\boxed{
\zeta=
\begin{bmatrix}
X&Y&\psi&u_e&v_e&u_i&v_i&r_e&r_i
\end{bmatrix}^{\!\top}\in\mathbb R^9,}
$$

where $\psi=\psi_e-\psi_i$. The relative kinematics are

$$
\begin{aligned}
\dot X&=u_e\cos\psi-v_e\sin\psi-u_i+r_iY,\\
\dot Y&=u_e\sin\psi+v_e\cos\psi-v_i-r_iX,\\
\dot\psi&=r_e-r_i.
\end{aligned}
$$

For $j\in\{i,e\}$,

$$
\dot\nu_j=M^{-1}
\left[\tau_j-C(\nu_j)\nu_j-D(\nu_j)\nu_j\right].
$$

Separating the thrust-independent terms produces

$$
\boxed{
\dot\zeta=a_0(\zeta)+G_i\tau_i+G_e\tau_e.}
$$

For either vessel, the velocity-state input block is

$$
G_\nu=
\begin{bmatrix}
1/M_{11}&0\\
0&-M_{23}/\Delta\\
0&M_{22}/\Delta
\end{bmatrix}.
$$

$G_i$ and $G_e$ place this block in the corresponding pursuer and evader
velocity rows of the nine-state system.

## 5. Capture target and game value

For collision radius $\rho=1\ \mathrm{m}$, the target function is

$$
\boxed{
\ell(\zeta)=\sqrt{X^2+Y^2}-\rho.}
$$

With terminal time zero, backward time $t\in[-T,0]$, and $T=20\ \mathrm{s}$,
the lower-game value is conceptually

$$
V(\zeta,t)
=\sup_{\tau_e(\cdot)}\inf_{\tau_i(\cdot)}
\min_{s\in[t,0]}\ell(\zeta(s)).
$$

The pursuer minimizes this value and the evader maximizes it.

## 6. Closed-form Isaacs Hamiltonian

Let $p=\nabla_\zeta V$. The full Hamiltonian is

$$
H(\zeta,p)
=\min_{\tau_i\in\mathcal U_{\mathrm{ell}}}
\max_{\tau_e\in\mathcal U_{\mathrm{ell}}}
p^\top\left(a_0+G_i\tau_i+G_e\tau_e\right).
$$

Define the two control-costate directions

$$
c_i=G_i^\top p
=\begin{bmatrix}
p_{u_i}/M_{11}\\
(M_{22}p_{r_i}-M_{23}p_{v_i})/\Delta
\end{bmatrix},
$$

$$
c_e=G_e^\top p
=\begin{bmatrix}
p_{u_e}/M_{11}\\
(M_{22}p_{r_e}-M_{23}p_{v_e})/\Delta
\end{bmatrix}.
$$

For numerical stability,

$$
R(c)=\sqrt{c^\top\Sigma c+\varepsilon_H},
\qquad \varepsilon_H=10^{-6}.
$$

The Hamiltonian evaluated during training is

$$
\boxed{
H(\zeta,p)
=p^\top a_0(\zeta)
+\bar\tau^\top c_i-R(c_i)
+\bar\tau^\top c_e+R(c_e).}
$$

Since $\bar\tau=(F_{\max},0)^\top$, the code uses

$$
H=p^\top a_0
+F_{\max}c_{i,u}-R(c_i)
+F_{\max}c_{e,u}+R(c_e).
$$

The saddle controls are

$$
\boxed{
\tau_i^*=\bar\tau-\frac{\Sigma c_i}{R(c_i)},
\qquad
\tau_e^*=\bar\tau+\frac{\Sigma c_e}{R(c_e)}.}
$$

Before training, the code checks the closed form against explicit sampling of
3,000 ellipse points. It also converts $\tau_i^*$ and $\tau_e^*$ back to
$F_p,F_s$ and verifies the physical thruster limits.

## 7. HJI variational inequality

The backward reachable tube solves

$$
\boxed{
\min\left\{
V_t(\zeta,t)+H\!\left(\zeta,\nabla_\zeta V\right),
\ \ell(\zeta)-V(\zeta,t)
\right\}=0,}
$$

with terminal condition

$$
\boxed{V(\zeta,0)=\ell(\zeta).}
$$

The obstacle term $\ell-V$ makes the solution a tube. A state that can reach
the collision set before the terminal time remains in the danger set.

$$
\begin{aligned}
V(\zeta,t)&<0 &&\Rightarrow \text{danger / guaranteed capture},\\
V(\zeta,t)&=0 &&\Rightarrow \text{capture boundary},\\
V(\zeta,t)&>0 &&\Rightarrow \text{evader can avoid capture}.
\end{aligned}
$$

## 8. Neural value function

The network does not use analytical values or a state-space grid as training
labels. It learns by minimizing the HJI residual at random collocation points.

The production network has three sine hidden layers, 512 neurons per layer,
SIREN frequency $\omega_0=30$, and one scalar output. Its raw input is

$$
(X,Y,\psi,u_e,v_e,u_i,v_i,r_e,r_i,t).
$$

The periodic heading is encoded as $(\cos\psi,\sin\psi)$. All other inputs are
scaled to $[-1,1]$, so the first layer receives 11 features.

The exact-terminal parameterization is

$$
\boxed{
V_\theta(\zeta,t)
=\ell(\zeta)+t\,\operatorname{softplus}
\!\left(N_\theta(\zeta,t)\right).}
$$

Because $t\leq0$ and softplus is nonnegative,
$V_\theta(\zeta,0)=\ell(\zeta)$ exactly and $V_\theta\leq\ell$. Automatic
differentiation supplies $V_t$ and all nine state derivatives.

## 9. Collocation sampling

A collocation point is a randomly sampled state and time where the HJI equation
is enforced. It has no analytical target value.

| Variable | Minimum | Maximum |
|---|---:|---:|
| $X$ | $-15\ \mathrm{m}$ | $15\ \mathrm{m}$ |
| $Y$ | $-15\ \mathrm{m}$ | $15\ \mathrm{m}$ |
| $\psi$ | $-\pi$ | $\pi$ |
| $u_e,u_i$ | $-0.2\ \mathrm{m/s}$ | $1.2\ \mathrm{m/s}$ |
| $v_e,v_i$ | $-0.6\ \mathrm{m/s}$ | $0.6\ \mathrm{m/s}$ |
| $r_e,r_i$ | $-1.5\ \mathrm{rad/s}$ | $1.5\ \mathrm{rad/s}$ |
| $t$ | $-20\ \mathrm{s}$ | $0$ |

Every update draws 65,536 new spatial states uniformly from this box. Time is
uniformly sampled from the active backward horizon.

## 10. Time curriculum and loss

Let $k$ be the update, $K=150{,}000$, warmup $k_w=10{,}000$, and curriculum
fraction $f_c=0.5$. The active horizon is

$$
T_k=10^{-3}+T\,
\min\!\left(1,
\max\!\left(0,\frac{k-k_w}{f_cK}\right)\right),
\qquad
t\sim\mathcal U[-T_k,0].
$$

The full 20-second horizon is reached at step 85,000. Training then continues
at the full horizon for 65,000 updates.

At collocation point $q$,

$$
r_q=\min\left(
V_t+H(\zeta,\nabla V),\ \ell-V
\right).
$$

For batch size $B=65{,}536$, the training objective is

$$
\boxed{
\mathcal L(\theta)=\frac1B\sum_{q=1}^{B}r_q^2.}
$$

| Training setting | Value |
|---|---:|
| Optimizer | Adam |
| Learning rate | $2\times10^{-5}$ |
| Updates | 150,000 |
| Batch size | 65,536 |
| Hidden layers | 3 |
| Width | 512 |
| Gradient-norm limit | 1.0 |
| Checkpoint interval | 5,000 updates |
| Device | CUDA GPU |

```mermaid
flowchart LR
    A[Sample states and times] --> B[Scale and encode heading]
    B --> C[SIREN value]
    C --> D[Automatic derivatives]
    D --> E[Isaacs Hamiltonian]
    E --> F[HJI-VI residual]
    F --> G[Mean squared loss]
    G --> H[Adam update]
```

## 11. Run the full training

```bash
pip install torch numpy pyyaml matplotlib

nohup python3 train_overnight.py \
  --device cuda \
  --iters 150000 \
  --hidden 512 \
  --layers 3 \
  --batch 65536 \
  --lr 2e-5 \
  --warmup 10000 \
  --curric-frac 0.5 \
  --save-every 5000 \
  --out out_hji \
  > train.log 2>&1 &
```

Monitor it with

```bash
tail -f train.log
```

Resume from the latest checkpoint with

```bash
python3 train_overnight.py \
  --device cuda --iters 150000 --hidden 512 --layers 3 \
  --batch 65536 --lr 2e-5 --warmup 10000 \
  --curric-frac 0.5 --save-every 5000 \
  --out out_hji --resume
```

If GPU memory is insufficient, reduce the batch to 32,768 or 16,384.

## 12. Outputs

| Output | Meaning |
|---|---|
| `out_hji/ckpt_*.pt` | network, optimizer, update, and loss history |
| `out_hji/danger_safe_*.png` | head-on diagnostic at each checkpoint |
| `out_hji/danger_safe.png` | latest diagnostic image |
| `train.log` | loss, horizon, speed, elapsed time, and ETA |

The plotted danger map is only a two-dimensional slice of the nine-dimensional
solution. It fixes $\psi=\pi$, $u_e=u_i=0.8\ \mathrm{m/s}$, and all sway and
yaw rates to zero.

## 13. Verification

The trained model is checked through:

1. vessel dynamics and force-allocation tests;
2. closed-form Hamiltonian versus explicit min-max control sampling;
3. physical feasibility of the saddle controls;
4. HJI residuals on held-out collocation points;
5. exact terminal values at $t=0$;
6. nesting of the danger tube as the horizon grows;
7. closed-loop rollouts under the gradient-derived saddle controls;
8. comparison with the independent three-state Merz barrier in `asv3_state/`.

These checks validate the numerical method for the implemented dynamics.
Validation against the physical vessel still requires independent sea-trial
data.

## 14. Repository map

```text
config/
  vessel_config.yaml       mass, added mass, damping, and thruster data
  game_config.yaml         capture radius, horizon, and coefficient choices
src/
  dynamics.py              dimensional three-DOF vessel model
  thruster.py              T200 conversion and physical force allocation
  hji_torch.py             nine-state game drift and Isaacs Hamiltonian
  hjb_torch.py             shared differentiable vessel physics
  pinn.py                  periodic SIREN and exact terminal condition
  train_hji.py             config-driven development trainer
  hji_check.py             Hamiltonian and actuator checks
  verify_hji.py            rollout verification harness
train_overnight.py         self-contained production GPU trainer
asv3_state/                analytical three-state verification benchmark
hji_verification/          KCS and five-state verification work
```

## References

- T. I. Fossen, *Handbook of Marine Craft Hydrodynamics and Motion Control*.
- S. Bansal and C. J. Tomlin, *DeepReach: A Deep Learning Approach to
  High-Dimensional Reachability*, 2021.
- A. W. Merz, *The Game of Two Identical Cars*, 1972.
- I. M. Mitchell, *A Robust Controlled Backward Reach Tube with (Almost)
  Analytic Solution for Two Dubins Cars*, 2020.
