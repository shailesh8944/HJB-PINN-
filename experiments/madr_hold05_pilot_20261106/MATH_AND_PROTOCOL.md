# Mathematical description of the diagnostic

This is a MADR-style adaptation to the frozen 9D vessel game, not a full
reproduction of the paper or a certified reachability solution.

## Game and value

The relative state is

\[
z=(X,Y,\psi,u_e,v_e,u_p,v_p,r_e,r_p).
\]

The capture function and trajectory payoff are

\[
\ell(z)=\sqrt{X^2+Y^2}-1,\qquad
J=\min_{0\le s\le\tau}\ell(z(s)).
\]

The pursuer minimizes this payoff; the evader maximizes it. Feedback/nonanticipative
strategies matter: optimizing two finite open-loop lists is not a solution of
the unrestricted differential game. With negative remaining time t=-tau, the
HJI variational inequality implemented here is

\[
\min\{V_t+H(z,\nabla V),\ell(z)-V\}=0,
\qquad V(z,0)=\ell(z),
\]

\[
H(z,q)=\min_{a_p}\max_{a_e}q^Tf(z,a_p,a_e).
\]

The independent, additive control channels allow these instantaneous min/max
operations to commute. This does not justify exchanging arbitrary full-game
open-loop optimization orders.

## Network and raw controls

A SIREN with three hidden layers of width 512 represents a correction. Let
R be port/starboard reflection. The implemented parameterization is

\[
V_\theta(z,t)=\ell(z)+\frac{t}{2}
\left[\operatorname{softplus}N_\theta(z,t)+
\operatorname{softplus}N_\theta(Rz,t)\right].
\]

This imposes the terminal condition, reflection symmetry and V <= ell. It does
not impose time monotonicity, the payoff floor, accurate derivatives, or
game-optimal controls. A smooth symmetric value has zero odd derivatives at
the exact invariant head-on state; whether a nonzero branch is necessary must
be established separately.

Each vessel has an elliptical input set

\[
\left(\frac{F-F_{\max}}{\alpha_u}\right)^2+
\left(\frac{M}{\alpha_r}\right)^2\le1.
\]

For vessel i, the control-relevant derivatives are

\[
c_{F,i}=V_{u_i}/M_{11},\qquad
c_{M,i}=(M_{22}V_{r_i}-M_{23}V_{v_i})/\Delta,
\quad \Delta=M_{22}M_{33}-M_{23}M_{32}.
\]

The pursuer chooses the negative support direction and the evader the positive
direction. The inherited implementation rounds the denominator with
epsilon=1e-6. Thus a wrong surge derivative can reverse the thrust choice even
when yaw is zero for a mathematically valid symmetry reason. No guidance law,
branch selector, yaw floor or follow filter is applied.

## Training targets and loss

After 500 PDE updates, collect two separate target datasets:

\[
\hat V_p\approx\min_{\mathbf a_p}J(\mathbf a_p,\pi_e^\theta),\qquad
\hat V_e\approx\max_{\mathbf a_e}J(\pi_p^\theta,\mathbf a_e).
\]

Each opponent responds to the state actually visited by each candidate
trajectory. Search uses Gaussian samples around the best sequence, with three
piecewise-constant control segments, 48 candidates and three refinement rounds.
Rollouts use the frozen plant with RK4 and 0.05 s control updates. The entire
short horizon is simulated, so no learned terminal cost is needed here.

At each refresh, the 768 states are divided among tau = 0.125, 0.25 and 0.5 s.
There are 256 states at the full 0.5 s horizon. The targets are detached before
optimizing the value network:

\[
L=\mathbb E|\min(V_t+H,\ell-V)|
+10\left(\mathbb E|V_\theta-\hat V_p|
+\mathbb E|V_\theta-\hat V_e|\right).
\]

PDE-only runs omit the last two terms. Both variants otherwise share network,
initialization seeds, PDE sampling streams, optimizer and update budget.
Teacher targets are refreshed every 500 updates and replace the current set;
this pilot does not use an accumulating replay buffer.

These targets improve against a learned opponent under a finite search. They
are neither independent ground truth nor certified minimax bounds. The two
targets can disagree. Target agreement alone cannot establish correctness.

## Evaluation and advancement

Let Jself be the raw policy pair's payoff. A separate fixed Sobol library of
384 five-segment sequences searches each player against the opponent feedback.
The measured opportunities for improvement are

\[
G_p=\max(0,J_{self}-\min J_p),\qquad
G_e=\max(0,\max J_e-J_{self}).
\]

These are discovered payoff improvements, not certified exploitability upper
bounds. They also do not imply that changing an action rescues a state from
which capture is inevitable. All actions and values are measured before
claiming an improvement in escape behavior.

The sampled interval is [min(Jself,min Jp), max(Jself,max Je)]. Distance from
Vtheta to this interval measures consistency with the searched responses; it
is not true value-function error. A false-safe counterexample here means
Vtheta > 0.05 m while a finer-step pursuer response achieves < -0.05 m against
the learned evader. It disproves that learned evader's claimed safety at this
state, not necessarily optimal evader safety.

Acceptance also requires finite outputs, terminal/reflection, VI, payoff
floor, time monotonicity, domain containment and integration refinement.
The same thresholds remain in force for the extended hold. Passing the reused
validation anchors triggers an unseen-state test; it does not automatically
authorize a longer horizon or deployment.

## Sources

- Feng, Qiu and Bansal, *Bridging Model Predictive Control and Deep Learning
  for Scalable Reachability Analysis*: https://arxiv.org/abs/2505.03830
- Teoh et al., *MADR: MPC-guided Adversarial DeepReach*:
  https://arxiv.org/abs/2510.18845
- Project source/config snapshots and numerical checks are retained with each
  run. ExactBC/nonnegativity/reflection, RK4, sampling and stage gates above
  are explicitly project choices rather than claims about the paper's recipe.
