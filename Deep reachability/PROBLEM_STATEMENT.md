# Two-vessel collision-avoidance game

## Objective

Compute the set of initial relative vessel states from which a pursuer can force
the vessel centers to within 1 m within a specified horizon, despite the evader's
best admissible avoidance action. Both vessels optimize. This is a
Hamilton-Jacobi-Isaacs (HJI) game, not the older HJB problem with a fixed APF
evader. The older `../config/game_config.yaml` is not the specification for this
DeepReach experiment.

The evader has no destination or path-tracking objective in this game. Its
only objective is to maximize the minimum separation margin during the horizon.

## State and coordinates

The nine-dimensional state is
`z = [X, Y, psi_e - psi_i, u_e, v_e, u_i, v_i, r_e, r_i]`.
Subscript `i` denotes the pursuer and `e` the evader. `(X,Y)` is the evader's
center in the pursuer's rotating body frame: X is forward and Y is port/left.
Surge and sway velocities are in each vessel's own body frame; r is yaw rate.
Lengths use meters, time seconds, angles radians, forces newtons.

The training box is X,Y in [-15,15], relative heading in [-pi,pi], surge in
[-0.2,1.2], sway in [-0.6,0.6], and yaw rates in [-1.5,1.5]. These are sampling
bounds, not physical walls. A rollout leaving this box is flagged as out of
domain; predictions there are not validated.

## Dynamics and actions

Both vessels use the same identified 3-DOF Fossen model, with Coriolis
disabled: `M * nu_dot = tau - D(nu)*nu`. theta_anneal was identified as the
total velocity-dependent reaction, so a separate C(nu)*nu term would
double-count the vr/ur/uv coupling already present in D(nu)*nu; this was
confirmed empirically with turning-circle, zig-zag, and spiral maneuvering
tests (`output/coriolis_comparison`) before this fix, where the
Coriolis-enabled model was course-unstable (61 deg/s spiral hysteresis,
surge collapse, runaway zig-zag overshoot) and the Coriolis-disabled model
was not. The coupled mass matrix, polynomial damping, and relative
kinematics are those in `config.py`, `hydrodynamics.py`, and
`vessel_dynamics.py`.

Each physical thruster has forward-only bounds [0,17.848103] N, with arm 0.21 m.
The current Hamiltonian restricts each vessel to the same INSCRIBED ELLIPSE:

`((tau_u - Fmax)/(Fmax/sqrt(2)))^2 + (tau_r/(arm*Fmax/sqrt(2)))^2 <= 1`.

This is a conservative subset of the rectangular pair of thruster bounds.
It excludes zero total thrust and some extreme physical actions. Results
describe this elliptical game, not the full thruster rectangle. Neither vessel
uses APF in these experiments. The pursuer minimizes the value and the evader
maximizes it; the Hamiltonian is `min_tau_i max_tau_e grad(V) dot f`.

## Collision, value, and danger

The collision function is `ell(z) = sqrt(X^2 + Y^2) - 1`.
Collision occurs when `ell <= 0`; the 1 m radius is a center-separation
threshold, not the hull radius of each vessel.

The game payoff is the minimum `ell` attained anywhere during the horizon.
The pursuer tries to minimize this payoff; the evader tries to maximize it.
The value includes the initial instant, so `V(z,t) <= ell(z)` and every already
colliding state must remain in the danger set. The backward reachable tube is
`{z: V(z,t) <= 0}`. Its exact value obeys

`min(V_t + H(z,grad V), ell(z) - V) = 0`, with `V(z,0) = ell(z)`.

The network's clock is t in [-20,0]. Remaining time is s=-t. Increasing s must
not increase the exact value. The learned `{V_theta<=0}` is only an estimate;
an unshaded region in an experimental plot is not a safety certificate.
Simulating both learned policies does not establish the minimax danger set.

## Exact head-on example

Place the pursuer at world (0,0), heading 0 (east), and the evader at (8,0),
heading pi (west). Both start at surge 0.8 m/s, with zero sway and yaw rate.
Initial center separation is 8 m; clearance to the collision threshold is 7 m.
The initial closing speed is 1.6 m/s. If both maintain straight constant-speed
motion, collision begins after (8-1)/1.6 = 4.375 s. This is a geometric reference,
not the solution of the optimizing vessel game.

At terminal time and X>1,Y=0 on this slice, `V= X-1`, velocity derivatives
must be zero, and the initial remaining-time slope is `dV/ds=-1.6`.
This slope describes an infinitesimal horizon, not a constant 20 s closing rate.

A danger map fixes heading, velocities, yaw rates, and remaining time, then
varies ONLY the evader's possible relative position. The pursuer is at its
origin; a red pixel is a candidate evader position classified as dangerous by
that model. During a rollout, the slice must be recomputed for the current
heading, velocities, yaw rates, and remaining time.

## Controlled experiment protocol

The initial experiments use the original 512-wide, three-hidden-layer SIREN,
uniform samples, soft terminal loss, and the existing HJI residual. Two seeds
use identical sample streams within each comparison. They use 2,048 samples
per update, 4,000 terminal pretraining updates, and 1,200 joint updates to a 2 s
horizon. This is a bounded diagnostic budget, not a reproduction of the
65,536-sample, 60,000+100,000-update production run.

Compare raw output with `V=10+20*N`; both begin with the same physical function
by transforming the final layer. The complete loss is divided by the output
scale in the scaled experiment. Each pretraining endpoint is forked with the
same Adam state into joint learning rates 1e-4 and 1e-5. A third scaled branch
reaches the 2 s horizon halfway through and holds it for the remaining updates.
The fixed PDE weight is calibrated before pretraining, with matched samples.

Save pretraining midpoint/endpoint and joint updates 0,50,300,600,1200. Measure
terminal value error, collision coverage away from the exact boundary, terminal
velocity derivatives, initial time slope, HJI residual by encounter, obstacle
violations, and time monotonicity. Plot every saved stage. Horizon zero maps
are known exactly; positive-horizon maps are predictions requiring validation.

Choose candidates using held-out physical checks across seeds, not total loss
alone. A short run that fails these checks is not promoted to a long run.
No exact-terminal wrapper, targeted training samples, or slope penalty is
introduced in this first comparison.

The follow-up comparison forks the same scaled pretraining endpoints with
PDE weights divided by 10 and 100, and a zero-weight terminal-only control.
The control is not an HJI solution; it isolates whether joint PDE updates
cause loss of terminal accuracy. Results are in `CONTROLLED_TEST_RESULTS.md`.

The next authorized step tests exact terminal enforcement at only 0.1 s using
`V=ell+t*N`. This explicitly changes the earlier direct-output methodology.
Both seeds must pass prespecified physical checks before considering a larger
horizon. See `STEP1_EXACT_BOUNDARY_RESULTS.md`; neither seed passed all checks,
so no longer-horizon run was started.

Step 2 changes only residual scaling, still at 0.1 s: evaluate the obstacle
branch as `(ell-V)/s=N` for s=-t>0. Both seeds improve on average but fail
near-collision derivative checks. See `STEP2_BALANCED_RESIDUAL_RESULTS.md`.
The horizon has not been extended and training samples remain uniform.

Step 3 keeps the balanced residual and 0.1 s horizon, but changes half of each
training batch to near-boundary samples. The RTX A4000 run completed for both
seeds and passed all 11 unchanged validation checks. Unlike Step 2, both models
correctly classify the colliding 1.15 m rollout as dangerous. This authorizes a
bounded 0.2 s horizon test, not a production-length run yet. See
`STEP3_NEAR_BOUNDARY_SETUP.md`.

Step 4 doubled the horizon to 0.2 s with both a 3,000-update run and a slower
6,000-update curriculum with a full-horizon hold. Neither produced a stable
two-seed pass. Seed 0 briefly passed at update 3,000 in the longer run, but both
seeds failed the two worst-case encounter derivative checks at the final
checkpoint while average residuals remained good. Do not extend the horizon or
start production training. See `STEP4_HORIZON_0P2_RESULTS.md`.

Step 5 adds residual-only encounter replay: 50% uniform samples, 25%
near-boundary head-on samples, and 25% samples across four encounter types and
both 1.01-1.6 m and 4-8 m distance bands. Both seeds passed all 11 checks at
0.1 s, on arrival at 0.2 s, and after the full-horizon hold. The production
target is now 10 s rather than 20 s, with staged promotion required. See
`STEP5_ENCOUNTER_REPLAY_RESULTS.md`.

Step 6 promotes the same method to 0.5 s with a 6,000-update expansion and a
6,000-update full-horizon hold. Both seeds had small validation violations on
first arrival at 0.5 s, then passed all 11 checks after settling. This confirms
that each future horizon stage needs a hold phase. See
`STEP6_HORIZON_0P5_RESULTS.md`.

Step 7 attempts 1.0 s with 9,000 curriculum updates and a 9,000-update hold.
Both seeds preserve excellent encounter derivatives but fail the same four
global VI, obstacle, and monotonicity checks. The 2 s stage was therefore not
started. See `STEP7_HORIZON_1S_RESULTS.md`. A resumable 10 s experimental
launcher and visualization pipeline are documented in
`OFFLINE_10S_TRAINING.md`, but should not be considered validated yet.

The 1 s failure was fixed with a 0.5-weight worst-tail obstacle/monotonicity
penalty and a reduced 3e-5 hold learning rate. Both seeds passed all checks.
The method was then promoted to 2 s; a 10% broad head-on residual component
removed the final head-on VI failure, and both seeds again passed all checks.
See `STEP8_FIXED_1S_AND_2S_RESULTS.md`. The 10 s offline trainer now uses this
complete recipe.
