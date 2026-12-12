# How the original DeepReach paper verified its neural HJI solution

Source: Bansal and Tomlin, *DeepReach: A Deep Learning Approach to
High-Dimensional Reachability*, ICRA 2021, DOI
[10.1109/ICRA48506.2021.9561949](https://doi.org/10.1109/ICRA48506.2021.9561949),
open version [arXiv:2011.02082](https://arxiv.org/abs/2011.02082).

## Training supervision

DeepReach did not train on analytical or grid-computed value labels. It used:

1. the known terminal condition `V(x,T)=l(x)`; and
2. the HJI variational-inequality residual at randomly sampled state-time
   points.

The Air3D network had three hidden layers of width 512 with sine activations.
The authors pretrained the terminal condition for 10,000 iterations and then
used a 100,000-iteration time curriculum. Each training iteration sampled
65,000 spatial states uniformly. Adam used learning rate `1e-4`.

The independent reference solutions were used after training.

## 3D Air3D: quantitative ground-truth verification

This is the paper's strongest validation experiment.

### Analytical barrier

The DeepReach zero level set was compared with the published Mitchell/Merz
almost-analytical BRT boundary. The reported mean-squared error was

\[
1.9\times 10^{-4}.
\]

The analytical construction supplies the boundary, rather than the value at
every state. The conference paper does not state the exact boundary-MSE formula
or point weighting in enough detail to reproduce that scalar from the text
alone.

### Grid HJI value function

To verify the full learned value field, the authors separately solved the HJI
VI with the Level Set Toolbox on a `101 x 101 x 101` grid. The reported value
MSE was

\[
1.01\times 10^{-4}.
\]

They plotted the grid and neural value slices at relative heading
`theta=pi/2` and overlaid their zero sublevel sets.

### Set-classification error

They also measured BRT volume error: the proportion of the sampled/grid domain
where the neural and reference zero-sublevel classifications disagreed. The
reported value was

\[
0.43\%.
\]

This evaluates the safety classification directly instead of relying only on
value MSE.

### Architecture robustness

Sine, ReLU, tanh, and sigmoid networks were evaluated with five random seeds.
The sine network had lower analytical-boundary MSE and BRT volume error. This
experiment supported the use of SIREN because HJI controls depend on value
gradients.

## 6D two-vehicle game: reduction to the validated 3D game

The same two vehicles were represented in six absolute states. A six-dimensional
grid solution was unavailable, so the learned value was projected to the
three-dimensional relative coordinates and compared with the same analytical
barrier. The reported MSE was

\[
2.1\times 10^{-4}.
\]

This is a useful dimensional-scaling check, although the underlying value
function has the same relative-coordinate structure as the 3D problem.

## 9D three-vehicle game: behavioral evidence

No exact or grid-computed 9D reference was available. Verification consisted
of:

- plotting a 2D slice of the learned BRT;
- comparing it with the union of pairwise 3D BRTs;
- identifying additional states attributed to three-way interaction;
- simulating one state inside that additional region, where the adversarial
  pursuer forced a collision; and
- simulating one state just outside it, where the evaders avoided collision.

These experiments demonstrate plausible closed-loop behavior. They do not
measure the error of the complete 9D value function or BRT.

## 10D narrow-passage game: controller demonstrations

No independent 10D reference was available. The authors demonstrated several
closed-loop trajectories using the gradient-derived safety controller. The
vehicles avoided collision and reached their targets in the shown scenarios.

The paper explicitly acknowledges that neural prediction errors prevent the
original method from providing a theoretical safety guarantee for these
high-dimensional results.

## What the released validation code checks

The original repository's Air3D validation script:

- loads a MATLAB reference value array;
- evaluates the neural network on the same state slice;
- unnormalizes the neural values;
- classifies the reference and neural BRTs using approximately `V<=0`; and
- overlays the classifications and plots both value fields.

Thus their visual comparison uses independent reference values at evaluation
time. These values are not part of the training loss.

## Verification standard for our five-state KCS result

Our KCS validation should reproduce all applicable DeepReach checks and add
characteristic checks that the original paper could not perform in high
dimensions:

1. **Training remains label-free:** terminal condition plus held-out HJI-VI
   residual only.
2. **Boundary reference:** compare `V=0` with certified semi-analytic
   characteristic points at fixed `(psi,q_e,q_p,tau)`.
3. **Boundary value error:** report `V_theta(z_ref)^2` on characteristic
   boundary points.
4. **Geometric error:** report symmetric Chamfer and normal-direction distances
   between the neural and characteristic boundaries.
5. **Classification error:** sample points on both sides of every certified
   boundary and measure safe/unsafe disagreement.
6. **Gradient and control error:** compare neural gradients and bang-rudder
   decisions with characteristic costates and controls.
7. **Closed-loop rollouts:** test states inside, outside, and close to the
   predicted boundary under both saddle controls.
8. **Held-out PDE tests:** report mean, 95th percentile, and maximum HJI-VI
   residual on samples that were never used for optimization.
9. **Multiple seeds:** repeat training and report boundary variability.
10. **Characteristic certificates:** verify terminal normal, switching zeros,
    Hamiltonian constancy, first contact, symmetry, and solver convergence.

This gives the KCS PINN the same three-state validation standard used by
DeepReach while providing stronger evidence for the genuinely five-dimensional
case without solving a five-dimensional spatial grid.
