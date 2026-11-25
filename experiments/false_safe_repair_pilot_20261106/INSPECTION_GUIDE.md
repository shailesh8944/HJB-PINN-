# Step-by-step code inspection guide

This guide traces the exact path used by the accepted 15-second six-network
ensemble and by the false-safe audit. It separates plant dynamics, HJI game
math, neural representation, training, exported inference, controller
assistance, and the new audit.

## 1. State and constants

The training snapshot used by the ensemble is:

`experiments/frozen_plant_ladder_20261105/source_snapshot/config.py`

The state is

`z = [X, Y, psi_rel, u_e, v_e, u_p, v_p, r_e, r_p]`.

`X,Y` are the evader position in the pursuer body frame. The constants include
the coupled effective mass matrix, thruster arm and force limit, one-metre
capture radius, state domain, and 15-second time domain. The older immutable
plant snapshot in `physics_snapshots/frozen_nocoriolis_symmetric/config.py`
still has its historical 10-second default. The ladder experiment copied the
same plant constants and changed only `T_HORIZON` to 15 seconds for network
input normalisation. The exported `.npz` files confirm time bounds `[-15,0]`.

## 2. Hydrodynamic damping

`experiments/frozen_plant_ladder_20261105/source_snapshot/hydrodynamics.py`

`TA` contains the 34 identified polynomial coefficients. The two
parity-breaking coefficients are zero. `damping(u,v,r)` evaluates the surge,
sway and yaw polynomials. `nu_dot0` solves

`M nu_dot = -D(nu)`

with the coupled sway-yaw mass block. There is no separate Coriolis term.

## 3. Relative vessel dynamics and game

`experiments/frozen_plant_ladder_20261105/source_snapshot/vessel_dynamics.py`

- `drift0`, lines 14-29: relative kinematics and both vessels' uncontrolled
  velocity dynamics.
- `terminal`, lines 32-34: `ell = sqrt(X^2+Y^2)-1`.
- `_cdirs`, lines 41-48: maps the value costate into control directions while
  retaining sway-yaw added-mass coupling.
- `game_hamiltonian`, lines 51-56: closed-form pursuer-minimising,
  evader-maximising Isaacs Hamiltonian.
- `game_vi_residual`, lines 59-60:
  `min(V_t + H, ell - V)`.
- `optimal_controls`, lines 63-70: raw saddle-point surge force and yaw moment.
- `isaacs_checks`, lines 73-103: compares the closed form with a brute-force
  control-ellipse min-max.

Control effects are added through

`du += tau_u/M11`

`dv += -M23*tau_r/DELTA`

`dr +=  M22*tau_r/DELTA`.

## 4. Neural network

Base SIREN:

`experiments/frozen_plant_ladder_20261105/source_snapshot/value_network.py`

The actual runs use three hidden sine layers, 512 units each, and `w0=30`.
Heading is represented by cosine and sine. Other inputs are normalised by the
stored bounds. `value_and_grads` uses automatic differentiation to compute
`V_t` and the nine-component costate.

Exact terminal wrapper:

`experiments/frozen_plant_ladder_20261105/source_snapshot/controlled_tests.py`

`ExactBoundaryValue`, lines 55-70, represents

`V(z,t) = ell(z) + t*N(z,t)`, with `t` in `[-15,0]`.

Therefore `V(z,0)=ell(z)` exactly. The accepted runs use `softplus(N_raw)`, so
`N>=0` and `V<=ell`.

Exact reflection wrapper:

`experiments/frozen_plant_ladder_20261105/source_snapshot/equivariant_value.py`

It evaluates `(V(z,t)+V(Rz,t))/2`, where

`R=[+1,-1,-1,+1,-1,+1,-1,-1,-1]`.

## 5. HJI training

`experiments/frozen_plant_ladder_20261105/source_snapshot/train_frozen.py`

- Imports the network and HJI equations at lines 11-16.
- Sampling functions are at lines 76-168.
- HJI loss is formed at lines 836-861.
- Structural penalties are at lines 862-873.
- Optional data term is at lines 891-897.
- Total loss and optimiser update are at lines 909-917.
- Checkpoints are written by `checkpoint`, lines 555-565.

The exact run settings are stored in:

- `experiments/frozen_plant_ladder_20261105/run_r1b/manifest.json`
- `experiments/frozen_plant_ladder_20261105/run_r1d/manifest.json`

Both runs used 100,000 updates, batch 3072, three seeds, 15 seconds, a
one-second horizon ladder, exact terminal condition, nonnegative correction,
reflection equivariance, external restricted-strategy value labels, and a
region-weighted HJI residual. R1b and R1d differ only in the far-field residual
weight, 0.10 versus 0.03.

## 6. Six-network ensemble

`experiments/frozen_plant_ladder_20261105/ensemble_manifest.json`

The ensemble takes `best_by_policy.pt` from three R1b and three R1d seeds. It
averages the six scalar values and differentiates the average. It does not vote
on six action signs.

The controller exports are:

`mavsim_deepreach_controller/model_ens_r1b_s0.npz` through
`model_ens_r1d_s2.npz`.

Each export stores weights, biases, state/time bounds, the nonnegative flag,
and metadata. These are inference exports of the `.pt` checkpoints.

## 7. Raw inference and controls

`mavsim_deepreach_controller/deepreach_policy.py`

- Loads all six exports at lines 43-69.
- Computes reflection-symmetric value and costate at lines 71-77.
- Reconstructs the SIREN and exact input gradient at lines 102-139.
- Computes raw Isaacs controls at lines 141-149.
- Converts force/moment into port/starboard thrust at lines 151-155.
- Converts thrust into RPM at lines 157-160.
- Builds the relative state from MAVSIM at lines 167-170.

This file duplicates the constants needed for inference. It does not evaluate
the damping dynamics during an ordinary raw command. Dynamics were used during
training to form the Hamiltonian; MAVSIM evolves its own configured plant.

## 8. Controller assistance

`mavsim_deepreach_controller/deepreach_controller.py`

This is outside the raw HJI policy. It contains the optional finite-lookahead
branch selector, branch hysteresis, pursuer yaw-strength layer, evader yaw
hold, and danger assist. All are disabled by default and logged when enabled.
They are excluded from raw-HJI validation and prohibited as teacher labels.

## 9. False-safe audit

`experiments/false_safe_repair_pilot_20261106/build_audit.py`

This script does not train and does not integrate the vessel dynamics. It:

1. reads the first policy state from two immutable MAVSIM logs;
2. creates heading, bearing and range perturbations;
3. adds exact reflection pairs;
4. loads the six exported networks through `DeepReachPolicy`;
5. records raw value, costate and Isaacs controls;
6. leaves every teacher field empty.

Outputs:

- `target_manifest.json`: 144 solver-ready audit states;
- `audit_summary.json`: value range and classification counts;
- `SHA256SUMS`: integrity hashes.

The next code that must be added is an independent finite-horizon game solver.
Only states passing bounded exploitability, reflection, time-step and domain
checks may be converted into training labels.
