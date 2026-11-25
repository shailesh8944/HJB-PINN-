# Audit of `sookshma_multi.mavsim`

Date: 2026-11-01  
Archive: `/mnt/newvolume/HJB-PINN1/sookshma_multi.mavsim`  
SHA-256: `dfbfff8204a136aa15a3cc95e8f1d9e6649acd34ab9c85d17a311e88f55e3b9d`

## Verdict

The archive is readable and is a useful two-vessel starting point, but it is **not yet a faithful simulation of the DeepReach game**. It should not be used to judge the trained boundary or policy until the dynamics, vessel symmetry, pose configuration, topics, and thrust map below are corrected and verified.

## What is already correct

- Two vessels are present: `sookshma_01` and `sookshma_02`.
- Each vessel activates planar surge, sway, and yaw DOFs.
- Each vessel has two independently addressed thrusters.
- Thruster lateral positions are approximately `+0.21 m` and `-0.21 m`, so differential thrust can generate yaw moment.
- The initial encounter is approximately head-on: vessel 1 at the origin with heading 0 degrees and vessel 2 at 3 m with heading 180 degrees.
- The main damping polynomial stored in the archive is close to the earlier full ASV coefficient set.
- The simulation step is 0.1 s and the environment is calm.

## Blocking discrepancies

### 1. Coriolis setting does not match the no-Coriolis checkpoint

Both vessels have `coriolis_flag: true`. The step-34 result and the proposed symmetric retraining discussed for boundary refinement use no-Coriolis physics. A controller derived from that checkpoint must be rolled out with the same convention. Otherwise the simulator and neural Hamiltonian propagate different states.

### 2. HydRA added mass does not match the trained effective mass

The HydRA files contain the following infinite-frequency planar added-mass block for indices surge, sway, yaw:

```text
[[ 1.234006, -0.000557, -0.000229],
 [-0.000126,  7.191888,  3.382351],
 [-0.000207,  3.383533,  2.069907]]
```

The trained 9D model uses the fixed effective planar mass matrix:

```text
[[21.7200,  0.0000, 0.0000],
 [ 0.0000, 29.2140, 0.7626],
 [ 0.0000,  0.7614, 2.8632]]
```

The HydRA sway-yaw coupling alone is about `3.38`, versus about `0.762` in training. The archive also carries frequency- and heading-dependent added-mass/radiation data. Therefore using the HydRA runtime unchanged does not reproduce the fixed matrix used by DeepReach.

### 3. Rigid mass differs

The archive specifies `20.75 kg` per vessel; DeepReach training uses `20.0 kg`. This changes acceleration for the same thrust and should be aligned before policy validation.

### 4. The two nominally identical vessels are configured differently

Vessel 1 and vessel 2 differ in center of gravity, center of buoyancy handling, dynamic-CB flags, computed-geometry flags, and buoyancy mass. A symmetric pursuit-evasion game requires identical plant models unless asymmetry is explicitly part of the HJI dynamics.

Examples:

- Vessel 1 CG is approximately `[0.4219, 0, -0.0158]`; vessel 2 CG is `[0.4, 0, 0]`.
- Vessel 1 uses dynamic/computed CB; vessel 2 uses fixed CB.
- Their buoyancy masses differ slightly.

### 5. Vessel 2 appears to contain a duplicated global pose

Vessel 2 already has its global initial position and heading in `initial_conditions`, but its geometry center/orientation also contain `[3, 0, 0.028]` and 180 degrees. The geometry transform should normally remain local to the vessel model. This can double-apply the initial transform in rendering or model calculations. Vessel 1 does not have the corresponding offset, so it also breaks symmetry.

### 6. Vessel 2 sensor topics are partially copied from vessel 1

Several sensors under `sookshma_02` still publish to `/sookshma_01/...`. One camera entry also uses a topic named like an IMU topic. State feedback could consequently mix the pursuer and evader, which can reverse or corrupt the apparent policy.

### 7. The propeller coefficient table is ambiguous at zero advance ratio

The stored curve contains duplicate `J=0` entries with opposite coefficients:

```text
J  = [-1,  0, 0, 1]
KT = [ 0, -1, 1, 0]
```

The simulator computes thrust from `KT(J) rho D^4 n^2`. A discontinuity or interpolation ambiguity at `J=0` can give the wrong thrust sign exactly when a vessel starts from rest. This must be replaced by a continuous, signed propeller map or empirically verified with a one-thruster bench simulation.

### 8. DeepReach force commands cannot be sent directly as RPM

The network produces generalized surge force and yaw moment. With half-spacing `a=0.21 m`, the nominal allocation is

```text
F_port      = tau_u/2 + tau_r/(2a)
F_starboard = tau_u/2 - tau_r/(2a)
```

Those forces then require a calibrated force-to-RPM inverse, saturation, motor lag, and the confirmed simulator yaw sign. The archive accepts RPM and applies its own propeller model. Sending the neural force values as RPM is dimensionally wrong.

At zero inflow, the trained single-thruster force limit `17.848 N` would require approximately 802 RPM if `KT=1`, 1134 RPM if `KT=0.5`, 1792 RPM if `KT=0.2`, or 2535 RPM if `KT=0.1`. This range shows why the actual `KT` map must be identified rather than guessed.

### 9. State and action conventions need a sign audit

Before a pursuit rollout, verify all of the following with isolated tests:

1. Positive equal RPM on both thrusters produces positive body surge.
2. Positive port-only thrust produces the expected yaw sign.
3. Positive starboard-only thrust produces the opposite yaw sign.
4. Reported yaw and yaw rate use the same sign and units as training.
5. Relative position is transformed into the pursuer body frame exactly once.
6. The pursuer minimizes and evader maximizes the same value convention used during training.

The previous “pursuer initially runs away” behavior is consistent with one or more of these convention mismatches.

## Required correction sequence

1. Duplicate the archive; preserve this original by hash.
2. Make the two vessel plant configurations identical.
3. Keep geometry transforms local and place vessels only through initial conditions.
4. Correct every vessel-2 command and sensor topic.
5. Choose one exact physics target:
   - reproduce the trained no-Coriolis fixed planar matrix and damping, or
   - retrain against the HydRA/MAVSim plant.
6. Calibrate each thruster's steady and transient force-versus-RPM response in MAVSim.
7. Implement the generalized-force to twin-thruster allocator with saturation.
8. Run four open-loop sign tests and save plots before enabling the neural policy.
9. Run a frozen-state controller test to confirm pursuer/evader min-max signs.
10. Only then compare the predicted capture boundary with rollouts at the eight headings.

## Recommended immediate choice

For validating the existing no-Coriolis 9D boundary, create a **matched MAVSim profile** using the exact trained fixed mass matrix, damping, no-Coriolis flag, action limits, and identical vessels. Keep the full HydRA profile as a separate realism experiment. Mixing them in one validation would make it impossible to distinguish neural error from plant mismatch.

