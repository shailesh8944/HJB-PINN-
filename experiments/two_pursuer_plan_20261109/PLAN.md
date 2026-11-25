# Two pursuers, one evader: research and implementation plan

Status: design proposal only. No code edits, training, MAVSIM launch, or real-vessel deployment. Three vessels share the currently frozen dynamics as a starting assumption; vessel-specific calibration can supersede it later. Existing 9D two-vessel results stay the baseline. Do not treat a pairwise coordinator as a solved 15D game or the learned controller as collision-safe.

## 1. Objective and event order

Players P1,P2 form one coordinated team against E. Each vessel has planar pose(x,y,psi), body surge/sway(u,v), yaw rate r, and bounded surge/yaw thrust ellipse (six control scalars total). Pursuer team seeks virtual capture by either member: min(d(P1,E)-R_cap1,d(P2,E)-R_cap2)<=0. Evader seeks to prevent it. For pursuer-pursuer safety, require d_hull(P1,P2)>=R_PP at all earlier times; if this fails, count the run as unsafe failure, not capture success. Define simultaneous event priority conservatively: unsafe failure. The capture boundary is a standoff/detection event and must precede hull contact with the evader for physical tests. Choose R_cap and R_PP after vessel geometry, localization error, actuation delay and stopping/turning data are measured; the old1m capture disc must not be copied to hardware by default. Safety refers to the full hull swept footprint where available, with center-distance only as a documented approximation.

## 2. Joint state and game

Use P1 body frame and remove common planar translation/rotation. The Markov state is15D:

z=(R1^T(p_E-p_1), R1^T(p_2-p_1), wrap(psi_E-psi_1), wrap(psi_2-psi_1), nu_1,nu_2,nu_E),  with nu=(u,v,r).

Four position coordinates + two relative headings + nine velocity/rate states = 15. For j in {E,2}, let q_j=R1^T(p_j-p_1), theta_j=psi_j-psi_1, v_j=(u_j,v_j), and J be the 90-degree rotation matrix. The relative dynamics are

dot(q_j) = R(theta_j)v_j - v_1 - r_1 J q_j,
dot(theta_j) = r_j-r_1,
dot(nu_j) = F(nu_j,a_j).

The learned finite-horizon value also takes time-to-go as an input, so the neural input has 16 scalars before any angle encoding. All three body velocity dynamics use the frozen hydrodynamic model and their own controls. Verify signs by comparing the P1-E projection with the current 9D dynamics and by reflection/permutation tests.

Formally, the team has a joint control (a1,a2) and E has a_E. The payoff is an event-time reach-avoid game: team reaches either capture target while staying in the P1-P2 safe set against an evader that prevents capture. Hamiltonian uses team minimization and evader maximization, but the state constraint changes the PDE/variational inequality and boundary conditions; it is not the present single-obstacle HJI with a third action appended. A double-obstacle/state-constrained reach-avoid formulation is the literature-aligned starting point (Fisac et al. 2015). Confirm mathematical sign and target/obstacle convention before implementing any neural loss.

P1/P2 are exchangeable when their calibrated dynamics match. Training should respect permutation invariance of pursuer labels and port-starboard reflection while preserving the exact safety event. If the boats calibrate differently, do not impose an invalid exchange symmetry.

## 3. Safety architecture

The pursuit controller proposes nominal P1/P2 thrusts. A joint safety supervisor must check both predicted P1-P2 hull clearance and control feasibility before sending them. Prefer a short-horizon constrained joint NMPC or a verified higher-order control barrier/QP formulation with bounded model error and command delay. Position separation has relative degree greater than one with thrust inputs, so a naive first-order distance barrier cannot constrain thrust instantaneously. The supervisor should minimally modify nominal controls when feasible, with a defined conservative fallback and abort when no feasible input is found. It must act on BOTH pursuers jointly. Log every intervention; do not call the modified control a raw HJI policy. Verify sampling rate, timestamp synchronization and loss of communications before hardware. Mathematical safety guarantees require demonstrated assumptions and feasibility, not just a simulator pass.

## 4. Staged implementation

A. Freeze a scenario contract:3 vessel identities, starting geometry, capture/safety radii, terminal event order, state timestamp/frame, actuator bounds, no-go area, and environment disturbances. Add a three-vessel MAVSIM scenario only after validating simulator command application; previous stationary sessions showed that a successful handshake/recorded RPM does not prove actuation.

B. Build a three-vessel telemetry/plant test harness and joint safety supervisor first. Reuse two copies of the existing 9D P-E value model as a *baseline heuristic* for P1 and P2. Give E one action selected against both pursuers (e.g. a bounded MPC response baseline), not two incompatible pairwise evader commands. Add cooperative allocation to prevent both pursuers taking the same unsafe intercept lane. Pairwise 9D policies plus a safety filter are not a 15D game solution.

C. Evaluate the heuristic baseline in matched3-vessel frozen-plant and MAVSIM cases: pincer, same-lane approach, crossing pursuers, mirrored swaps, one pursuer idle/disabled, and adversarial evader turns. Reject any run with P1-P2 clearance violation; record capture, closest P1-P2 hull clearance, min E separation to each pursuer, intervention count, domain exits, command delays, and callback rate. Include cases where capture is available only if pursuers coordinate, and cases where both nominal commands collide.

D. Only after A-C, implement a versioned 15D reach-avoid/MADR pilot. Use prior 9D models only as initialization/teacher baselines with explicit approximation labels; architecture input, game PDE, data optimizer and labels must change. MPC targets optimize *joint* pursuer response against one evader response while enforcing P1-P2 safe trajectories. If candidate trajectories violate safety, classify them as unsafe with event-time semantics, not as valid high-scoring captures. Warm-start curriculum from small horizon and bounded state subsets. Keep independent holdout conditions and matched baselines; test adversarial best responses of both the pursuer team and evader.

E. Calibrate each of the three physical vessels individually; compare measured parameters and delays to the training model. Hardware sequence: telemetry-only, isolated thrust/turn, two pursuers moving with E inactive and large separation, three vessels with wide standoff, then closer games only after measured safety margins and explicit stop/override behavior are validated.

## 5. Key tests before claiming success

- Projection test: with P2 far away/inactive, P1-E dynamics and controls reduce to the 9D baseline within tolerance.
- Reflection and P1/P2 permutation tests of dynamics, target, obstacle, and network (permutation only if dynamics identical).
- Swept-hull clearance at finer integration step than control period, including command latency/estimator noise.
- Safety supervisor counterexamples: head-on P1-P2, crossing, same-lane pursuit and initial near-boundary; infeasible cases trigger abort rather than silent collision.
- Both-player response/exploitability search against held-out3-vessel states; no self-play-only success claim.
- Matched comparison of pairwise baseline versus 15D learned team value, with same plants, geometry and safety supervisor; report computational cost and failure modes.

## 6. Decision points / risks

The 15D game is substantially harder than 9D and our current 3 s single-pursuer network fails numerical/response gates. Start with a three-vessel heuristic/safety baseline and a bounded 15D pilot, rather than a long production training run. An additional pursuer improves capture opportunity but can create collisions and change the evader's optimal response. The safe-control constraint may be infeasible for a given initial state or delay; test and report that region. Existing smooth reflection still has an exact-symmetry branch tie; adding P2 can break it geometrically, but symmetric configurations can retain it.

Required project facts before hardware configuration: third vessel identity and measured dynamics; hull footprints; sensor/communication layout; who commands both pursuers; acceptable capture standoff and P1-P2 clearance; maximum allowed command delay. These are parameters to determine during calibration, not blockers for the simulation architecture design.

## Literature anchors

- Fisac, Chen, Tomlin, Sastry, *Reach-Avoid Problems with Time-Varying Dynamics, Targets and Constraints*: https://arxiv.org/abs/1410.6445 . Double-obstacle HJI for a target under state constraints.
- Yang, Manzie, Pu, *A Control Barrier Function Composition Approach for Multi-Agent Systems in Marine Applications*: https://arxiv.org/abs/2403.14369 . Marine multi-agent barrier formulation; does not by itself validate this vessel's dynamics or real-time feasibility.
- Teoh et al., *MADR: MPC-guided Adversarial DeepReach*: https://arxiv.org/abs/2510.18845 . Two-player MPC supervision foundation; current project adapts its method but has not solved the proposed 15D constrained game.
