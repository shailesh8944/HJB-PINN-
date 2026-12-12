# Near-head-on log diagnosis

All four new sessions start at5m. Valid178deg log1794046208 captures at first sampled11.1s,min0.148852m. Latest180deg log1794046510 captures10.7s,min0.039941m. Intervening180deg logs1794046341 and1794046416 remain stationary; exclude from policy performance conclusions.

178deg: initial P/E yaw torques-0.004988/-0.048589Nm; abs torque exceeds illustrative0.1Nm threshold at7.2/4.4s. Absolute yaw change exceeds5deg at11.1/8.2s. These thresholds are descriptive, not acceptance criteria. Callback2.05Hz,max sample gap0.6s.
180deg: near-zero yaw until close encounter; yaw change exceeds5deg only14.1/13.5s, after capture. Callback3.16Hz,max gap0.5s.

Direct saved-export probe at5m,zero velocities,1.3s:178deg yaw torques above;180deg both below1e-16Nm;182deg signs reverse with same magnitudes. Thus zero initial turning is reproducible without MAVSIM. Model intrinsically averages reflection-related corrections. For smooth periodic reflection-invariant V at the exact head-on symmetric state, odd-state costates vanish; both yaw controls consequently vanish. This is a structural property of this smooth deterministic symmetric policy, not proof of absence of useful turning strategies. At178deg symmetry is perturbed but initial yaw signal is small. Recorded commanded torque grows before visible heading change; vessel response and observed callback rate contribute to timing. Short1.3s lookahead may contribute but is not isolated by these logs.

Next: frozen-plant paired response probes at178/180/182deg with matched initial conditions and timestep, holding one neural player fixed while searching the other's controls. Assess whether a feasible evader response improves outcomes before changing horizon or architecture. Do not add unlabelled yaw assistance. CSVs do not independently encode checkpoint hashes; direct probe uses the supplied seed1 export.
