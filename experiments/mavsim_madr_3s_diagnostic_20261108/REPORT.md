#3s diagnostic MAVSIM rollout

Completed seed1 stage4_step3000 export with3s rolling query,15s active encounter,3s warmup, raw network gradient controls. Initial5m exact180deg; one live run. Output files:case1_5m_180deg.csv,case1_metrics.json,headon_comparison.png. Export parity against double-precision PyTorch on64 states through3s: maximum value1.25e-13,gradient3.14e-14,control4.26e-14; controller preflight passed. Checkpoint SHA in model_madr_3s_seed1_20261108.json.

Observed: first sampled capture at10.3s,min separation.0430m;49 active samples,3.32Hz callbacks,0 logged domain exits. Both vessels moved. All assistance flags0. Exact180deg initial yaw commands essentially zero, consistent with smooth intrinsic reflection symmetry. The earlier valid5m180deg prior-model run at1.3s query captured10.7s,min.0399m. Different model and query horizon, one run each, so this is a descriptive comparison, not an isolated effect estimate. No evidence of improved evasion at exact symmetry from this run.

The3s checkpoint failed final numerical/response gates; this diagnostic tests functional behavior only. Suggested next matched conditions:5m178deg,182deg,4m161deg,199deg, then3m135deg, with fresh session codes. Keep same query/duration and mark stationary sessions invalid. Hardware deployment remains separate.

## Case2:5m178deg

Completed moving run, same3s model/settings.48 active samples,3.21Hz callbacks,0 domain exits, no assistance. Minimum sampled separation1.434213m at13.0s; no sampled capture within15s; last active1.469078m. Initial yaw commands P+.39744Nm/E-.51237Nm. Both exceed absolute.1Nm on first active sample; evader heading changes>5deg by4.1s,pursuer by6.5s. Compare prior valid5m178deg1.3s-query run: captured11.1s,min.148852m,2.05Hz callbacks; initial yaw P-.00499/E-.04859Nm; yaw changes>5deg at11.1/8.2s. Different query horizons, callback rates and single samples confound isolated effect.3s model produces earlier evader turn and finite-encounter avoidance in this run. No certified safety, and exact180deg still captured. Evidence case2_metrics.json,case2_5m_178deg.csv,178_comparison.png.

## Case3:5m182deg mirror

Completed moving session; relative heading logged as-178deg (wrapped182). Same3s query/15s encounter,0 assistance,0 domain exits,3.26Hz callbacks. No sampled capture; minimum1.436858m at11.9s, last active1.490766m. Initial yaw commands P-.39744Nm/E+.51237Nm exactly reverse178deg; net yaw P-46.62deg/E+150.03deg versus178deg P+44.73deg/E-153.06deg. Minimum separations differ only.002645m. This is strong finite-run mirror consistency for this pair, though only one repeat per side. Exact180deg still captures and final numerical gates still fail. Evidence case3_metrics.json,case3_5m_182deg.csv,mirror_178_182.png.

## Case4:5m180.099deg — invalid stationary session

Recorded heading-179.901deg wrapped=180.099deg,5m.48-ish active samples through14.5s, nonzero commanded RPM and commands_enabled=1, but both positions/velocities remained constant and separation exactly5m. Do not count as successful evasion or policy validation. Source CSV preserved case4_5m_180p099_stationary.csv. Offline initial-state probe case4_initial_probe.json confirms nonzero mirrored yaw signals at±.099deg and zero at180deg; it cannot establish closed-loop MAVSIM behavior. A fresh moving session is required. Stationary-session cause unresolved.

## Case5: repeated5m180.099deg — invalid stationary session

Fresh session again recorded correct geometry, active15s,commands_enabled1 and nonzero RPM, but zero X-position range for both vessels and exactly5m separation throughout. Both vessel-specific handshakes succeeded after expected auto-discovery fallback. No command-send error was evident in filtered controller log; that alone does not prove actuator application. Exclude from performance comparisons. Source CSV preserved as case5_5m_180p099_stationary.csv, summary case5_metrics.json. Two consecutive stationary sessions at this geometry mean a MAVSIM actuation/configuration issue needs resolution before spending another code on the same case.

## Case6:5m161deg

Completed moving run,rolling3s,15s, raw controls. No sampled capture; min1.730470m at12.8s,last1.752042m. Both moved P4.456m/E3.105m; net yaw P+51.05deg/E-126.68deg. Initial yaw torques P+2.380/E-2.488Nm;3.33Hz callback rate;0 domain exits/assist flags. This is an additional successful finite encounter for the3s model at a larger bearing perturbation. Earlier161deg run was4m, so direct performance improvement cannot be inferred. A5m199deg mirror would check geometry consistency. Evidence case6_5m_161deg.csv,case6_metrics.json.

## Case7:5m199deg mirror — 2026-11-09

Completed moving run,3s rolling query,15s encounter,0 assistance,0 domain exits. No sampled capture,minimum1.709845m at14.3s,last1.764991m. Net yaw P-51.70deg/E+127.35deg; initial yaw torque P-2.380/E+2.488Nm, exact sign mirror of161deg. Callback2.72Hz. Prior matched5m161deg min1.730470m,yaw P+51.05/E-126.68deg,callback3.33Hz. Minimum difference.020625m. These one-run-per-side results support reflection-consistent behavior in this geometry, with callback-rate differences. Numerical validation failures and exact180deg capture remain. Evidence case7_5m_199deg.csv,case7_metrics.json.
