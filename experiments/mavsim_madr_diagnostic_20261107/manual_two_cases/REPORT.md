# Two user-launched MAVSIM cases

Both latest CSVs completed and show substantial vessel movement. Both used constant1.3s queries and zero logged assistance flags. CSV alone does not independently identify checkpoint hash; model identity follows supplied launcher if used unchanged.

4m,199deg(-161deg): minimum sampled separation1.212296m at14.0s; last active1.260731m at14.6s. No sampled capture, zero domain exits. Net yaw P-69.23deg,E+108.11deg.3.08Hz callbacks, max sample gap0.5s.

3m,135deg: minimum sampled separation1.525017m at8.3s; last active1.786750m at14.8s. No sampled capture, zero domain exits. Net yaw P+77.18deg,E-62.21deg.3.20Hz callbacks, max gap0.4s.

The successful moving199deg run approximately mirrors earlier161deg run (P+67.96deg,E-110.17deg,min1.283913m): reversal of turning signs and similar magnitudes supports reflection-consistent steering in these observed cases. Closest approach differs0.071617m; simulator timing and initial-state variation are possible causes, not established causes.

These show turning and finite-encounter avoidance in self-play; they do not establish optimality of either player or continuous-time safety. Earlier stationary sessions remain inconclusive; their cause has not been diagnosed. Exact180deg head-on failure remains outstanding. No controller container running at inspection. Saved raw CSVs,metrics.json,comparison.png.
