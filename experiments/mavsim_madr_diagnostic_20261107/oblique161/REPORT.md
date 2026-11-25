# Second live diagnostic: 4 m, 161 degree relative heading

Recorded starting state X=4m,Y approximately0, relative heading161deg, both initial surge approximately0. This is an oblique encounter, not the requested lateral-offset case. Same seed1 checkpoint, rolling1.3s query,15s active duration,3s warmup, no assistance, cloud backend.

No sampled capture within15s. Minimum sampled separation1.283913m at14.4s; last active separation1.285232m at14.8s.45 active samples,0 logged domain exits. Effective callback rate3.07Hz; maximum sample gap0.5s. Median inference86.38ms. Controller completion observed then container stopped.

Both vessels turned: net unwrapped yaw change pursuer+67.96deg, evader-110.17deg; maximum absolute commanded yaw torque1.965Nm and2.645Nm respectively. This establishes that this policy can command substantial turning in this geometry. It does not prove optimal pursuit/evasion, continuous-time separation safety, or indefinite escape. Different geometry explains why this cannot be described as a training improvement over the head-on run. Symmetry remains a plausible contributor to the nearly straight head-on behavior.

Next: mirror the initial heading to199deg (equivalently-161deg), retain X4m,Y0 and initial velocities, then repeat exact head-on. Each needs a fresh session code. Evidence metrics.json,oblique.csv,oblique.png and manifest.json here; shared checkpoint/source evidence in parent.
