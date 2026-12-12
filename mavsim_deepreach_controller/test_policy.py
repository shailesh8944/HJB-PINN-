#!/usr/bin/env python3
import math, numpy as np
from deepreach_policy import DeepReachPolicy,FMAX,RPM_MAX,RPM_AT_FMAX
p=DeepReachPolicy(); rng=np.random.default_rng(7)
for _ in range(100):
 z=rng.uniform([-8,-8,-math.pi,-.2,-.6,-.2,-.6,-1.5,-1.5],[8,8,math.pi,1.2,.6,1.2,.6,1.5,1.5]); q=p.command(z,rng.uniform(0,10))
 for forces,rpms in [(q['pursuer_force'],q['pursuer_rpm']),(q['evader_force'],q['evader_rpm'])]:
  assert all(0<=x<=FMAX+1e-9 for x in forces); assert all(0<=x<=RPM_MAX+1e-9 for x in rpms)
assert abs(p.force_to_rpm(FMAX)-RPM_AT_FMAX)<1e-9 and RPM_AT_FMAX<RPM_MAX
print('PASS: 100 policy/allocation samples and FMAX-to-RPM calibration')
