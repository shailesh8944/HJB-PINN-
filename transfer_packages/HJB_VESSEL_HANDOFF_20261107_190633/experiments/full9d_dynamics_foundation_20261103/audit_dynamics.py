#!/usr/bin/env python3
import json, math
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(20261103)

# Identified/effective inertia entries currently used by the project.
M11, M22, M33 = 21.7200, 29.2140, 2.8632
M23, M32 = 0.7626, 0.7614
m, xg = 20.0, 0.0

# Symmetric candidate: preserve the measured cross-coupling magnitude without
# pretending two unequal reciprocal entries define an energy matrix.
Mc = 0.5 * (M23 + M32)
M_raw = np.array([[M11,0,0],[0,M22,M23],[0,M32,M33]],float)
M_sym = np.array([[M11,0,0],[0,M22,Mc],[0,Mc,M33]],float)

def C_rigid(nu):
    u,v,r = nu
    a = m*(v+xg*r)
    return np.array([[0,0,-a],[0,0,m*u],[a,-m*u,0]],float)

def C_effective(nu, M=M_sym):
    u,v,r = nu
    a = M[1,1]*v + M[1,2]*r
    b = M[0,0]*u
    return np.array([[0,0,-a],[0,0,b],[a,-b,0]],float)

def reflect_nu(nu):
    u,v,r=nu
    return np.array([u,-v,-r])

def force(C,nu): return -(C(nu)@nu)

def reflection_error(C, n=200000):
    worst=0.0
    S=np.diag([1.,-1.,-1.])
    for nu in rng.uniform([-.2,-.6,-1.5],[1.2,.6,1.5],(n,3)):
        e=force(C,S@nu)-S@force(C,nu)
        worst=max(worst,float(np.max(np.abs(e))))
    return worst

def power_error(C,n=200000):
    worst=0.0
    for nu in rng.uniform([-.2,-.6,-1.5],[1.2,.6,1.5],(n,3)):
        worst=max(worst,abs(float(nu@(C(nu)@nu))))
    return worst

result={
  'status':'physics_convention_unresolved',
  'raw_mass_matrix':M_raw.tolist(),
  'raw_mass_symmetry_error':float(np.max(np.abs(M_raw-M_raw.T))),
  'raw_mass_eigenvalues':np.linalg.eigvals(M_raw).real.tolist(),
  'symmetric_candidate_matrix':M_sym.tolist(),
  'symmetric_candidate_eigenvalues':np.linalg.eigvalsh(M_sym).tolist(),
  'cross_term_adjustment':{'M23_old':M23,'M32_old':M32,'candidate':Mc},
  'rigid_body_coriolis':{
      'max_power_error':power_error(C_rigid),
      'max_reflection_error':reflection_error(C_rigid)},
  'symmetric_effective_mass_coriolis':{
      'max_power_error':power_error(C_effective),
      'max_reflection_error':reflection_error(C_effective)},
  'decision':(
      'Both Coriolis constructions satisfy power and reflection structure, so '
      'those checks alone cannot select the physical convention. Select using '
      'the identification equations and measured manoeuvre data; enforce a '
      'symmetric inertia matrix before using effective-mass Coriolis.')
}
(OUT/'audit_result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
