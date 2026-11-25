import sys,json
from pathlib import Path
import numpy as np
import torch
root=Path('/mnt/newvolume/HJB-PINN1')
sys.path.insert(0,str(root/'experiments/madr_lookahead_comparison_20261106/source'))
sys.path.insert(0,str(root/'mavsim_deepreach_controller'))
from pilot_core import load_model,derivatives
from vessel_dynamics import optimal_controls
from deepreach_policy import DeepReachPolicy
p=DeepReachPolicy(root/'mavsim_deepreach_controller/model_madr_seed1_20261107.npz',symmetrise=False)
m,_=load_model(p.meta['checkpoint'],'cpu');m=m.double();torch.set_num_threads(1)
r=np.random.default_rng(71);z=r.uniform(p.lo[:9],p.hi[:9],(64,9));z[0]=[4,0,np.pi,0,0,0,0,0,0]
t=r.uniform(0,1.5,64);t[0]=1.3
v,_,g=derivatives(m,torch.tensor(z),torch.tensor(t));cp,ce=optimal_controls(g)
ng=np.array([p.value_gradient(a,b)[1] for a,b in zip(z,t)])
nv=p.values(z,t);nc=np.array([p.controls(a) for a in ng]);tc=torch.stack((cp,ce),1).detach().numpy()
result={'states':64,'value_max_error':float(abs(nv-v.detach().numpy()).max()),'gradient_max_error':float(abs(ng-g.detach().numpy()).max()),'control_max_error':float(abs(nc-tc).max()),'intrinsic_reflection':p.symmetrise}
assert result['value_max_error']<1e-8 and result['gradient_max_error']<1e-7 and result['control_max_error']<1e-6,result
Path(__file__).with_name('export_check.json').write_text(json.dumps(result,indent=2))
print(result)
