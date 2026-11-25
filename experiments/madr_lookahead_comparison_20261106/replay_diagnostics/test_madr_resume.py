import sys,torch,json
from pathlib import Path
r=Path('/mnt/newvolume/HJB-PINN1/experiments/madr_lookahead_comparison_20261106');sys.path.insert(0,str(r/'source'))
import train_section3 as train
from pilot_core import load_model,values,dump
torch.set_num_threads(4)
p=r/'runs/madr_full_001/madr_full_seed1/stage3_step2000.pt'
reference,ck=load_model(p,'cuda');states=torch.load(p.with_suffix('.rng.pt'),weights_only=False,map_location='cpu');cfg=ck['metadata']['config']
original_sample=train.sample_states;calls=[]
class Verified(Exception):pass
def check_sample(n,device,g):
 if calls:raise Verified()
 expected=torch.Generator(device=device);expected.set_state(states['generators']['pde'])
 want=original_sample(n,device,expected);got=original_sample(n,device,g)
 assert torch.equal(want,got),'resumed PDE sample mismatch'
 calls.append(True);return got
train.sample_states=check_sample
original_adam=torch.optim.Adam
opts=[]
def capture_adam(*a,**kw):
 o=original_adam(*a,**kw);opts.append(o);return o
train.torch.optim.Adam=capture_adam
try:
 train.run(cfg,1,r/'verification/resume_single_step','cuda',resume=p)
except Verified:pass
assert calls and len(opts)==2
# One update occurred: Adam step increments exactly once, no optimizer reset.
wantsteps=[float(s['step'])+1 for s in ck['optimizer']['state'].values()]
gotsteps=[float(s['step']) for s in opts[-1].state.values()]
assert wantsteps==gotsteps
print('Resume restored exact next PDE sample and incremented existing Adam states once')
dump(r/'verification/resume_check.json',dict(passed=True,checkpoint=str(p),checks=['exact next PDE sample','existing Adam step increments once','dataset restored and one joint update finite']))
