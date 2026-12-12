import sys,math,json,time
from pathlib import Path
import torch
R=Path(__file__).resolve().parent;P=R.parent/'madr_lookahead_comparison_20261106'
sys.path.insert(0,str(P/'runs/madr_full_002/source_snapshot'))
from pilot_core import load_model,policy,step,contained,terminal,command,sha
from config import FMAX

torch.set_num_threads(2)
ck=P/'runs/madr_full_002/madr_full_seed1/stage4_step8000.pt'
m,_=load_model(ck,'cpu');m=m.double()
@torch.no_grad()
def run(cases,dt):
 z=torch.tensor([[5,0,math.atan2(math.sin(math.radians(c['heading'])),math.cos(math.radians(c['heading']))),0,0,0,0,0,0] for c in cases],dtype=torch.float64)
 mins=terminal(z);valid=contained(z);capture=[None]*len(cases); exits=[None]*len(cases)
 controls=command(torch.tensor([c['a'] for c in cases],dtype=torch.float64));dur=torch.tensor([c['duration'] for c in cases]);trace=[]
 for k in range(round(15/dt)):
  p,e=policy(m,z,1.3)
  mask=k*dt<dur;e=torch.where(mask[:,None],controls,e)
  z=step(z,p,e,dt);valid &= contained(z);mins=torch.minimum(mins,terminal(z))
  for i in torch.nonzero(~contained(z)).flatten().tolist():
   if exits[i] is None:exits[i]=(k+1)*dt
  for i in torch.nonzero(terminal(z)<=0).flatten().tolist():
   if capture[i] is None:capture[i]=(k+1)*dt
  if k%round(1/dt)==0:trace.append({'t':(k+1)*dt,'distance':(terminal(z)+1).tolist()})
 out=[dict(**c,minimum_distance=float(mins[i]+1),domain_valid=bool(valid[i]),capture_s=capture[i],first_domain_exit_s=exits[i]) for i,c in enumerate(cases)]
 return out,trace
cases=[]
for heading in [178,180,182]:
 cases.append(dict(heading=heading,duration=0,a=[0,0],label='neural_self_play'))
 for duration in [1.,3.,6.]:
  for j in range(12):
   theta=2*math.pi*j/12
   cases.append(dict(heading=heading,duration=duration,a=[math.cos(theta),math.sin(theta)],label=f'ellipse_{j}_prefix_{duration}'))
  cases.append(dict(heading=heading,duration=duration,a=[-.5,0],label=f'matched_surge_prefix_{duration}'))
  cases.append(dict(heading=heading,duration=duration,a=[0,0],label=f'center_prefix_{duration}'))
start=time.time();rows,_=run(cases,.05)
(R/'search.json').write_text(json.dumps({'checkpoint':str(ck),'sha256':sha(ck),'dt':.05,'duration':15,'query_horizon':1.3,'rows':rows},indent=2))
print('search done',time.time()-start,flush=True)
best=[]
for heading in [178,180,182]:
 pool=[r for r in rows if r['heading']==heading and r['domain_valid']]
 winner=max(pool,key=lambda r:r['minimum_distance'])
 for label in ['neural_self_play',winner['label'],'matched_surge_prefix_3.0']:
  c=next(c for c in cases if c['heading']==heading and c['label']==label)
  best.append(c)
 print('best',winner,flush=True)
checked,traces=run(best,.025)
(R/'replay.json').write_text(json.dumps({'dt':.025,'rows':checked,'traces':traces},indent=2))
print('replay',json.dumps(checked),flush=True)
