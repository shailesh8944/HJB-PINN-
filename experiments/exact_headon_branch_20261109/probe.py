import sys,math,json
from pathlib import Path
import torch
R=Path(__file__).resolve().parent; P=R.parent/'madr_3s_20261108';sys.path.insert(0,str(P/'runs/diagnostic_001/source_snapshot'))
from pilot_core import load_model,policy,step,contained,terminal,command,sha
ck=P/'runs/diagnostic_001/madr_full_seed1/stage4_step3000.pt';m,_=load_model(ck,'cpu');m=m.double();torch.set_num_threads(2)
@torch.no_grad()
def run(cases,dt):
 z=torch.tensor([[5,0,math.atan2(math.sin(math.radians(c['heading'])),math.cos(math.radians(c['heading']))),0,0,0,0,0,0] for c in cases],dtype=torch.float64)
 u=command(torch.tensor([c['a'] for c in cases],dtype=torch.float64));dur=torch.tensor([c['duration'] for c in cases]);minimum=terminal(z)+1;capture=[None]*len(cases);exit_time=[None]*len(cases);active=torch.ones(len(cases),dtype=torch.bool)
 for k in range(round(15/dt)):
  if not active.any():break
  p,e=policy(m,z,3.)
  e=torch.where((k*dt<dur)[:,None],u,e)
  nxt=step(z,p,e,dt);good=contained(nxt);current=terminal(nxt)+1
  for i in range(len(cases)):
   if not active[i]:continue
   if not good[i]:exit_time[i]=(k+1)*dt;active[i]=False;continue
   minimum[i]=torch.minimum(minimum[i],current[i]);z[i]=nxt[i]
   if current[i]<=1:capture[i]=(k+1)*dt;active[i]=False
 return [dict(**c,minimum_pre_capture_m=float(minimum[i]),capture_s=capture[i],domain_exit_s=exit_time[i]) for i,c in enumerate(cases)]
cases=[]
for h in [179.9,180.,180.1,178.,182.]:
 cases.append(dict(heading=h,duration=0.,a=[0.,0.],label='neural_self'))
 for sign in [-1,1]:
  for dur in [1.,2.,3.]:cases.append(dict(heading=h,duration=dur,a=[-.5,sign*math.sqrt(3)/2],label=f'turn_{sign:+d}_{dur:g}s'))
rows=run(cases,.05);best=[]
for h in [179.9,180.,180.1,178.,182.]:
 q=[x for x in rows if x['heading']==h and x['domain_exit_s'] is None]
 best.append(max(q,key=lambda x:x['minimum_pre_capture_m']))
replay_cases=[next(c for c in cases if c['heading']==h and c['label']==label) for h in [179.9,180.,180.1,178.,182.] for label in ['neural_self',next(x['label'] for x in best if x['heading']==h)]]
replay=run(replay_cases,.025)
(R/'results.json').write_text(json.dumps({'checkpoint':str(ck),'sha256':sha(ck),'query_s':3.,'duration_s':15.,'search_dt_s':.05,'replay_dt_s':.025,'search':rows,'best':best,'replay':replay},indent=2))
print(json.dumps(replay,indent=2),flush=True)
