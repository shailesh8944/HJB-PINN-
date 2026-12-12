import sys,json,math,hashlib,time
from pathlib import Path
import torch
R=Path(__file__).resolve().parent
P=R.parent/'madr_lookahead_comparison_20261106'
sys.path.insert(0,str(P/'runs/madr_full_002/source_snapshot'))
from pilot_core import step,policy,contained,terminal,load_model,dump,command,sha
from config import FMAX,ALPHA_U,ALPHA_R

torch.set_num_threads(2)
# Pure plant response, double precision, no model calls, dt=.005.
def response():
 rows=[]
 for u in [0.,.4,.8]:
  for yaw in [.5,1.]:
   z=torch.zeros(1,9,dtype=torch.float64);z[:,0]=4.;z[:,3]=u;z[:,5]=u
   c=command(torch.tensor([[math.sqrt(1-yaw*yaw),yaw]],dtype=torch.float64))
   theta=0.;hits={};snapshot={};outside=False
   for k in range(1,3001):
    old=float(z[0,8]);z=step(z,c,c,.005);theta+=(old+float(z[0,8]))*.0025
    for angle in [15,30,45,90]:
     if angle not in hits and theta>=math.radians(angle):hits[angle]=k*.005
    if k in [200,300,400,600,1000,3000]:snapshot[k*.005]={'heading_deg':math.degrees(theta),'u':float(z[0,5]),'r':float(z[0,8])}
    outside|=not bool(contained(z).all())
   rows.append(dict(initial_u=u,yaw_fraction=yaw,control=c[0].tolist(),turn_times=hits,samples=snapshot,domain_exit=outside))
 dump(R/'plant_response.json',rows)

def history():
 p=R.parent/'frozen_plant_ladder_20261105/reference_frozen_multi.json';d=json.loads(p.read_text());a=torch.tensor([x['V_ref_by_T'] for x in d['rows']],dtype=torch.float64)
 out={}
 for h in [1,2,3,5,10,15]:
  delta=a[:,h-1]-a[:,-1]
  out[h]=dict(mean_gap_to_15=float(delta.mean()),max_gap=float(delta.max()),fraction_gap_over_01=float((delta>.1).double().mean()),capture_sign_disagreements=int(((a[:,h-1]>0)&(a[:,-1]<=0)).sum()))
 dump(R/'historical_horizons.json',dict(source=str(p),sha256=sha(p),method=d['method'],caveat=d['caveat'],samples=len(a),summary=out))

def encounters():
 starts=[];names=[]
 for dist in [2.,4.,8.]:
  for off in [0.,.2]:
   for u in [.4,.8]:
    starts.append([dist,off,-math.pi,u,0,u,0,0,0]);names.append(f'head_d{dist}_y{off}_u{u}')
 for dist in [3.,5.]:
  for psi in [-math.pi/2,math.pi/2]:
   starts.append([dist,0,psi,.6,0,.6,0,0,0]);names.append(f'cross_d{dist}_psi{psi}')
 for dist in [3.,6.]:
  starts.append([dist,0,0,.6,0,.6,0,0,0]);names.append(f'tail_d{dist}')
 return starts,names

@torch.no_grad()
def games(dt):
 p0=P/'runs/madr_full_001/madr_full_seed0/stage4_step8000.pt'
 p1=P/'runs/madr_full_001/madr_full_seed1/stage2_step4000.pt'
 m0,_=load_model(p0,'cuda');m1,_=load_model(p1,'cuda')
 base,names=encounters();z=[];groups=[];hh=[];modes=[];match=[]
 for mode in ['rolling','countdown_reset']:
  for h in [.5,1.,1.5]:
   for pair in ['self','p0_e1','p1_e0']:
    for b,name in zip(base,names):
     z.append(b);groups.append(dict(mode=mode,horizon=h,pair=pair,name=name));hh.append(h);modes.append(mode=='rolling');match.append(pair)
 z=torch.tensor(z,device='cuda');h=torch.tensor(hh,device='cuda');rolling=torch.tensor(modes,device='cuda')
 mp=torch.tensor([p=='p1_e0' for p in match],device='cuda');me=torch.tensor([p=='p0_e1' for p in match],device='cuda')
 active=torch.ones(len(z),dtype=torch.bool,device='cuda');capture=torch.full((len(z),),float('nan'),device='cuda');exit_time=capture.clone();minimum=terminal(z);yaw_sum=torch.zeros(len(z),2,device='cuda');first=None
 for k in range(round(15/dt)):
  elapsed=k*dt
  tau=torch.where(rolling,h,h-torch.remainder(torch.full_like(h,elapsed),h)).clamp_min(1e-5)
  p,e=policy(m0,z,tau)
  # Reference policy has its own fixed1.1-second horizon in both comparisons.
  if mp.any():p[mp]=policy(m1,z[mp],1.1)[0]
  if me.any():e[me]=policy(m1,z[me],1.1)[1]
  if first is None:first=torch.cat([p,e],1).clone()
  nxt=step(z,p,e,dt);valid=contained(nxt)
  exited=active&~valid;exit_time[exited]=(k+1)*dt
  good=active&valid;z=torch.where(good[:,None],nxt,z)
  minimum=torch.where(good,torch.minimum(minimum,terminal(z)),minimum)
  caught=good&(terminal(z)<=0);capture[caught]=(k+1)*dt
  yaw_sum+=torch.stack([p[:,1].abs(),e[:,1].abs()],1)*dt*active[:,None]
  active &= valid&~caught
  if k%100==0:print('rollout',dt,'seconds',round(elapsed,2),flush=True)
 results=[]
 for i,g in enumerate(groups):
  results.append(dict(**g,capture_s=None if torch.isnan(capture[i]) else float(capture[i]),domain_exit_s=None if torch.isnan(exit_time[i]) else float(exit_time[i]),minimum_margin=float(minimum[i]),final_state=z[i].tolist(),initial_controls=first[i].tolist(),yaw_effort=yaw_sum[i].tolist()))
 dump(R/f'closed_loop_dt{dt}.json',dict(duration_s=15.,dt=dt,starts=base,rows=results,models=[dict(path=str(p),sha256=sha(p)) for p in [p0,p1]],qualification='exploratory fixed checkpoint policy comparisons, no optimality or unseen-state certification; stop at capture/domain exit'))
 print('finished',dt,flush=True)

response();history();games(.04);games(.02)
