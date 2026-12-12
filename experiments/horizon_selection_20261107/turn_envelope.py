import sys,torch,math
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'madr_lookahead_comparison_20261106/runs/madr_full_002/source_snapshot'))
from pilot_core import command,step,contained,dump
cases=[(u,a) for u in [0.,.4,.8] for a in range(15,180,15)]
torch.set_num_threads(2)
def run(dt):
 z=torch.zeros(len(cases),9,dtype=torch.float64);z[:,0]=4.
 z[:,3]=z[:,5]=torch.tensor([u for u,a in cases]);theta=torch.zeros(len(z),dtype=torch.float64)
 c=command(torch.tensor([[math.cos(math.radians(a)),math.sin(math.radians(a))] for u,a in cases],dtype=torch.float64))
 hits=torch.full((len(z),4),float('nan'));angles=torch.tensor([15,30,45,90])*math.pi/180;bad=torch.zeros(len(z),dtype=torch.bool)
 for k in range(round(15/dt)):
  old=z[:,8].clone();z=step(z,c,c,dt);theta+=(old+z[:,8])*dt/2
  mask=(theta[:,None]>=angles)&hits.isnan();hits[mask]=(k+1)*dt;bad|=~contained(z)
 rows=[]
 for i,(u,a) in enumerate(cases):rows.append(dict(u=u,ellipse_angle_deg=a,control=c[i].tolist(),turn_times=[None if torch.isnan(t) else float(t) for t in hits[i]],domain_exit=bool(bad[i])))
 dump(R/f'turn_envelope_dt{dt}.json',dict(angles=[15,30,45,90],rows=rows,qualification='best among constant admissible controls; not time-optimal maneuver solution'))
 for u in [0.,.4,.8]:
  print(dt,u,[(int(math.degrees(float(ang))),min([float(hits[i,j]) for i,(uu,a) in enumerate(cases) if uu==u and not bad[i] and not hits[i,j].isnan()],default=None)) for j,ang in enumerate(angles)])
run(.005);run(.01)
