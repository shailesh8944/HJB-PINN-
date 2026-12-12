from pathlib import Path
# Reuse the exact prior tested rollout implementation without executing its search.
exec(Path(__file__).with_name('probe.py').read_text().split('cases=[]')[0])
from pilot_core import derivatives
out=[]
paths=[P/'runs/madr_full_001/madr_full_seed0/stage4_step8000.pt',P/'runs/madr_full_002/madr_full_seed1/stage4_step8000.pt',P/'runs/madr_full_002/madr_full_seed2/stage3_step2000.pt']
for ck in paths:
 m,_=load_model(ck,'cpu');m=m.double();cases=[]
 for heading in [178,180,182]:
  cases.append(dict(heading=heading,duration=0,a=[0,0],label='self'))
  cases.append(dict(heading=heading,duration=3.,a=[-.5,(-1 if heading<=180 else 1)*math.sqrt(3)/2],label='evader_turn_prefix'))
 rows,traces=run(cases,.025)
 z=torch.tensor([[5,0,math.atan2(math.sin(math.radians(h)),math.cos(math.radians(h))),0,0,0,0,0,0] for h in [178,180,182]],dtype=torch.float64)
 v,vt,g=derivatives(m,z,1.3);p,e=policy(m,z,1.3)
 out.append({'checkpoint':str(ck),'sha256':sha(ck),'rows':rows,'initial_value':v.detach().tolist(),'initial_gradient':g.detach().tolist(),'initial_p_control':p.tolist(),'initial_e_control':e.tolist()})
 print(str(ck),[(r['heading'],r['label'],r['capture_s'],round(r['minimum_distance'],3)) for r in rows],flush=True)
(R/'checkpoint_comparison.json').write_text(json.dumps(out,indent=2))
