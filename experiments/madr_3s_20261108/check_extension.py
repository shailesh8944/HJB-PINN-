import sys,json,torch
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from pilot_core import load_model,target_states,sample_states,contained,derivatives,sha
from mpc_dataset import generate,frozen
cfg=json.loads((R/'experiment.json').read_text());torch.set_num_threads(2)
m,ck=load_model(cfg['initial_checkpoints']['1'],'cuda');rng=torch.Generator(device='cuda').manual_seed(80912)
for fn in [sample_states,target_states]:
 z=fn(128,'cuda',rng);assert contained(z).all();assert ((z[:32,0]>=3)&(z[:32,0]<=7)).all();assert z[:32,3:].abs().max()<=.2
 v,vt,g=derivatives(m,z,3.);assert all(torch.isfinite(x).all() for x in [v,vt,g])
small=json.loads(json.dumps(cfg));small['training']['mpc_states']=4;small['mpc'].update(candidates=8,iterations=10,chunk_states=4,lookahead=1.5)
data,provenance=generate(m,frozen(m),1.5,3.,small,rng)
assert set(data)=={'p','e'}
for v in data.values():assert (v['targets']>=-1.00002).all() and (v['times']<=3.).all()
(R/'extension_checks.json').write_text(json.dumps({'passed':True,'fixture_seed':80912,'max_horizon':3,'rows':{k:len(v['states']) for k,v in data.items()},'qualification':'small long-horizon generation smoke; not performance acceptance'},indent=2))
print('extension checks passed',flush=True)
