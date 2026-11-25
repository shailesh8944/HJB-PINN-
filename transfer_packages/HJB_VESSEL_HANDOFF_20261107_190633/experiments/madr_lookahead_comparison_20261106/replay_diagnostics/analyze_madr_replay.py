import sys,torch,json
from pathlib import Path
r=Path('/mnt/newvolume/HJB-PINN1/experiments/madr_lookahead_comparison_20261106');sys.path.insert(0,str(r/'runs/madr_full_001/source_snapshot'))
from pilot_core import load_model,dump
from mpc_dataset import simulate
torch.set_num_threads(4)
d=torch.load(r/'replay_failure.pt',map_location='cuda',weights_only=False);model,_=load_model(r/'runs/madr_full_001/madr_full_seed1/policy_stage3_update2500.pt','cuda');out={}
for copies in [1,100]:
 args=[d['z'].repeat_interleave(copies,0),d['tau'].repeat_interleave(copies,0),d['spec'],d['player'],d['sequence'].repeat_interleave(copies,0)]
 x=simulate(model,*args,**d['options']);out[str(copies)]=dict(score=x['score'].reshape(len(d['z']),copies)[:,0].tolist(),valid=x['valid'].reshape(len(d['z']),copies)[:,0].tolist())
out['expected']=d['expected'].tolist();out['stored_actual']=d['actual']['score'].tolist();out['full']=d['full'];out['player']=d['player'];out['max_abs_error']=float((d['expected']-d['actual']['score']).abs().max());dump(r/'replay_analysis.json',out);print(json.dumps(out))
