import sys,json,torch,types
from pathlib import Path
r=Path('/mnt/newvolume/HJB-PINN1/experiments/madr_lookahead_comparison_20261106');sys.path.insert(0,str(r/'runs/madr_full_001/source_snapshot'))
from pilot_core import load_model
m=types.ModuleType('replay_mpc');s=(r/'runs/madr_full_001/source_snapshot/mpc_dataset.py').read_text();s=s.replace("raise RuntimeError('winning trajectory replay mismatch')", "torch.save({'z':z,'tau':tau,'spec':spec,'player':player,'options':options,'sequence':best_seq,'expected':best,'actual':result,'full':full},'/mnt/newvolume/HJB-PINN1/experiments/madr_lookahead_comparison_20261106/replay_failure.pt'); print('MISMATCH',player,full,'expected',best.tolist(),'actual',result['score'].tolist(),'valid',result['valid'].tolist(),flush=True); raise RuntimeError('winning trajectory replay mismatch')")
exec(compile(s,'instrumented_snapshot','exec'),m.__dict__)
torch.set_num_threads(4);p=r/'runs/madr_full_001/madr_full_seed1';model,_=load_model(p/'policy_stage3_update2500.pt','cuda');cfg=json.loads((r/'runs/madr_full_001/config.json').read_text());g=torch.Generator(device='cuda');g.set_state(torch.load(p/'target_rng_stage3_update2500.pt',weights_only=False)['targets_rng'].cpu())
print('Replaying exact saved refresh',flush=True)
m.generate(model,m.frozen(model),1.1,1.3,cfg,g)
print('NO MISMATCH',flush=True)
