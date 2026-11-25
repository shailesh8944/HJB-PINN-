import sys,json,torch
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'source'))
from pilot_core import load_model,sha,dump,target_states
from mpc_dataset import frozen,optimize,suffix_rows,validate_rows
torch.set_num_threads(4)
cfg=json.loads((R/'experiment.json').read_text());g=torch.Generator(device='cuda').manual_seed(58120)
model,ck=load_model(Path(cfg['initial_checkpoints']['0']),'cuda');z=target_states(3,'cuda',g)
checks={}
for h in [.2,.5]:
 spec=dict(cfg['mpc'],lookahead=h,candidates=12,iterations=2)
 for player in ['p','e']:
  tau=z.new_tensor([.7,1.1,1.5]);result=optimize(frozen(model),z,tau,spec,player,g,frozen(model),1.3,.5)
  validate_rows(suffix_rows(result,tau),1.5)
  assert float(result['dt'].max())<=.020001
  assert (result['sequence'].norm(dim=-1)<=1.00001).all()
  checks[f'{h}_{player}_long_horizon']=True
for seed,path in cfg['initial_checkpoints'].items():
 a,ca=load_model(Path(path),'cuda');b,cb=load_model(Path(path),'cuda')
 assert all(torch.equal(ca['state_dict'][k],cb['state_dict'][k]) for k in ca['state_dict'])
 oa=torch.optim.Adam(a.parameters());ob=torch.optim.Adam(b.parameters());oa.load_state_dict(ca['optimizer']);ob.load_state_dict(cb['optimizer'])
 assert oa.param_groups[0]['lr']==ob.param_groups[0]['lr']==cfg['training']['lr']
 checks[f'seed{seed}_initial_sha256']=sha(Path(path))
dump(R/'comparison_checks.json',dict(passed=True,checks=checks));print('Comparison mechanics passed')
