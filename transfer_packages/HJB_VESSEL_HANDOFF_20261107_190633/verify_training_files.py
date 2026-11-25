from pathlib import Path
import json,hashlib,sys,importlib.util
root=Path(__file__).resolve().parent
base=root/'experiments/madr_lookahead_comparison_20261106'
cfg=json.loads((base/'experiment.json').read_text())
ready=json.loads((base/'verification/section3_preflight.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert ready['source_sha256']=={p.name:sha(p) for p in (base/'source').glob('*.py')}
assert ready['config_sha256']==sha(base/'experiment.json')
for value in cfg['initial_checkpoints'].values():
 relative=Path(value).relative_to('/mnt/newvolume/HJB-PINN1')
 assert (root/relative).is_file(),relative
for name in ['regression_states.json','final_holdout.json']:
 assert (base/name).is_file(),name
print('PASS: source/config match recorded preflight; initial checkpoints and fixtures present')
if importlib.util.find_spec('torch') is None:
 print('PyTorch unavailable: model-loading check skipped. Install appropriate PyTorch before training.')
else:
 import torch
 sys.path.insert(0,str(base/'source'))
 from pilot_core import load_model
 for seed,run in [(0,'madr_full_001'),(1,'madr_full_002'),(2,'madr_full_002')]:
  model,data=load_model(base/'runs'/run/f'madr_full_seed{seed}'/'stage4_step8000.pt','cpu')
  assert torch.isfinite(model(torch.tensor([[5.,0.,3.14159265,0.,0.,0.,0.,0.,0.,-1.3]]))).all()
 print('PASS: all three final checkpoints load and produce finite values on CPU')
print('No training started. This checks files, not portability of every historical launcher or scientific acceptance.')
