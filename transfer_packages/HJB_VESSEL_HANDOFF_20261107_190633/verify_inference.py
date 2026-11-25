from pathlib import Path
import sys,json,numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'mavsim_deepreach_controller'))
from deepreach_policy import DeepReachPolicy
p=DeepReachPolicy(root/'mavsim_deepreach_controller/model_madr_seed1_20261107.npz',symmetrise=False)
assert p.symmetrise
for row in json.loads((root/'inference_reference.json').read_text()):
 q=p.command(row['state'],row['remaining_s'])
 for k in ['value','gradient','pursuer_tau','evader_tau']:
  np.testing.assert_allclose(q[k],row[k],rtol=1e-7,atol=1e-8)
print('PASS: portable offline inference matches reference; no commands sent')
