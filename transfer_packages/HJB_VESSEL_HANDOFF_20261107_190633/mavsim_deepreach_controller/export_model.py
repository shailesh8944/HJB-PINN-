#!/usr/bin/env python3
"""Export the exact-boundary SIREN checkpoint to a NumPy-only runtime."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch

DEFAULT = Path('/mnt/newvolume/HJB-PINN1/Deep reachability/output/nocoriolis_recheck/step34_10s_sharpen/seed0_exact_boundary/joint_30000.pt')

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--checkpoint',type=Path,default=DEFAULT); ap.add_argument('--out',type=Path,default=Path(__file__).with_name('model_step34.npz'))
    ap.add_argument('--physics',default='step-34 no-Coriolis ablation',help='training physics lineage of this checkpoint')
    ap.add_argument('--note',default='')
    a=ap.parse_args()
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=False); s=ck.get('state_dict',ck.get('net')); arrays={}
    spec=ck.get('network',{})
    if spec and (spec.get('layers')!=3 or spec.get('w0')!=30):
        raise ValueError('NumPy runtime requires three sine layers with w0=30')
    # Checkpoints trained with --nonneg-correction wrap the SIREN, so the keys
    # are net.inner.* and the correction is N = softplus(raw) rather than raw.
    # Exporting such a checkpoint through the old path raised KeyError; worse,
    # had the keys matched, the NumPy runtime had no softplus and would have
    # produced a wrong value AND a wrong costate, i.e. a wrong controller.
    pre = 'net.inner.' if 'net.inner.lo' in s else 'net.'
    nonneg = bool(spec.get('nonneg',ck.get('experiment',{}).get('nonneg_correction', pre=='net.inner.')))
    arrays['lo']=s[pre+'lo'].cpu().numpy(); arrays['hi']=s[pre+'hi'].cpu().numpy()
    for j,i in enumerate((0,2,4,6)):
        arrays[f'w{j}']=s[f'{pre}net.{i}.weight'].cpu().numpy()
        arrays[f'b{j}']=s[f'{pre}net.{i}.bias'].cpu().numpy()
    arrays['nonneg']=np.asarray(1 if nonneg else 0)
    meta={'checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':sha256(a.checkpoint),'horizon_s':float(ck.get('metadata',{}).get('horizon',ck.get('horizon'))),'formulation':'V=ell+t*N; three 512-wide sine layers; w0=30','nonneg_correction':nonneg,'N_definition':('softplus(raw)' if nonneg else 'raw'),'physics':a.physics,'note':a.note,'accepted_safety_model':False,'reflection_required':bool(spec.get('reflection',False))}
    arrays['metadata_json']=np.asarray(json.dumps(meta))
    a.out.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(a.out,**arrays)
    a.out.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2)); print(a.out)
if __name__=='__main__': main()
