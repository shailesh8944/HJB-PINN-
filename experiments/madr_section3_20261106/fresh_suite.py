"""Freeze unseen states before selecting a checkpoint; evaluate only on request.

Uses the unchanged evaluator with a different state fixture. This tests state
generalization, not independence of the solver or a minimax certificate.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'source'))


def create(path):
    if path.exists(): raise FileExistsError(path)
    rng=np.random.default_rng(731826405)
    states=[];names=[]
    for i in range(32):
        radius=rng.uniform(1.05,2.2) if i<16 else rng.uniform(2.8,6.)
        bearing=rng.uniform(-.08,.08) if i%2 else rng.uniform(-math.pi,math.pi)
        heading=math.pi+rng.uniform(-.12,.12) if i%3 else rng.uniform(-math.pi,math.pi)
        heading=math.atan2(math.sin(heading),math.cos(heading))
        z=np.array([radius*math.cos(bearing),radius*math.sin(bearing),heading,
                    rng.uniform(.1,.9),rng.uniform(-.15,.15),rng.uniform(.1,.9),
                    rng.uniform(-.15,.15),rng.uniform(-.35,.35),rng.uniform(-.35,.35)])
        if i%4==0:z[3:]=0.
        elif i%4==1:z[[4,6,7,8]]=0.
        states.extend((z.tolist(),(z*np.array([1,-1,-1,1,-1,1,-1,-1,-1])).tolist()))
        names.extend((f'blind_{i}',f'blind_{i}_reflected'))
    path.write_text(json.dumps({'seed':731826405,'states':states,'names':names,
                               'qualification':'unseen state fixture, finite-search diagnostic'},indent=2)+'\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--create',action='store_true')
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    fixture=ROOT/'fresh_states_731826405.json'
    if args.create:create(fixture);return
    if args.checkpoint is None or args.out is None:ap.error('checkpoint and out required')
    if args.out.exists():raise FileExistsError(args.out)
    import torch
    import evaluate_pilot
    from pilot_core import load_model,gate,sha,dump
    torch.set_num_threads(4)
    cfg=json.loads((ROOT/'experiment.json').read_text())
    data=json.loads(fixture.read_text())
    # Explicit fixture injection; model/training/source files are untouched.
    evaluate_pilot.evaluation_states=lambda device:(torch.tensor(data['states'],device=device),data['names'])
    model,_=load_model(args.checkpoint,'cuda')
    report=evaluate_pilot.evaluate(model,.5,cfg)
    report['failures']=gate(report['metrics'],cfg['screening_limits'])
    report['fixture_sha256']=sha(fixture)
    report['checkpoint_sha256']=sha(args.checkpoint)
    report['checkpoint']=str(args.checkpoint.resolve())
    dump(args.out,report)
    print(json.dumps({'failures':report['failures'],'metrics':report['metrics']}))


if __name__=='__main__':main()
