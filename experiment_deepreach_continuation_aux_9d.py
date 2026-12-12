"""Matched warm-start trial: unchanged loss versus frozen-region PDE auxiliary.

No promotion. Both arms restore the same parameters, Adam moments and random
state. The sole objective difference is a fixed calibrated PDE-auxiliary weight.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import torch
import train_overnight as physics
from deepreach_continuation_aux_9d import (branch_summary, continuation_pde_loss,
                                         reference_gap, training_terms)
from train_deepreach_uniform_9d import uniform_states, value_and_grads
from train_deepreach_uniform_gated_9d import write_json, save_checkpoint
from validate_deepreach_uniform_9d import evaluate, load_checkpoint

PHYSICS_HASH = '1974327de5f1c3b3b8a454d7d457cf3f39d0580c3a996130ab9328cc2dfea33c'
SEEDS = (81091, 948201, 948202, 948203)


def batch(generator, points=131072, source=2000):
    z = uniform_states(points, 'cuda', generator)
    tau = 1.5*torch.rand(points, device='cuda', generator=generator)
    tau[-source:] = 0
    more = tau+(1.5-tau)*torch.rand(points, device='cuda', generator=generator)
    return z, tau, more


def validate(model, checkpoint, directory, step, seeds):
    model.eval()
    rows = []
    for seed in seeds:
        metrics, checks = evaluate(model, 1.5, 'cuda', validation_seed=seed)
        row = {'checkpoint': str(checkpoint.resolve()), 'step': step,
               'validation_seed': seed, 'metrics': metrics, 'checks': checks,
               'passed': all(c['pass'] for c in checks.values()),
               'failed': [k for k,c in checks.items() if not c['pass']]}
        write_json(directory/f'step{step:05d}.seed{seed}.json', row)
        rows.append(row)
    model.train()
    return rows


def audit(model, saved, out):
    # Independent, uniform held-out branch diagnostics; no sample is reused in
    # optimization. These measurements never set validation thresholds.
    gen = torch.Generator(device='cuda').manual_seed(948101)
    z = uniform_states(65536, 'cuda', gen)
    tau = 1.5*torch.rand(len(z), device='cuda', generator=gen)
    parts = []
    for a,t in zip(z.split(512), tau.split(512)):
        v,vt,p = value_and_grads(model,a,t)
        parts.append(torch.stack((vt-physics.game_hamiltonian(a,p),v-physics.terminal(a)),1).detach())
    data = torch.cat(parts)
    summary = branch_summary(data[:,0],data[:,1])
    res = torch.maximum(data[:,0],data[:,1]).abs()
    summary['time_bins'] = {f'{i*.3:.1f}-{(i+1)*.3:.1f}':float(res[(tau>=i*.3)&(tau<(i+1)*.3)].mean()) for i in range(5)}
    summary['margin'] = .05
    # Select a small weight once from two diagnostic TRAINING gradients,
    # never from validation performance. It stays fixed throughout the trial.
    calibration = []
    gen = torch.Generator(device='cuda')
    gen.set_state(saved['generator_state'].cpu())
    params = list(model.parameters())
    for i in range(2):
        zz,tt,tm = batch(gen)
        base,a,b,r,terms = training_terms(model,zz,tt,tm,2000)
        aux,mask = continuation_pde_loss(a,b,.05)
        gu = torch.autograd.grad(r.abs().mean(),params,retain_graph=True)
        ga = torch.autograd.grad(aux,params,retain_graph=True)
        gb = torch.autograd.grad(base,params)
        def norm(g): return torch.sqrt(sum(t.square().sum() for t in g))
        nu,na,nb = norm(gu),norm(ga),norm(gb)
        dot = sum((a*b).sum() for a,b in zip(gu,ga))
        calibration.append({'batch':i, 'uniform_vi_gradient_norm':float(nu),
             'aux_gradient_norm':float(na), 'base_gradient_norm':float(nb),
             'aux_vs_uniform_gradient_cosine':float(dot/(nu*na+1e-30)),
             'mask_fraction':float(mask.float().mean()),
             'max_weight_for_ten_percent_uniform_gradient':float(.1*nu/(na+1e-30))})
        del base,a,b,r,terms,aux,gu,ga,gb
    weight=min(.05,*(r['max_weight_for_ten_percent_uniform_gradient'] for r in calibration))
    report={'branch_diagnosis':summary,'training_gradient_calibration':calibration,
            'selected_aux_weight':weight,
            'selection_rule':'min(0.05, 0.1 * norm(uniform VI gradient)/norm(aux gradient)) over two training batches; frozen thereafter'}
    write_json(out/'diagnosis.json', report)
    print(json.dumps(report),flush=True)
    return weight


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=500)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--diagnosis',type=Path)
    args=parser.parse_args()
    if args.out.exists() or args.updates<1: parser.error('new output directory and positive budget required')
    torch.set_num_threads(4)
    assert hashlib.sha256(Path(physics.__file__).read_bytes()).hexdigest()==PHYSICS_HASH
    args.out.mkdir(parents=True)
    source_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    reference,saved=load_checkpoint(args.checkpoint,'cuda')
    cfg=saved['config']
    expected={'points':131072,'source_points':2000,'lr':5e-6,'structure_weight':.1,
              'terminal_slope_weight':.5,'tail_fraction':.05,'structure_huber_beta':.01,'slope_huber_beta':.05}
    assert all(cfg[k]==v for k,v in expected.items()), 'source settings differ from matched experiment'
    assert cfg['vi_regime_balance']['slow_yaw_weight']==.5
    assert cfg['vi_regime_balance']['slow_yaw_abs_max']==.25
    assert cfg['horizon_seconds']==20.
    if args.diagnosis:
        diagnosis=json.loads(args.diagnosis.read_text())
        assert diagnosis['source_sha256']==source_hash
        weight=diagnosis['selected_aux_weight']
        assert 0<weight<=.05
        write_json(args.out/'diagnosis.json',diagnosis)
    else:
        weight=audit(reference,saved,args.out)
        d=json.loads((args.out/'diagnosis.json').read_text());d['source_sha256']=source_hash
        write_json(args.out/'diagnosis.json',d)
    initial=validate(reference,args.checkpoint,args.out,0,SEEDS)
    if args.audit_only: return
    reference.eval().requires_grad_(False)
    manifest={'status':'running','source':str(args.checkpoint.resolve()),'source_sha256':source_hash,
              'horizon':1.5,'updates_per_arm':args.updates,'aux_weight':weight,'reference_gap_margin':.05,
              'promotion_allowed':False,'initial_validation':initial,'arms':{}}
    write_json(args.out/'manifest.json',manifest)
    for arm,w in [('control',0.),('continuation_aux',weight)]:
        model,saved=load_checkpoint(args.checkpoint,'cuda');model.train()
        opt=torch.optim.Adam(model.parameters(),lr=5e-6)
        opt.load_state_dict(saved['optimizer'])
        gen=torch.Generator(device='cuda');gen.set_state(saved['generator_state'].cpu())
        config=copy.deepcopy(saved['config'])
        config.update(continuation_source_checkpoint=str(args.checkpoint.resolve()),
                      continuation_updates=args.updates,continuation_horizon=1.5,
                      continuation_pde_aux_weight=w,continuation_reference_checkpoint=str(args.checkpoint.resolve()),
                      continuation_reference_sha256=source_hash,continuation_reference_margin=.05,
                      method='experimental frozen-continuation PDE auxiliary with uniform draws',
                      optimizer_initialization='identical saved Adam in both arms',promotion_allowed=False)
        directory=args.out/arm;directory.mkdir();write_json(directory/'config.json',config)
        manifest['active_arm']=arm;manifest['arms'][arm]={'status':'running','checkpoints':[]}
        write_json(args.out/'manifest.json',manifest)
        history=[];started=time.monotonic()
        for step in range(1,args.updates+1):
            z,t,tm=batch(gen)
            rg=reference_gap(reference,z,t)
            opt.zero_grad(set_to_none=True)
            base,a,b,r,terms=training_terms(model,z,t,tm,2000)
            aux,mask=continuation_pde_loss(a,rg,.05)
            # Exact same expression as the original trainer for the control.
            loss=base if w==0 else base+w*aux
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%50==0:
                row={'arm':arm,'step':step,'loss':float(loss.detach()),'aux_loss':float(aux.detach()),
                     'aux_weight':w,'gradient_norm':float(norm),'seconds':time.monotonic()-started,
                     **{k:float(v.detach()) for k,v in terms.items()},**branch_summary(a,b,mask)}
                history.append(row);print(json.dumps(row),flush=True)
            if step%100==0 or step==args.updates:
                cp=directory/f'step{step:05d}.pt'
                save_checkpoint(cp,model,opt,gen,config,int(saved.get('seed',0)),saved['step']+step,step,1.5,history)
                results=validate(model,cp,directory,step,SEEDS if step==args.updates else (81091,))
                if results[0]['passed'] and step!=args.updates:
                    results+=validate(model,cp,directory,step,SEEDS[1:])
                manifest['arms'][arm]['checkpoints'].extend(results)
                write_json(args.out/'manifest.json',manifest)
                print(json.dumps({'arm':arm,'validation_step':step,'uniform':results[0]['metrics']['vi_uniform_l1'],
                                  'failed':results[0]['failed']}),flush=True)
            del base,a,b,r,terms,aux,loss
        manifest['arms'][arm]['status']='complete'
        manifest['arms'][arm]['final_rng_sha256']=hashlib.sha256(gen.get_state().cpu().numpy().tobytes()).hexdigest()
        write_json(args.out/'manifest.json',manifest)
        del model,opt,saved
        torch.cuda.empty_cache()
    assert len({a['final_rng_sha256'] for a in manifest['arms'].values()})==1
    manifest['status']='completed_no_promotion'
    write_json(args.out/'manifest.json',manifest)


if __name__=='__main__': main()
