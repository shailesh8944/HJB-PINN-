"""Gated two-player Section III diagnostic, diagnostic lookahead comparison through 1.5 seconds."""
import argparse
import json
import shutil
import time
from pathlib import Path
import torch
from pilot_core import load_model,ROOT,Value,dump,sha,save_model,sample_states,derivatives,gate
from vessel_dynamics import game_vi_residual
from evaluate_pilot import evaluate
from mpc_dataset import frozen,generate,data_loss,balanced_weight


def run(cfg,seed,out,device):
    out.mkdir(exist_ok=False)
    torch.manual_seed(seed)
    model,initial=load_model(Path(cfg['initial_checkpoints'][str(seed)]),device)
    assert model.spec==cfg['network']
    model.train()
    opt=torch.optim.Adam(model.parameters(),lr=cfg['training']['lr'])
    opt.load_state_dict(initial['optimizer'])
    rng={name:torch.Generator(device=device).manual_seed(offset+seed)
         for name,offset in [('pde',1000),('targets',2000),('data',3000)]}
    accepted=[.2,.4,.5]; terminal_model=frozen(model); accepted_horizon=.5
    shutil.copy2(cfg['initial_checkpoints'][str(seed)],out/'initial.pt')
    previous_checkpoint='initial.pt'
    start=time.monotonic(); records=[]; train=cfg['training']
    weight=1. if train['loss_weighting'] in ('paper_l2','official_mean_abs') else train['mpc_weight']
    for stage,horizon in enumerate(cfg['horizons']):
        if horizon-accepted_horizon>cfg['mpc']['lookahead']+1e-6:
            raise RuntimeError('curriculum jumps beyond accepted terminal coverage')
        dataset=None; passed=False
        # Optional distinct phase; disabled in this first data-method experiment.
        total=train['steps_per_stage']+(cfg['fine_tuning']['steps'] if cfg['fine_tuning']['enabled'] and stage==len(cfg['horizons'])-1 else 0)
        for update in range(1,total+1):
            fine=update>train['steps_per_stage']
            if fine and update==train['steps_per_stage']+1:
                for group in opt.param_groups:group['lr']=cfg['fine_tuning']['lr']
            if update>=train['mpc_warmup'] and (dataset is None or (update-train['mpc_warmup'])%train['mpc_refresh']==0 or (fine and update==train['steps_per_stage']+1)):
                refresh_path=out/f'policy_stage{stage}_update{update}.pt'
                save_model(refresh_path,model,opt,{'seed':seed,'stage':stage,'next_update':update,'config':cfg})
                tick=time.monotonic()
                torch.save({'targets_rng':rng['targets'].get_state()},out/f'target_rng_stage{stage}_update{update}.pt')
                print(json.dumps({'event':'dataset_start','seed':seed,'stage':stage,'update':update}),flush=True)
                dataset_cfg=json.loads(json.dumps(cfg))
                dataset_cfg['mpc']['policy_only']=fine
                dataset,provenance=generate(model,frozen(model),accepted_horizon,horizon,dataset_cfg,rng['targets'])
                provenance.update(policy_checkpoint=refresh_path.name,policy_sha256=sha(refresh_path),
                                  terminal_checkpoint=refresh_path.name,
                                  terminal_sha256=sha(refresh_path))
                dataset_file=f'dataset_stage{stage}_update{update}.pt'
                cpu={p:{k:v.cpu() for k,v in d.items()} for p,d in dataset.items()}
                torch.save({'data':cpu,'provenance':provenance},out/f'dataset_stage{stage}_update{update}.pt')
                print(json.dumps({'seed':seed,'stage':stage,'refresh':update,
                                  'rows':{p:len(d['states']) for p,d in dataset.items()},
                                  'seconds':time.monotonic()-tick}),flush=True)
            current=accepted_horizon+(horizon-accepted_horizon)*min(1.,update/train['steps_per_stage'])
            z=sample_states(train['batch'],device,rng['pde'])
            tau=current*torch.rand(len(z),device=device,generator=rng['pde'])
            v,vt,g=derivatives(model,z,tau,graph=True)
            lp=game_vi_residual(z,v,vt,g).abs().mean()
            ld=lp.new_zeros(())
            if dataset is not None:
                ld=data_loss(model,dataset,train['data_batch'],rng['data'],
                             cfg['fine_tuning']['false_safe_weight'] if fine else None,max_time=current)
                if train['loss_weighting'] in ('paper_l2','official_mean_abs') and float(ld.detach())>1e-8:
                    weight=balanced_weight(lp,ld,model,weight)
            loss=lp+weight*ld
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),train['gradient_clip'],error_if_nonfinite=True)
            opt.step()
            if update%100==0:
                row={'seed':seed,'stage':stage,'horizon':horizon,'update':update,'pde':float(lp.detach()),
                     'data':float(ld.detach()),'weight':weight,'gradient_norm':float(norm),'elapsed':time.monotonic()-start}
                with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(row),flush=True)
            if update%train['check_every']==0 or update==total:
                metadata={'seed':seed,'stage':stage,'horizon':horizon,'update':update,'config':cfg,
                          'non_deployment':True,'evaluation_pending':True,'weight':weight}
                ck=out/f'stage{stage}_step{update}.pt'
                save_model(ck,model,opt,metadata)
                # Save generator states separately for reproducible continuation.
                torch.save({'generators':{k:g.get_state() for k,g in rng.items()},
                            'torch_cpu':torch.get_rng_state(),'torch_cuda':torch.cuda.get_rng_state_all() if device.startswith('cuda') else [],
                            'dataset_file':dataset_file},
                           out/f'stage{stage}_step{update}.rng.pt')
                reports=[evaluate(model,h,cfg) for h in accepted+[horizon]]
                failures={str(r['horizon']):gate(r['metrics'],cfg['screening_limits']) for r in reports}
                passed=not any(failures.values())
                metadata.update(evaluation_pending=False,accepted_screening=passed,failures=failures)
                save_model(ck,model,opt,metadata)
                record={'horizon':horizon,'update':update,'passed':passed,'failures':failures,'checkpoint':ck.name}
                dump(out/f'stage{stage}_step{update}.json',{'record':record,'reports':reports})
                records.append(record);print(json.dumps({'evaluation':record,'seed':seed}),flush=True)
                require_fine=cfg['fine_tuning']['enabled'] and stage==len(cfg['horizons'])-1
                if update==total:
                    accepted.append(horizon);accepted_horizon=horizon
                    terminal_model=frozen(model);previous_checkpoint=ck.name
                    break
        # Diagnostic advancement is explicitly NOT screening acceptance.
    result={'seed':seed,'trained_horizons':accepted,'records':records,
            'status':'diagnostic_complete', 'all_stage_screening_passed':all(x['passed'] for x in records),
            'elapsed':time.monotonic()-start,'non_deployment':True}
    dump(out/'result.json',result)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--device',default='cuda')
    args=ap.parse_args();cfg=json.loads((ROOT/'experiment.json').read_text())
    if cfg['production_allowed'] or cfg['status']!='non_deployment_diagnostic' or max(cfg['horizons'])>1.5:
        raise RuntimeError('non-deployment 1.5-second limit')
    ready=json.loads((ROOT/'verification'/'section3_preflight.json').read_text())
    hashes={p.name:sha(p) for p in (ROOT/'source').glob('*.py')}
    if not ready['passed'] or ready['source_sha256']!=hashes or ready['config_sha256']!=sha(ROOT/'experiment.json'):
        raise RuntimeError('missing, stale or failed Section III preflight')
    torch.set_num_threads(4);args.out.mkdir(parents=True,exist_ok=False)
    shutil.copytree(ROOT/'source',args.out/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT/'verification'/'section3_preflight.json',args.out/'preflight.json')
    dump(args.out/'config.json',cfg)
    result=[]
    # Matched seeds and initial optimizer; only MPC lookahead changes between arms.
    for seed in cfg['seed_list']:
        for label,lookahead in [('madr_full',.2)]:
            arm=json.loads(json.dumps(cfg));arm['mpc']['lookahead']=lookahead
            print(json.dumps({'starting_arm':label,'seed':seed}),flush=True)
            item=run(arm,seed,args.out/f'{label}_seed{seed}',args.device)
            item['arm']=label;result.append(item)
            dump(args.out/'results.json',result)
    import evaluate_pilot
    original=evaluate_pilot.evaluation_states
    evaluations=[]
    for item in result:
        folder=args.out/f"{item['arm']}_seed{item['seed']}"
        model,_=load_model(folder/f'stage4_step{cfg["training"]["steps_per_stage"]+cfg["fine_tuning"]["steps"]}.pt',args.device)
        for fixture in ['regression_states.json','final_holdout.json']:
            data=json.loads((ROOT/fixture).read_text())
            evaluate_pilot.evaluation_states=lambda device,d=data:(torch.tensor(d['states'],device=device),d['names'])
            for horizon in [.5,1.,1.5]:
                report=evaluate_pilot.evaluate(model,horizon,cfg)
                report.update(failures=gate(report['metrics'],cfg['screening_limits']),fixture_sha256=sha(ROOT/fixture),checkpoint_sha256=sha(folder/f'stage4_step{cfg["training"]["steps_per_stage"]+cfg["fine_tuning"]["steps"]}.pt'))
                dump(folder/f'{fixture[:-5]}_h{horizon}.json',report)
                evaluations.append(dict(arm=item['arm'],seed=item['seed'],fixture=fixture,horizon=horizon,metrics=report['metrics'],failures=report['failures']))
    evaluate_pilot.evaluation_states=original
    dump(args.out/'final_evaluations.json',evaluations)


if __name__=='__main__':main()
