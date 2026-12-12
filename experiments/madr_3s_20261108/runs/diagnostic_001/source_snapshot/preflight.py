"""Regression tests for known launch defects and numerical game plumbing."""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from pilot_core import *
from anchor_audit import simulate, run_audit


def must_reject(fn):
    try: fn()
    except (ValueError, RuntimeError): return
    raise AssertionError('invalid input was accepted')


def main():
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg=json.loads((ROOT/'experiment.json').read_text())
    out=ROOT/'verification'; out.mkdir(exist_ok=True)
    tests={}
    old=ROOT.parent/'deepreach_frozen_scratch_20261106'/'source'
    for name in ('config.py','hydrodynamics.py','vessel_dynamics.py','value_network.py'):
        assert sha(old/name)==sha(ROOT/'source'/name), name
    tests['frozen_source_hashes']=True
    gen=torch.Generator(device=device).manual_seed(42)
    z=target_states(12,device,gen); t=z.new_full((len(z),),.5)
    labels=torch.stack((terminal(z)-.1,terminal(z)-.05),1)
    check_targets(z,t,labels,.5)
    must_reject(lambda:check_targets(z[:0],t[:0],labels[:0],.5))
    must_reject(lambda:check_targets(z,t+1,labels,.5))
    bad=labels.clone(); bad[0,0]=float('nan')
    must_reject(lambda:check_targets(z,t,bad,.5))
    badz=z.clone(); badz[0,3]=100
    must_reject(lambda:check_targets(badz,t,labels,.5))
    tests['empty_nan_out_of_domain_future_targets_rejected']=True
    limits=cfg['screening_limits']; valid={k:0. for k in limits}
    assert not gate(valid,limits)
    for k in limits:
        bad=dict(valid); del bad[k]; assert k in gate(bad,limits)
        bad=dict(valid); bad[k]=float('nan'); assert k in gate(bad,limits)
        bad=dict(valid); bad[k]=limits[k]+.01; assert k in gate(bad,limits)
    tests['missing_nan_failed_metrics_block_stage']=True
    model=Value(cfg['network']).to(device)
    # Nonconstant trained-like weights reveal missing-wrapper reloads.
    with torch.no_grad(): model.net.net[-1].weight.normal_(0,.001)
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'checkpoint.pt'; save_model(p,model,None,{'test':True})
        loaded,_=load_model(p,device)
        v,vt,g=derivatives(model,z,.5); w,wt,q=derivatives(loaded,z,.5)
        error=max(float((v-w).abs().max().detach()),float((g-q).abs().max()),float((vt-wt).abs().max()))
        assert error==0.
        a,b=policy(model,z,.5); c,d=policy(loaded,z,.5)
        assert torch.equal(a,c) and torch.equal(b,d)
    tests['value_gradient_control_roundtrip_max']=error
    assert float((values(model,z,0)-terminal(z)).abs().max())<1e-6
    assert float((values(model,z,.5)-values(model,reflect(z),.5)).abs().max())<1e-6
    tests['terminal_and_reflection']=True
    # Two independent coordinate formulations and numeric implementations.
    zd=z.double(); pseq=project(torch.randn(len(z),3,2,device=device,generator=gen)).double()
    eseq=project(torch.randn(len(z),3,2,device=device,generator=gen)).double()
    current=zd.clone(); cost=terminal(zd)
    for k in range(50):
        j=min(2,int(k*3/50))
        current=step(current,command(pseq[:,j]),command(eseq[:,j]),.01)
        cost=torch.minimum(cost,terminal(current))
    nc,nvalid,ns=simulate(zd.cpu().numpy(),pseq.cpu().numpy(),eseq.cpu().numpy(),.5,.01)
    err=float(np.max(np.abs(current.cpu().numpy()-ns)))
    costerr=float(np.max(np.abs(cost.cpu().numpy()-nc)))
    assert err<1e-7 and costerr<1e-7 and nvalid.all(), (err,costerr)
    tests['independent_global_relative_state_error']=err
    tests['independent_global_relative_payoff_error']=costerr
    spec=dict(cfg['mpc'],candidates=16,iterations=2)
    for player in ('p','e'):
        val,seq,details=search(model,z[:2],.1,spec,player,88)
        assert torch.isfinite(val).all() and (seq.norm(dim=-1)<=1.000001).all()
        replay,ok,_=rollout(model,z[:2],.1,spec['dt'],player,seq)
        assert ok.all() and torch.allclose(val,replay,atol=1e-6)
    tests['both_player_mpc_replay_and_actuator_bounds']=True
    anchors,_=evaluation_states(device)
    assert contained(anchors).all(), 'held-out angle/domain normalization'
    from evaluate_pilot import evaluate
    # Exercise the complete acceptance path before spending training updates.
    smoke=evaluate(model,.5,cfg)
    dump(out/'initial_evaluation.json',smoke)
    tests['full_heldout_evaluation_executes']=True
    audit=run_audit(out/'anchor_audit.json')
    assert max(r['dt_error_max'] for r in audit['reports']) < .05
    tests['restricted_anchor_dt_refinement']=True
    dump(out/'evaluation_states.json',{'states':evaluation_states('cpu')[0].tolist(),'names':evaluation_states('cpu')[1]})
    result={'passed':True,'non_deployment_only':True,'device':device,'torch':torch.__version__,
            'tests':tests,'source_sha256':{p.name:sha(p) for p in (ROOT/'source').glob('*.py')},
            'config_sha256':sha(ROOT/'experiment.json')}
    dump(out/'preflight.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
