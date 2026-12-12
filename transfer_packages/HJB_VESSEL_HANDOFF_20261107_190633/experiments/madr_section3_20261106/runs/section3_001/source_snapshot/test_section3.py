"""Meaningful checks of time indexing, two-player objectives and curriculum."""
import json
import torch
from pilot_core import *
from mpc_dataset import *


def rejects(fn):
    try:fn()
    except (ValueError,RuntimeError):return
    raise AssertionError('invalid request accepted')


def main():
    torch.set_num_threads(4)
    cfg=json.loads((ROOT/'experiment.json').read_text());device='cuda'
    out=ROOT/'verification';out.mkdir(exist_ok=True)
    old=json.loads((out/'preflight.json').read_text())
    assert old['passed']
    model=Value(cfg['network']).to(device)
    rng=torch.Generator(device=device).manual_seed(9817)
    z=target_states(3,device,rng);tau=z.new_tensor([.041,.117,.19])
    spec=dict(cfg['mpc'],candidates=12,iterations=3)
    checks={}
    for player in ('p','e'):
        result=optimize(frozen(model),z,tau,spec,player,rng,policy_horizon=.2)
        hist=result['search_history']
        assert ((hist[:,1:]<=hist[:,:-1]+1e-6) if player=='p' else (hist[:,1:]>=hist[:,:-1]-1e-6)).all()
        assert (result['sequence'].norm(dim=-1)<=1.00001).all()
        rows=suffix_rows(result,tau);validate_rows(rows,.2)
        for i in range(3):
            mask=rows['trajectory_ids']==i
            assert abs(float(rows['weights'][mask].sum())-1.)<1e-6
            assert torch.allclose(rows['times'][mask],tau[i]-rows['step_ids'][mask]*result['dt'][i])
        checks[f'{player}_incumbent_monotonicity_and_suffix_times']=True
    # Explicit suffix example: min at step2, exclude step2 and later, keep initial.
    fake={'margins':torch.tensor([[1.,.8,.5,.6,.6],[.1,.2,.3,.4,.4]],device=device),
          'path':torch.zeros(2,4,9,device=device),'dt':torch.tensor([.1,.1],device=device)}
    r=suffix_rows(fake,torch.tensor([.3,.3],device=device))
    assert r['step_ids'].tolist()==[0,1,0]
    assert torch.allclose(r['targets'],r['targets'].new_tensor([.5,.5,.1]))
    checks['suffix_stops_before_min_and_keeps_initial']=True
    # Endpoint value must constrain suffix labels when it is the bottleneck.
    fake['margins'][0,-1]=-.2
    r=suffix_rows(fake,torch.tensor([.5,.5],device=device))
    assert torch.allclose(r['targets'][:3],r['targets'].new_full((3,),-.2))
    checks['terminal_continuation_in_suffix_minimum']=True
    rejects(lambda:simulate(model,z,tau+.2,spec,'p',accepted_horizon=0))
    rejects(lambda:simulate(model,z,tau+.2,spec,'p',accepted_horizon=.2))
    term=frozen(model)
    for player in ('p','e'):
        result=optimize(frozen(model),z,tau+.2,spec,player,rng,term,.2,.2)
        validate_rows(suffix_rows(result,tau+.2),.4)
    checks['bootstrap_requires_accepted_time_and_frozen_model']=True
    small=json.loads(json.dumps(cfg));small['training']['mpc_states']=6;small['mpc']=spec
    small['mpc']['chunk_states']=3
    data,trace=generate(model,None,0.,.2,small,rng)
    assert len(torch.unique(trace['times']))==6
    assert all(not t.requires_grad for d in data.values() for t in d.values())
    lp=values(model,z,tau).square().mean();ld=data_loss(model,data,8,rng)
    weight=balanced_weight(lp,ld,model,1.);assert math.isfinite(weight) and weight>0
    ft=data_loss(model,data,8,rng,false_safe_weight=100.);assert torch.isfinite(ft)
    checks['continuous_times_detached_labels_optional_losses']=True
    # Frozen terminal weights cannot follow subsequent learner updates.
    before=values(term,z,tau).clone()
    with torch.no_grad():next(model.parameters()).add_(.01)
    assert torch.equal(before,values(term,z,tau))
    checks['terminal_snapshot_is_independent']=True
    torch.save({'data':{p:{k:v.cpu() for k,v in d.items()} for p,d in data.items()},'provenance':trace},out/'dataset_smoke.pt')
    result={'passed':True,'tests':checks,'non_deployment_only':True,
            'source_sha256':{p.name:sha(p) for p in (ROOT/'source').glob('*.py')},
            'config_sha256':sha(ROOT/'experiment.json')}
    dump(out/'section3_preflight.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
