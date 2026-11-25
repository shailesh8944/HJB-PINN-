"""Section III predictive data generation, separately for each game player.

The other player uses frozen value-gradient feedback. The current frozen snapshot supplies warm-search terminal estimates. In full-horizon
mode final labels come exclusively from simulated plant margins. Targets are approximate.
"""
import copy
import math
import torch
from config import FMAX, ALPHA_U, ALPHA_R
from pilot_core import (policy, values, terminal, command, project, step, contained,
                        target_states)


def frozen(model):
    result = copy.deepcopy(model).eval()
    for p in result.parameters(): p.requires_grad_(False)
    return result


@torch.no_grad()
def simulate(model, z, tau, spec, player, sequence=None, terminal_model=None,
             accepted_horizon=0., policy_horizon=None):
    if player not in ('p','e'): raise ValueError('invalid player')
    if not torch.isfinite(tau).all() or not (tau > 0).all(): raise ValueError('invalid time')
    look = tau.clamp_max(spec['lookahead'])
    remaining = (tau-look).clamp_min(0)
    if (remaining > accepted_horizon+1e-6).any():
        raise ValueError('terminal time exceeds previous trained horizon (diagnostic, not validated)')
    if (remaining > 1e-7).any() and terminal_model is None:
        raise ValueError('missing accepted terminal model')
    kmax = math.ceil(float(look.max())/spec['dt']-1e-6)
    dt = look/kmax
    if sequence is not None and (sequence.shape[0]!=len(z) or sequence.shape[2]!=2 or sequence.shape[1]>kmax):
        raise ValueError('sequence/time dimension mismatch')
    x = z.clone(); valid = contained(x)
    trace, margins, nominal = [x.clone()], [terminal(x)], []
    for k in range(kmax):
        time = tau-k*dt
        if policy_horizon is not None: time = time.clamp_max(policy_horizon)
        p,e = policy(model,x,time)
        act = p if player == 'p' else e
        # Normalize using the frozen physical ellipse, not rectangular limits.
        nominal.append(project((act-act.new_tensor([FMAX,0.]))/act.new_tensor([ALPHA_U,ALPHA_R])))
        if sequence is not None and k<sequence.shape[1]:
            act = command(sequence[:,k])
            if player == 'p': p=act
            else: e=act
        applied=p if player=='p' else e
        nominal[-1]=project((applied-applied.new_tensor([FMAX,0.]))/applied.new_tensor([ALPHA_U,ALPHA_R]))
        nxt = step(x,p,e,dt[:,None])
        good = contained(nxt); valid &= good
        x = torch.where(good[:,None],nxt,x)
        trace.append(x.clone()); margins.append(terminal(x))
    tail = terminal(x)
    use = remaining > 1e-7
    if use.any(): tail[use] = values(terminal_model,x[use],remaining[use])
    valid &= torch.isfinite(tail)
    # The endpoint distance and learned continuation both constrain the score.
    path = torch.stack(margins,1)
    augmented = torch.cat((path,tail[:,None]),1)
    return {'score':augmented.min(1).values,'valid':valid,'path':torch.stack(trace,1),
            'margins':augmented,'dt':dt,'nominal':torch.stack(nominal,1)}


@torch.no_grad()
def optimize(model,z,tau,spec,player,generator,terminal_model=None,
             accepted_horizon=0.,policy_horizon=None):
    full=spec.get('full_horizon',False)
    warm_history=None
    if full:
        # Released RobustMPC: short terminal-guided refinement, then full physical search.
        warm_spec=dict(spec,full_horizon=False,iterations=int(spec['iterations']*.4))
        warm=optimize(model,z,tau,warm_spec,player,generator,model,accepted_horizon,None)
        warm_history=warm['search_history']
        spec=dict(spec,lookahead=float(tau.max()),iterations=spec['iterations']+1-warm_spec['iterations'])
        options=dict(terminal_model=None,accepted_horizon=0.,policy_horizon=None)
        initial=simulate(model,z,tau,spec,player,sequence=warm['sequence'],**options)
    else:
        options=dict(terminal_model=terminal_model,accepted_horizon=accepted_horizon,
                     policy_horizon=policy_horizon)
        initial=simulate(model,z,tau,spec,player,**options)
    best_seq=initial['nominal']; b,k,_=best_seq.shape; n=spec['candidates']
    # Score saved open-loop controls in the same batch layout used for final labels.
    initial=simulate(model,z,tau,spec,player,best_seq,**options)
    batch_score_drift=0.
    best=initial['score'].masked_fill(~initial['valid'], math.inf if player=='p' else -math.inf)
    history=[best.clone()]; exits=0
    for iteration in range(spec['iterations']):
        seq=project(best_seq[:,None]+spec['sigma']*torch.randn(b,n,k,2,device=z.device,generator=generator))
        seq[:,0]=best_seq
        if iteration==0 and n>=10:
            angles=torch.arange(8,device=z.device)*(math.pi/4)
            seq[:,1:9]=torch.stack((angles.cos(),angles.sin()),1)[None,:,None,:]
            seq[:,9]=0
        result=simulate(model,z.repeat_interleave(n,0),tau.repeat_interleave(n),spec,player,
                        seq.reshape(b*n,k,2),**options)
        cost=result['score'].reshape(b,n); ok=result['valid'].reshape(b,n)
        exits+=int((~ok).sum())
        cost=cost.masked_fill(~ok,math.inf if player=='p' else -math.inf)
        candidate,index=cost.min(1) if player=='p' else cost.max(1)
        winner=seq[torch.arange(b,device=z.device),index]
        # Neural feedback can amplify GPU batch-dependent rounding near switches.
        # Re-evaluate selected controls before comparing with the incumbent;
        # never compare a large-batch score with a small-batch final trajectory.
        replay=simulate(model,z,tau,spec,player,winner,**options)
        finite=torch.isfinite(candidate)&torch.isfinite(replay['score'])
        if finite.any(): batch_score_drift=max(batch_score_drift,float((candidate[finite]-replay['score'][finite]).abs().max()))
        candidate=replay['score'].masked_fill(~replay['valid'],math.inf if player=='p' else -math.inf)
        better=candidate<best if player=='p' else candidate>best
        best_seq[better]=winner[better]
        best=torch.where(better,candidate,best); history.append(best.clone())
    if not torch.isfinite(best).all(): raise RuntimeError('no valid candidate for a target')
    result=simulate(model,z,tau,spec,player,best_seq,**options)
    if not result['valid'].all() or not torch.allclose(result['score'],best,atol=2e-5):
        raise RuntimeError('winning trajectory replay mismatch')
    result.update(sequence=best_seq,search_history=torch.stack(history,1),
                  candidate_exit_fraction=exits/(b*n*spec['iterations']),batch_score_drift_max=batch_score_drift)
    if full: result.update(warm_search_history=warm_history,label_source='full_physical_trajectory')
    return result


def suffix_rows(result,tau,trajectory_offset=0,official_rows=False):
    """Keep initial labels and extra states strictly before first minimum.

    Learned endpoint continuation participates in every suffix minimum.
    Endpoint-only labels are excluded to avoid copying the terminal net into
    itself. Remaining time is original tau minus elapsed time, never reset.
    """
    margins=result['margins']
    suffix=margins.flip(1).cummin(1).values.flip(1)
    first_min=margins.argmin(1)
    kmax=result['path'].shape[1]-1
    h=torch.arange(kmax,device=tau.device)[None,:]
    mask=(h<first_min[:,None]) | (h==0)
    if official_rows: mask=h<first_min[:,None]
    times=tau[:,None]-result['dt'][:,None]*h
    ids=torch.arange(len(tau),device=tau.device)[:,None].expand(-1,kmax)+trajectory_offset
    counts=mask.sum(1)[:,None].expand(-1,kmax)
    return {'states':result['path'][:,:kmax][mask].detach(),
            'times':times[mask].detach(),'targets':suffix[:,:kmax][mask].detach(),
            'trajectory_ids':ids[mask], 'step_ids':h.expand(len(tau),-1)[mask],
            'weights':torch.ones_like(times[mask]) if official_rows else counts[mask].float().reciprocal()}


def validate_rows(data,horizon):
    z,t,y=data['states'],data['times'],data['targets']
    if not len(z) or z.shape!=(len(z),9) or t.shape!=y.shape or t.shape!=(len(z),):
        raise ValueError('empty or malformed dataset')
    if not contained(z).all() or not torch.isfinite(t).all() or not torch.isfinite(y).all():
        raise ValueError('nonfinite or out-of-domain dataset')
    if not ((t>0)&(t<=horizon+1e-6)).all(): raise ValueError('invalid suffix times')
    if not ((y<=terminal(z)+2e-5)&(y>=-1.-2e-5)).all(): raise ValueError('invalid payoff range')
    if not torch.isfinite(data['weights']).all() or not (data['weights']>0).all():
        raise ValueError('invalid trajectory weighting')


def generate(model,terminal_model,accepted_horizon,horizon,cfg,generator):
    policy_model=frozen(model)
    n=cfg['training']['mpc_states']; device=next(model.parameters()).device
    starts=target_states(n,device,generator)
    # Continuous time, not the three fixed times of the earlier pilot.
    full=cfg['mpc'].get('full_horizon',False)
    tau=torch.full((n,),horizon,device=device) if full else horizon*torch.rand(n,device=device,generator=generator).clamp_min(1e-4)
    spec=cfg['mpc']; data={}; traces={}
    cap=accepted_horizon if accepted_horizon>0 else horizon
    for player in ('p','e'):
        chunks=[]; saved=[]
        for begin in range(0,n,spec['chunk_states']):
            end=min(n,begin+spec['chunk_states'])
            if spec.get('policy_only',False):
                result=simulate(policy_model,starts[begin:end],tau[begin:end],
                                dict(spec,lookahead=horizon),player)
                result.update(sequence=result['nominal'],search_history=result['score'][:,None],
                              candidate_exit_fraction=float((~result['valid']).float().mean()),
                              label_source='full_physical_policy_trajectory')
                if not result['valid'].all(): raise RuntimeError('fine-tuning policy exits state domain')
            else:
                result=optimize(policy_model,starts[begin:end],tau[begin:end],spec,player,generator,
                                terminal_model,accepted_horizon,cap)
            chunks.append(suffix_rows(result,tau[begin:end],begin,official_rows=full))
            saved.append({k:v.detach().cpu() if torch.is_tensor(v) else v for k,v in result.items()})
        data[player]={k:torch.cat([d[k] for d in chunks]) for k in chunks[0]}
        validate_rows(data[player],horizon)
        traces[player]=saved
    return data,{'starts':starts.cpu(),'times':tau.cpu(),'traces':traces,
                 'trained_terminal_horizon':accepted_horizon,'full_physical_targets':full,'policy_time_cap':cap,
                 'qualification':'approximate two-player response targets, not certified values'}


def data_loss(model,data,n,generator,false_safe_weight=None,max_time=None):
    losses=[]
    for player in ('p','e'):
        rows=data[player]
        weights=rows['weights']
        if max_time is not None: weights=weights*(rows['times']<=max_time+1e-6)
        if not bool(weights.sum()>0):
            losses.append(next(model.parameters()).sum()*0.)
            continue
        indices=torch.multinomial(weights,n,replacement=True,generator=generator)
        v=values(model,rows['states'][indices],rows['times'][indices]); y=rows['targets'][indices]
        error=(v-y).abs()
        if false_safe_weight is not None:
            error=torch.where((v>=0)&(y<0),false_safe_weight*error*v,error)
        losses.append(error.mean())
    return sum(losses)


def balanced_weight(pde,data,model,previous):
    params=[p for p in model.parameters() if p.requires_grad]
    gp=torch.autograd.grad(pde,params,retain_graph=True,allow_unused=True)
    gd=torch.autograd.grad(data,params,retain_graph=True,allow_unused=True)
    norm=lambda gs: torch.cat([g.detach().reshape(-1) for g in gs if g is not None]).abs().mean()
    numerator,denominator=norm(gp),norm(gd)
    if not torch.isfinite(numerator+denominator): raise FloatingPointError('nonfinite loss gradient')
    # Official exact-model mean-absolute parameter-gradient ratio, EMA and cap.
    return min(1e5,.9*previous+.1*float(numerator/(denominator+1e-16)))
