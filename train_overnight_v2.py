"""Corrective nine-state HJI training after the 2026-10-11 validation audit.

The vessel dynamics, state domain, Hamiltonian, actuator ellipse, target, and
20 s horizon are imported unchanged from train_overnight.py. This revision
only changes the value ansatz, state sampling, and loss aggregation so sparse
collision encounters cannot be hidden by an easy uniform-domain average.
"""
import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_overnight as base


METHOD = "nine-state-balanced-exact-linear-v2"
GROUPS = ("uniform", "near", "headon", "canonical", "orientation")


class ExactLinearValue(nn.Module):
    """V(z,t)=ell(z)+t*N(z,t), with exact V(z,0)=ell(z).

    Unlike the old softplus form, the correction has no saturated positive
    transform. The VI, obstacle, and nesting terms enforce the tube structure.
    """
    def __init__(self, siren):
        super().__init__()
        self.siren = siren
        with torch.no_grad():
            self.siren.net[-1].weight.zero_()
            self.siren.net[-1].bias.zero_()

    def forward(self, inp):
        z, t = inp[:, :9], inp[:, 9:10]
        return base.terminal(z)[:, None] + t * self.siren(inp)


def value_and_grads(net, z, t):
    inp = torch.cat((z, t[:, None]), 1).requires_grad_(True)
    value = net(inp).squeeze(1)
    grad = torch.autograd.grad(value.sum(), inp, create_graph=True)[0]
    return value, grad[:, 9], grad[:, :9]


def uniform(n, lo, hi, generator):
    return lo + (hi-lo)*torch.rand(n, 9, device=lo.device, generator=generator)


def signed_uniform(n, magnitude, device, generator):
    return magnitude*(2*torch.rand(n, device=device, generator=generator)-1)


def polar_positions(z, radius_lo, radius_hi, bearing_span, generator):
    n, device = len(z), z.device
    radius = radius_lo+(radius_hi-radius_lo)*torch.rand(n,device=device,generator=generator)
    bearing = signed_uniform(n,bearing_span,device,generator)
    z[:,base.IX]=radius*torch.cos(bearing)
    z[:,base.IY]=radius*torch.sin(bearing)


def targeted(n, kind, lo, hi, generator):
    z=uniform(n,lo,hi,generator); device=z.device
    if kind == "near":
        polar_positions(z,1.001,3.0,math.pi,generator)
        z[:,base.IPSI]=signed_uniform(n,math.pi,device,generator)
        z[:,[base.IUE,base.IUI]]=.2+torch.rand(n,2,device=device,generator=generator)
        z[:,[base.IVE,base.IVI]]=signed_uniform(2*n,.12,device,generator).reshape(n,2)
        z[:,[base.IRE,base.IRI]]=signed_uniform(2*n,.25,device,generator).reshape(n,2)
    elif kind == "headon":
        polar_positions(z,1.001,10.0,.20,generator)
        z[:,base.IPSI]=math.pi+signed_uniform(n,.25,device,generator)
        z[:,base.IPSI]=torch.atan2(z[:,base.IPSI].sin(),z[:,base.IPSI].cos())
        z[:,[base.IUE,base.IUI]]=.3+.9*torch.rand(n,2,device=device,generator=generator)
        z[:,[base.IVE,base.IVI]]=signed_uniform(2*n,.08,device,generator).reshape(n,2)
        z[:,[base.IRE,base.IRI]]=signed_uniform(2*n,.15,device,generator).reshape(n,2)
    elif kind == "canonical":
        polar_positions(z,1.001,8.0,.16,generator)
        modes=torch.randint(0,4,(n,),device=device,generator=generator)
        z[:,base.IPSI]=torch.tensor([math.pi,-math.pi/2,0.,math.pi/2],device=device)[modes]
        z[:,base.IPSI]+=signed_uniform(n,.10,device,generator)
        common=.2+torch.rand(n,device=device,generator=generator)
        z[:,base.IUE]=common+signed_uniform(n,.10,device,generator)
        z[:,base.IUI]=common+signed_uniform(n,.10,device,generator)
        z[:,[base.IVE,base.IVI,base.IRE,base.IRI]]=0
    elif kind == "orientation":
        polar_positions(z,1.001,5.0,math.pi,generator)
        z[:,base.IPSI]=signed_uniform(n,math.pi,device,generator)
        z[:,[base.IUE,base.IUI]]=.2+torch.rand(n,2,device=device,generator=generator)
        z[:,[base.IVE,base.IVI]]=signed_uniform(2*n,.2,device,generator).reshape(n,2)
        z[:,[base.IRE,base.IRI]]=signed_uniform(2*n,.4,device,generator).reshape(n,2)
    else:
        raise ValueError(kind)
    return z.clamp(lo,hi)


def training_states(batch, lo, hi, generator):
    counts=[batch//len(GROUPS)]*len(GROUPS)
    for i in range(batch-sum(counts)): counts[i]+=1
    chunks=[]
    for name,n in zip(GROUPS,counts):
        chunks.append(uniform(n,lo,hi,generator) if name=="uniform" else targeted(n,name,lo,hi,generator))
    return torch.cat(chunks),counts


def tail_mean(x, fraction=.02):
    flat=x.flatten()
    return flat.topk(max(1,math.ceil(flat.numel()*fraction))).values.mean()


def fixed_validation(device):
    x=torch.linspace(1.01,5,1024,device=device)
    z=torch.zeros(1024,9,device=device)
    z[:,base.IX]=x;z[:,base.IPSI]=math.pi;z[:,base.IUE]=z[:,base.IUI]=.8
    return z


def diagnostics(net,z,t):
    value,dt,grad=value_and_grads(net,z,t)
    residual=base.game_vi_residual(z,value,dt,grad).abs()
    with torch.no_grad():
        gap=base.terminal(z)-value
    return dict(vi_mean=float(residual.mean().detach()),vi_p95=float(residual.quantile(.95).detach()),
                vi_max=float(residual.max().detach()),correction_mean=float(gap.mean()),
                correction_max=float(gap.max()))


def save_map(net,path,device,hist):
    # base.save_map works for any module that maps the same ten coordinates.
    base.save_map(net,str(path),device,hist=[(h["step"],h["loss"]) for h in hist])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',default='cuda')
    p.add_argument('--iters',type=int,default=150000)
    p.add_argument('--batch',type=int,default=65535)
    p.add_argument('--hidden',type=int,default=512)
    p.add_argument('--layers',type=int,default=3)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--hold-lr-scale',type=float,default=.3)
    p.add_argument('--warmup',type=int,default=1000)
    p.add_argument('--curric-frac',type=float,default=.5)
    p.add_argument('--tail-weight',type=float,default=.5)
    p.add_argument('--structure-weight',type=float,default=.5)
    p.add_argument('--save-every',type=int,default=5000)
    p.add_argument('--log-every',type=int,default=50)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--out',type=Path,default=Path('outputs/hji_9d_balanced_v2_seed0_150k_20261011'))
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.device.startswith('cuda') and not torch.cuda.is_available(): a.device='cpu'
    if a.batch < len(GROUPS): p.error('batch must be at least five')
    a.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);gen=torch.Generator(device=a.device).manual_seed(a.seed+20261011)
    lo=[-15,-15,-math.pi,-.2,-.6,-.2,-.6,-1.5,-1.5,-base.T_HORIZON]
    hi=[15,15,math.pi,1.2,.6,1.2,.6,1.5,1.5,0]
    net=ExactLinearValue(base.SIREN(lo,hi,a.hidden,a.layers)).to(a.device)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr)
    lo9=torch.tensor(lo[:9],device=a.device);hi9=torch.tensor(hi[:9],device=a.device)
    config={"method":METHOD,"dynamics":"unchanged train_overnight.py", "target_radius":base.R_COLLIDE,
            "horizon":base.T_HORIZON,"state_lo":lo,"state_hi":hi,"groups":GROUPS,
            "architecture":{"hidden":a.hidden,"layers":a.layers,"ansatz":"ell+t*N"},
            "loss":{"group_balanced_l1":True,"tail_fraction":.02,"tail_weight":a.tail_weight,
                    "obstacle_and_nesting_weight":a.structure_weight},
            "optimizer":{"name":"Adam","lr":a.lr,"hold_lr":a.lr*a.hold_lr_scale},
            "batch":a.batch,"iterations":a.iters,"seed":a.seed}
    start=0;history=[]
    if a.resume:
        paths=sorted(a.out.glob('ckpt_*.pt'))
        if paths:
            ck=torch.load(paths[-1],map_location=a.device,weights_only=False)
            if ck.get('method')!=METHOD: raise ValueError('incompatible checkpoint method')
            net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
            start=ck['iter']+1;history=ck['history']
            print(f'resumed {paths[-1]} at {start}',flush=True)
    fixed=fixed_validation(a.device);started=time.monotonic();last=started;last_step=start
    hold=max(a.warmup+1,round(a.curric_frac*a.iters))
    for step in range(start,a.iters):
        if step==hold:
            for group in opt.param_groups:group['lr']=a.lr*a.hold_lr_scale
        fraction=min(1.,max(0.,step-a.warmup)/max(1,hold-a.warmup))
        active=.001+(base.T_HORIZON-.001)*fraction
        z,counts=training_states(a.batch,lo9,hi9,gen)
        t=-active*torch.rand(a.batch,device=a.device,generator=gen)
        opt.zero_grad(set_to_none=True)
        value,dt,grad=value_and_grads(net,z,t)
        residual=base.game_vi_residual(z,value,dt,grad).abs()
        group_losses=[];offset=0
        for count in counts:
            r=residual[offset:offset+count]
            group_losses.append(r.mean()+a.tail_weight*tail_mean(r))
            offset+=count
        vi=torch.stack(group_losses).mean()
        ell=base.terminal(z);obstacle=tail_mean((value-ell).clamp_min(0))
        remaining=-t
        more=remaining+(active-remaining)*torch.rand(a.batch,device=a.device,generator=gen)
        value_more=net(torch.cat((z,-more[:,None]),1)).squeeze(1)
        nesting=tail_mean((value_more-value).clamp_min(0))
        loss=vi+a.structure_weight*(obstacle+nesting)
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
        record=step==start or step%100==0 or step==a.iters-1
        if record:
            with torch.enable_grad():
                d=diagnostics(net,fixed,torch.full((len(fixed),),-active,device=a.device))
            history.append({"step":step,"loss":float(loss.detach()),"vi":float(vi.detach()),
                "obstacle_tail":float(obstacle.detach()),"nesting_tail":float(nesting.detach()),
                "grad_norm":float(norm),"horizon":active,"lr":opt.param_groups[0]['lr'],
                "headon":d})
        if a.log_every and (step%a.log_every==0 or step==a.iters-1):
            now=time.monotonic();rate=(step-last_step)/max(now-last,1e-9);last=now;last_step=step
            h=history[-1] if record else None
            print(json.dumps({"step":step,"loss":float(loss.detach()),"horizon":active,
                "rate":rate,"headon_vi":None if h is None else h['headon']['vi_mean']}),flush=True)
        if a.save_every and step>start and (step%a.save_every==0 or step==a.iters-1):
            path=a.out/f'ckpt_{step:07d}.pt'
            torch.save({"method":METHOD,"net":net.state_dict(),"opt":opt.state_dict(),
                        "iter":step,"history":history,"config":config},path)
            map_path=a.out/f'danger_safe_{step:07d}.png';save_map(net,map_path,a.device,history)
            shutil.copyfile(map_path,a.out/'danger_safe.png')
            print(f'[checkpoint] {path}',flush=True)
    config['elapsed_seconds']=time.monotonic()-started
    config['last_checkpoint']=str(path.resolve()) if 'path' in locals() else None
    (a.out/'manifest.json').write_text(json.dumps(config,indent=2)+'\n')


if __name__=='__main__': main()
