"""Paper-faithful DeepReach training for the five-state KCS Nomoto game."""
import argparse,json,time
from pathlib import Path
import torch

from kcs_nomoto import (BETA,HORIZON,NOMOTO_K_PER_S,NOMOTO_T_S,
                        RUDDER_MAX_DEG,STATE_HI,STATE_LO,TBAR,brt_residual)
from model import DeepReach5D,value_and_grads


def uniform(n,device,generator):
    lo,hi=torch.tensor(STATE_LO,device=device),torch.tensor(STATE_HI,device=device)
    return lo+(hi-lo)*torch.rand(n,5,device=device,generator=generator)


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results/reference"))
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps",type=int,default=100000);p.add_argument("--points",type=int,default=65000)
    p.add_argument("--source-points",type=int,default=1000);p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--checkpoint-every",type=int,default=10000)
    p.add_argument("--log-every",type=int,default=100);p.add_argument("--tbar",type=float,default=TBAR)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.tbar<=0 or not 0<=a.source_points<a.points:p.error("positive tbar and valid source-points required")
    torch.manual_seed(a.seed);g=torch.Generator(device=a.device).manual_seed(a.seed)
    model=DeepReach5D().to(a.device);opt=torch.optim.Adam(model.parameters(),lr=a.lr)
    history=[];started=time.monotonic()
    cfg={"method":"DeepReach-paper-exact-5state-Nomoto","states":["x/R","y/R","psi","q_e","q_p"],
         "dynamics_source":{"doi":"10.1201/9781003795490-16","model":"Nomoto-I",
                            "published_rudder_range_deg":[-35.0,35.0],"validation":"KCS SIMMAN 35-deg turning circle at 24 kn"},
         "nomoto":{"T_s":NOMOTO_T_S,"K_per_s":NOMOTO_K_PER_S,"rudder_max_deg":RUDDER_MAX_DEG,"Tbar":a.tbar},
         "beta":BETA,"horizon":HORIZON,"state_lo":STATE_LO,"state_hi":STATE_HI,
         "steps":a.steps,"points":a.points,"source_points":a.source_points,"lr":a.lr,
         "architecture":{"inputs":6,"hidden":512,"sine_hidden_layers":4,"w0":30,"value_scale":25},
         "analytical_or_grid_training_labels":False}
    for step in range(1,a.steps+1):
        active=HORIZON*step/a.steps;z=uniform(a.points,a.device,g)
        tau=active*torch.rand(a.points,device=a.device,generator=g)
        if a.source_points:tau[-a.source_points:]=0
        opt.zero_grad(set_to_none=True);value,dt,grad=value_and_grads(model,z,tau)
        residual=brt_residual(z,value,dt,grad,a.tbar);loss=residual.abs().sum()
        loss.backward();opt.step()
        record=step==1 or step%25==0 or step%a.log_every==0 or step%a.checkpoint_every==0 or step==a.steps
        if record:history.append({"step":step,"vi_mean":float(residual.abs().mean().detach()),
            "vi_p95":float(residual.abs().detach().quantile(.95)),"horizon":active})
        if step==1 or step%a.log_every==0:print(json.dumps(history[-1]),flush=True)
        if step%a.checkpoint_every==0 or step==a.steps:
            path=a.out/f"seed{a.seed}_step{step:06d}.pt"
            torch.save({"net":model.state_dict(),"config":cfg,"history":history,"step":step},path)
    cfg.update(checkpoint=str(path.resolve()),elapsed_seconds=time.monotonic()-started)
    (a.out/"manifest.json").write_text(json.dumps(cfg,indent=2)+"\n")


if __name__=="__main__":main()
