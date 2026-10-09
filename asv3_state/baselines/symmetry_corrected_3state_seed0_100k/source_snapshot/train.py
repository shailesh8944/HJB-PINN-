"""Paper-faithful DeepReach training for the reduced three-state ASV game.

No analytical or grid values are used.  This mirrors the bundled DeepReach
defaults: 65k uniform coordinates, 1000 source-time coordinates, exact model,
four sine hidden layers, original max-form BRT residual, and Adam at 2e-5.
"""
import argparse, json, time
from pathlib import Path
import torch

from asv_problem import (ASV_SPEED_M_S, BETA, COLLISION_RADIUS_M, HORIZON,
                         CALIBRATION_STATUS, PHYSICAL_HORIZON_S, REFERENCE_STATE_HI,
                         REFERENCE_STATE_LO, STRAIGHT_EQUILIBRIUM_SPEED_M_S, TURN_RADIUS_M,
                         TURN_RATE_NEG_RAD_S, TURN_RATE_POS_RAD_S,
                         YAW_RATE_MAX_RAD_S, hamiltonian, terminal)
from model import DeepReachReferenceValue, value_and_grads


def uniform(n, device, generator):
    lo=torch.tensor(REFERENCE_STATE_LO,device=device)
    hi=torch.tensor(REFERENCE_STATE_HI,device=device)
    return lo+(hi-lo)*torch.rand(n,3,device=device,generator=generator)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("results/deepreach_reference"))
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps",type=int,default=100000)
    p.add_argument("--points",type=int,default=65000)
    p.add_argument("--source-points",type=int,default=1000)
    p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--checkpoint-every",type=int,default=1000)
    p.add_argument("--log-every",type=int,default=100)
    p.add_argument("--allow-model-derived-calibration",action="store_true",
                   help="run a diagnostic despite missing independent ASV trial validation")
    a=p.parse_args()
    if not a.allow_model_derived_calibration:
        p.error("ASV speed/yaw calibration is model-derived and not physically validated; "
                "supply measured calibration first or explicitly use --allow-model-derived-calibration for a diagnostic")
    if not 0 <= a.source_points < a.points: p.error("source-points must lie in [0, points)")
    a.out.mkdir(parents=True,exist_ok=True); torch.manual_seed(a.seed)
    generator=torch.Generator(device=a.device).manual_seed(a.seed)
    model=DeepReachReferenceValue().to(a.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=a.lr)
    history=[]; started=time.monotonic()
    config={"method":"DeepReach-paper-Air3D-exact","analytical_or_grid_training_labels":False,
        "problem":"reduced-3state-ASV-Merz","calibration_status":CALIBRATION_STATUS,
        "result_status":"diagnostic_not_physical_validation",
        "seed":a.seed,"steps":a.steps,
        "points":a.points,"source_points":a.source_points,
        "lr":a.lr,"horizon":HORIZON,"state_lo":REFERENCE_STATE_LO,"state_hi":REFERENCE_STATE_HI,
        "physical_calibration":{"source":"asv_3state_verification/calibration.json",
            "speed_m_s":ASV_SPEED_M_S,"turn_rate_positive_rad_s":TURN_RATE_POS_RAD_S,
            "turn_rate_negative_rad_s":TURN_RATE_NEG_RAD_S,
            "symmetric_yaw_rate_limit_rad_s":YAW_RATE_MAX_RAD_S,
            "turn_radius_m":TURN_RADIUS_M,"collision_radius_m":COLLISION_RADIUS_M,
            "beta":BETA,"physical_horizon_s":PHYSICAL_HORIZON_S,
            "straight_equilibrium_speed_m_s":STRAIGHT_EQUILIBRIUM_SPEED_M_S,
            "symmetry_override":{"Dy_u_absv":0.0,"Dn_u_absr":0.0}},
        "architecture":{"raw_inputs":["tau","x_normalized","y_normalized","theta_normalized"],
            "hidden":512,"sine_hidden_layers":4,"w0":30,"value_scale":25.0},
        "loss":"sum(abs(max(V_tau-H, V-ell)))","sampling":"uniform"}
    for step in range(1,a.steps+1):
        active=HORIZON*step/a.steps
        z=uniform(a.points,a.device,generator)
        tau=active*torch.rand(a.points,device=a.device,generator=generator)
        if a.source_points: tau[-a.source_points:]=0.
        optimizer.zero_grad(set_to_none=True)
        value,dvdt,grad=value_and_grads(model,z,tau)
        residual=torch.maximum(dvdt-hamiltonian(z,grad),value-terminal(z))
        loss=residual.abs().sum(); loss.backward(); optimizer.step()
        record=(step==1 or step%25==0 or step%a.log_every==0
                or step%a.checkpoint_every==0 or step==a.steps)
        if record:
            history.append({"step":step,"vi_mean":float(residual.abs().mean().detach()),
                "vi_p95":float(residual.abs().detach().quantile(.95)),"horizon":active,"lr":a.lr})
        if step==1 or step%a.log_every==0:
            print(json.dumps(history[-1]),flush=True)
        if step%a.checkpoint_every==0 or step==a.steps:
            path=a.out/f"seed{a.seed}_step{step:06d}.pt"
            torch.save({"net":model.state_dict(),"method":"deepreach_reference",
                "time_coordinate":"positive","seed":a.seed,"step":step,
                "history":history,"config":config},path)
    config["checkpoint"]=str(path.resolve());config["elapsed_seconds"]=time.monotonic()-started
    (a.out/"manifest.json").write_text(json.dumps(config,indent=2)+"\n")


if __name__=="__main__": main()
