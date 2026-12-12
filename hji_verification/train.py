"""Train KCS with the current ASV exact-boundary/replay HJI method only."""
import argparse, json, math, time
from pathlib import Path
import torch

from kcs_problem import BETA, HORIZON, STATE_HI, STATE_LO, hamiltonian, terminal
from model import ExactBoundaryValue, value_and_grads


def uniform(n, device, gen):
    lo, hi = torch.tensor(STATE_LO, device=device), torch.tensor(STATE_HI, device=device)
    return lo + (hi - lo) * torch.rand(n, 3, device=device, generator=gen)


def targeted(n, device, gen, kind):
    z = uniform(n, device, gen)
    if kind == "near":
        radius = BETA + .005 + .295 * torch.rand(n, device=device, generator=gen)
        bearing = .35 * (2 * torch.rand(n, device=device, generator=gen) - 1)
        heading = math.pi + .45 * (2 * torch.rand(n, device=device, generator=gen) - 1)
    elif kind == "replay":
        near = torch.rand(n, device=device, generator=gen) < .5
        radius = torch.where(near,
            BETA + .005 + .295 * torch.rand(n, device=device, generator=gen),
            2.0 + 1.2 * torch.rand(n, device=device, generator=gen))
        bearing = .12 * (2 * torch.rand(n, device=device, generator=gen) - 1)
        modes = torch.randint(0, 4, (n,), device=device, generator=gen)
        heading = torch.tensor([math.pi, -math.pi/2, 0., math.pi/2], device=device)[modes]
        heading += .08 * (2 * torch.rand(n, device=device, generator=gen) - 1)
    elif kind == "headon":
        radius = BETA + (3.2 - BETA) * torch.rand(n, device=device, generator=gen)
        bearing = .12 * (2 * torch.rand(n, device=device, generator=gen) - 1)
        heading = torch.full((n,), math.pi, device=device)
    else:  # full orientation coverage; half the samples hug the capture boundary
        near = torch.rand(n, device=device, generator=gen) < .5
        # Keep broad samples from uniform(), which guarantees the declared box.
        # Only replace the near-boundary subset with polar samples; their radius
        # is small enough that they also remain inside the box.
        radius = BETA + .005 + .295 * torch.rand(n, device=device, generator=gen)
        bearing = math.pi * (2 * torch.rand(n, device=device, generator=gen) - 1)
        heading = math.pi * (2 * torch.rand(n, device=device, generator=gen) - 1)
        z[near, 0], z[near, 1] = radius[near] * bearing[near].cos(), radius[near] * bearing[near].sin()
        z[:, 2] = heading
        z[:, 2] = torch.atan2(z[:, 2].sin(), z[:, 2].cos())
        return z
    z[:, 0], z[:, 1], z[:, 2] = radius * bearing.cos(), radius * bearing.sin(), heading
    z[:, 2] = torch.atan2(z[:, 2].sin(), z[:, 2].cos())
    return z


def training_states(n, device, gen, orientation_fraction):
    """ASV encounter mixture plus a tunable all-heading fraction."""
    z = uniform(n, device, gen)
    a, b, c, d = round(.25*n), round(.25*n), round(.10*n), round(orientation_fraction*n)
    if a+b+c+d >= n:
        raise ValueError("targeted fractions must leave uniform samples")
    z[:a] = targeted(a, device, gen, "near")
    z[a:a+b] = targeted(b, device, gen, "replay")
    z[a+b:a+b+c] = targeted(c, device, gen, "headon")
    z[a+b+c:a+b+c+d] = targeted(d, device, gen, "orientation")
    return z


def tail_mean(x, fraction=.05):
    return x.flatten().topk(max(1, math.ceil(x.numel()*fraction))).values.mean()


def balanced_residual(z, v, dt, grad, correction, tau):
    gap = terminal(z) - v
    obstacle = torch.where(tau <= .1, correction, gap)
    return torch.minimum(dt + hamiltonian(z, grad), obstacle)


def horizon_at(step, steps, curriculum_fraction):
    return min(HORIZON, .001 + HORIZON * step / max(1, curriculum_fraction * steps))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/current_asv_method"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--checkpoint-every", type=int, default=5000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--hold-lr-scale", type=float, default=.3)
    p.add_argument("--curriculum-fraction", type=float, default=.5)
    p.add_argument("--orientation-fraction", type=float, default=0.)
    p.add_argument("--structure-penalty", type=float, default=.5)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    manifest = {"method":"current ASV exact-boundary/replay", "analytical_or_grid_training_labels":False,
        "states":["x/R","y/R","relative heading"], "horizon":HORIZON,
        "architecture":{"hidden":512,"layers":3,"activation":"SIREN","w0":30},
        "optimizer":{"name":"Adam","lr":a.lr,"hold_lr":a.lr*a.hold_lr_scale},
        "sampling":{"boundary":.25,"replay":.25,"headon":.10,
            "orientation":a.orientation_fraction,"uniform":.40-a.orientation_fraction},
        "curriculum_fraction":a.curriculum_fraction,"structure_penalty":a.structure_penalty,"runs":[]}
    started = time.monotonic()
    for seed in a.seeds:
        torch.manual_seed(seed); gen = torch.Generator(device=a.device).manual_seed(seed + 1700)
        model = ExactBoundaryValue().to(a.device); opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        history=[]
        for step in range(1, a.steps+1):
            hold_step=max(1,round(a.curriculum_fraction*a.steps))
            if step == hold_step + 1:
                for group in opt.param_groups: group["lr"] = a.lr*a.hold_lr_scale
            h = horizon_at(step-1, a.steps, a.curriculum_fraction)
            z = training_states(a.batch, a.device, gen, a.orientation_fraction)
            t = -h * torch.rand(a.batch, device=a.device, generator=gen)
            opt.zero_grad(set_to_none=True)
            v, dt, grad = value_and_grads(model, z, t)
            correction = model.net(torch.cat((z, t[:,None]), 1)).squeeze(1)
            vi = balanced_residual(z, v, dt, grad, correction, -t).abs().mean()
            obstacle = tail_mean((v-terminal(z)).clamp_min(0))
            remaining = -t
            more = remaining + (h-remaining)*torch.rand(a.batch, device=a.device, generator=gen)
            v_more = model(torch.cat((z, -more[:,None]), 1)).squeeze(1)
            monotonic = tail_mean((v_more-v).clamp_min(0))
            loss = vi + a.structure_penalty*(obstacle+monotonic); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
            if step == 1 or step % 25 == 0:
                history.append({"step":step,"loss":float(loss.detach()),"vi":float(vi.detach()),
                    "obstacle_tail":float(obstacle.detach()),"monotonic_tail":float(monotonic.detach()),
                    "grad_norm":float(norm.detach()),"horizon":h,"lr":opt.param_groups[0]["lr"]})
            if step % a.checkpoint_every == 0 or step == a.steps:
                path=a.out/f"seed{seed}_step{step:06d}.pt"
                torch.save({"net":model.state_dict(),"seed":seed,"step":step,"history":history},path)
                print(json.dumps(history[-1]), flush=True)
        manifest["runs"].append({"seed":seed,"checkpoint":str(path.resolve()),"history":history})
    manifest["elapsed_seconds"]=time.monotonic()-started
    (a.out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__": main()
