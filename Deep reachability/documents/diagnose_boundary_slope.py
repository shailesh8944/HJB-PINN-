"""Read-only diagnostic: within the tau<=tau0=.1 window where
time_balanced_vi_residual switches the obstacle branch to the exact
correction N=(ell-V)/tau, is N actually winning min(A, N) -- and thus
actually supervising the initial slope -- for the 16 hand-picked
encounter_states (the states the failing checks are measured on), or is
it being starved by the unbounded HJI branch A even inside that window?

Loads existing checkpoints; trains nothing.
"""
import torch

from controlled_tests import load_model
from exact_boundary_tests import encounter_states, sample
from value_network import value_and_grads
from vessel_dynamics import game_hamiltonian, terminal

device = "cpu"
torch.set_num_threads(4)

CKPTS = [
    ("step19_3s_floorfix (healthy, 2->3)", "output/nocoriolis_recheck/step19_3s_floorfix/seed0_exact_boundary/joint_30000.pt"),
    ("step23_4s_taufix (failing, 3->4)", "output/nocoriolis_recheck/step23_4s_taufix/seed0_exact_boundary/joint_30000.pt"),
]

TAU0 = .1
taus = torch.tensor([.001, .01, .03, .05, .08, .1])

for label, path in CKPTS:
    model, ck = load_model(path, device)
    print(f"\n=== {label} | horizon={ck['horizon']:.2f} ===")

    # (1) the 16 hand-picked encounter states, at each small tau
    encounter, labels = encounter_states(device)
    print(f"  -- encounter_states (n=16), per-tau breakdown --")
    print(f"  {'tau':>6} | {'mean A':>9} | {'mean N':>9} | {'N wins %':>8} | {'max|A-N| when A wins':>20}")
    for tau in taus:
        t = -tau.expand(len(encounter))
        v, dt, grad = value_and_grads(model, encounter, t)
        with torch.no_grad():
            H = game_hamiltonian(encounter, grad)
            A = dt + H
            N = model.net(torch.cat([encounter, t[:, None]], 1)).squeeze(1)
            picks_N = N < A
            print(f"  {float(tau):6.3f} | {A.mean().item():9.4f} | {N.mean().item():9.4f} | "
                  f"{100*picks_N.float().mean().item():7.2f}% | "
                  f"{(A-N)[~picks_N].abs().max().item() if (~picks_N).any() else float('nan'):20.4f}")

    # (2) same breakdown but on a broad uniform sample, for contrast
    gen = torch.Generator(device=device).manual_seed(555)
    z = sample(20000, device, gen)
    print(f"  -- uniform domain sample (n=20000), per-tau breakdown --")
    print(f"  {'tau':>6} | {'mean|A|':>9} | {'mean|N|':>9} | {'N wins %':>8}")
    for tau in taus:
        t = -tau.expand(len(z))
        v, dt, grad = value_and_grads(model, z, t)
        with torch.no_grad():
            H = game_hamiltonian(z, grad)
            A = dt + H
            N = model.net(torch.cat([z, t[:, None]], 1)).squeeze(1)
            picks_N = N < A
            print(f"  {float(tau):6.3f} | {A.abs().mean().item():9.4f} | {N.abs().mean().item():9.4f} | "
                  f"{100*picks_N.float().mean().item():7.2f}%")

    # (3) per-encounter-state label, at tau=.05, to see which geometries are worst
    t = -.05 * torch.ones(len(encounter))
    v, dt, grad = value_and_grads(model, encounter, t)
    with torch.no_grad():
        H = game_hamiltonian(encounter, grad)
        A = dt + H
        N = model.net(torch.cat([encounter, t[:, None]], 1)).squeeze(1)
        picks_N = N < A
    print(f"  -- per-state at tau=.05 --")
    for lab, a, n, pn in zip(labels, A.tolist(), N.tolist(), picks_N.tolist()):
        print(f"    {lab:28s} A={a:8.4f}  N={n:8.4f}  picked={'N' if pn else 'A'}")
