#!/usr/bin/env python3
"""G2 helper, run in its own process (the DR1 NumPy model replaces `torch` in sys.modules, so the real 9D torch
source cannot be imported next to it). Reads x9 (B,9), P (B,K,2), E (B,K,2) thrusts and dt from an .npz, rolls
out with the frozen 9D source `pilot_core.step` in float64, and writes the capture-mode score min_k terminal(x_k)
and an in-box flag.  Usage: python g2_9d_side.py in.npz out.npz
"""
import sys
from pathlib import Path
import numpy as np
import torch
SRC = Path(__file__).resolve().parent.parent / 'madr_3s_20261108' / 'source'
sys.path.insert(0, str(SRC))
import pilot_core as PC                              # noqa: E402
from vessel_dynamics import terminal                 # noqa: E402
from config import STATE_LO, STATE_HI                # noqa: E402

d = np.load(sys.argv[1])
x = torch.tensor(d['x9'], dtype=torch.float64); P = torch.tensor(d['P'], dtype=torch.float64)
E = torch.tensor(d['E'], dtype=torch.float64); dt = float(d['dt'])
lo, hi = torch.tensor(STATE_LO, dtype=torch.float64), torch.tensor(STATE_HI, dtype=torch.float64)
ok = torch.ones(len(x), dtype=torch.bool); m = [terminal(x)]
for k in range(P.shape[1]):
    x = PC.step(x, P[:, k], E[:, k], torch.full((len(x), 1), dt, dtype=torch.float64))
    ok &= ((x >= lo - 1e-6) & (x <= hi + 1e-6)).all(1); m.append(terminal(x))
np.savez(sys.argv[2], J=torch.stack(m, 1).min(1).values.numpy(), ok=ok.numpy())
