# Isolated 9D ASV ExactBC experiment

Remote repository: `/mnt/newvolume/HJB-PINN1`.

The new `exactbc_asv_experiment.py` imports the existing coupled ASV physics and
ellipse-control Hamiltonian from `train_overnight.py`. It does not change the
physical game, existing trainers, validation thresholds, or saved checkpoints.

The ExactBC paper (https://arxiv.org/html/2404.00814v3, Sec. IV-B) pretrains the
network correction at terminal time toward zero. This is separate from learning
the terminal slope implied by the HJI. The original uniform 9D baseline had no
correction-output pretraining. The new experiment implements this pretraining
followed by uniform state/time curriculum and the HJI-VI L1 residual alone.
The local extensions involving slope and worst-tail structural penalties are
excluded from this isolated comparison.

Representation: `V=ell+tau*O`, with `O=25*N(tau/20,features)` by default.
The configurable scale/time normalization are inherited experimental choices;
this is an ASV adaptation rather than an exact reproduction of a paper case.
Three sine hidden layers, width 512, Adam 2e-5, and 65,000 points are defaults.
The pretraining and curriculum budgets are configurable, not validated ASV budgets.
`--heading raw` uses normalized psi; `--heading periodic` replaces it with
cos(psi), sin(psi). Both retain nine physical states. This heading change is an
explicit architectural ablation rather than a claim made by the ExactBC paper.

Regression checks cover terminal values/gradients, periodic values/gradients,
finite HJI backpropagation, and learning-rate override on optimizer restoration.
Checkpoint audits use `weights_only=True`. The experiment starts from scratch;
it deliberately does not transfer a raw-heading checkpoint into a different
input architecture. Its checkpoint schema requires this experiment's model,
not the existing baseline checkpoint loader.

Two 500-update, width-64 GPU smoke runs at 0.5 s completed. Both failed the
accuracy gates. These runs validate execution only and provide no evidence
that periodic features improve reachability accuracy. Pretraining loss fell
from 1.8001 to 0.1525 (periodic) and 3.0433 to 0.1442 (raw).
The old 2.5 s checkpoint actually saved Adam lr=3e-7, matching its configuration.
The old optimizer restoration issue therefore did not explain that run's failure.

A matched full comparison can be run separately, for example:

```bash
cd /mnt/newvolume/HJB-PINN1
.kcs-verification-venv/bin/python exactbc_asv_experiment.py --out outputs/exactbc_raw_2p5_seed0 --heading raw
.kcs-verification-venv/bin/python exactbc_asv_experiment.py --out outputs/exactbc_periodic_2p5_seed0 --heading periodic
```

Each run refuses to reuse an existing output directory, saves both phases, and
writes held-out validation metrics. Neither smoke result is an accepted safety
model. Stronger assessment requires independent random seeds and controller
rollouts, not only the current fixed-seed validation gates.
