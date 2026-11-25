"""Exactly reflection-equivariant value parameterisation.

The port/starboard reflection acting on the 9D relative state is

    R: (x, y, psi, u_e, v_e, u_i, v_i, r_e, r_i)
    -> (x,-y,-psi, u_e,-v_e, u_i,-v_i,-r_e,-r_i)

With symmetric (no parity-breaking) damping the game is invariant under R, so
the true value satisfies V(Rz,t) = V(z,t) and the costate satisfies
lambda(Rz,t) = R lambda(z,t), i.e. the odd components are exactly
antisymmetric.

A plain SIREN has no reason to satisfy either.  Measured violation on trained
checkpoints is 1.5% for the position costates but 60-104% for the heading and
velocity costates -- and the pursuer yaw branch is decided by the velocity
block, so that noise lands directly on the control decision.

Symmetrising removes the antisymmetric error mode by construction at no
sampling cost:

    V_sym(z,t) = (V(z,t) + V(Rz,t)) / 2

This is exact to floating point, not a penalty.  It composes with the
ExactBoundaryValue wrapper without disturbing the terminal condition, because
terminal(z) = ||(x,y)|| - R_COLLIDE is itself R-invariant:

    V_sym = terminal(z) + t * (N(z,t) + N(Rz,t))/2

To train under it, construct the model as

    model = EquivariantValue(ExactBoundaryValue())

and change nothing else: the loss, sampler, and checkpoint format are
unaffected.

Cost is two forward passes per evaluation.  The halved average also halves the
effective output scale, so a model trained from scratch under this wrapper sees
the same gradient magnitudes as before only if the base net is free to double
its output -- which it is, since the last layer is unconstrained.
"""
import torch
import torch.nn as nn

# Sign of each state component under R; +1 even, -1 odd.
REFLECT_SIGNS = (1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0)


def reflect_state(z):
    """Apply R to a batch of 9D states."""
    s = torch.tensor(REFLECT_SIGNS, dtype=z.dtype, device=z.device)
    return z * s


def reflect_input(x):
    """Apply R to a batch of (z, t) inputs, leaving t untouched."""
    s = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
    s[:9] = torch.tensor(REFLECT_SIGNS, dtype=x.dtype, device=x.device)
    return x * s


class EquivariantValue(nn.Module):
    """Wrap any value model so that V(Rz,t) == V(z,t) exactly.

    The wrapped model is stored as a submodule, so state_dict round-trips and
    an existing trained checkpoint can be wrapped post hoc without retraining.
    """

    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, x):
        return 0.5 * (self.base(x) + self.base(reflect_input(x)))

    # The wrapper holds no parameters of its own, so delegate persistence to the
    # base net.  Checkpoints then stay byte-compatible with plain ones: an
    # existing checkpoint can be loaded with the usual load_model() and wrapped
    # afterwards, and a checkpoint trained under the wrapper can be read by any
    # script that does not know about it.

    @property
    def net(self):
        """Symmetrised raw correction, mirroring `ExactBoundaryValue.net`.

        `V_sym = ell(z) + t * N_sym(z,t)` with
        `N_sym(z,t) = (N(z,t) + N(Rz,t)) / 2`, so callers that need the bare
        correction -- the time-balanced residual does -- must get the
        symmetrised one, not the base net, or the two disagree about what the
        model is. Returned as a plain callable so it is not registered as a
        submodule and cannot duplicate parameters in the optimiser.
        """
        inner = self.base.net

        def _symmetrised_correction(x):
            return 0.5 * (inner(x) + inner(reflect_input(x)))

        return _symmetrised_correction

    def state_dict(self, *args, **kwargs):
        return self.base.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, *args, **kwargs):
        return self.base.load_state_dict(state_dict, *args, **kwargs)


def symmetry_report(net, z, t, atol=1e-6):
    """Measure how far a model is from exact R-equivariance.

    Returns max |V(Rz)-V(z)| and, per costate component, the mean normalised
    violation mean|lambda_i(Rz) - sign_i*lambda_i(z)| / mean|lambda_i(z)|.
    """
    from value_network import value_and_grads
    V, _, lam = value_and_grads(net, z, t)
    zr = reflect_state(z)
    Vr, _, lamr = value_and_grads(net, zr, t)
    V, lam, Vr, lamr = V.detach(), lam.detach(), Vr.detach(), lamr.detach()
    per = {}
    for i, s in enumerate(REFLECT_SIGNS):
        scale = lam[:, i].abs().mean()
        per[i] = float(((lamr[:, i] - s*lam[:, i]).abs().mean() /
                        (scale + 1e-30)).item())
    return dict(max_value_violation=float((Vr - V).abs().max()),
                mean_value_violation=float((Vr - V).abs().mean()),
                costate_violation=per,
                exact=bool((Vr - V).abs().max() < atol))
