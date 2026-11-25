"""The current ASV SIREN and exact-terminal parameterization, dimension adapted."""
import math
import torch
from torch import nn

from asv_problem import HORIZON, STATE_HI, STATE_LO, terminal
from asv_problem import REFERENCE_STATE_HI, REFERENCE_STATE_LO


class Sine(nn.Module):
    def __init__(self, w0=1.0):
        super().__init__(); self.w0 = w0
    def forward(self, x):
        return torch.sin(self.w0 * x)


class SIREN(nn.Module):
    def __init__(self, hidden=512, layers=3, w0=30.0):
        super().__init__()
        lo, hi = STATE_LO + [-HORIZON], STATE_HI + [0.0]
        self.register_buffer("lo", torch.tensor(lo))
        self.register_buffer("hi", torch.tensor(hi))
        din = 5  # x, y, cos(theta), sin(theta), t
        modules = [nn.Linear(din, hidden), Sine(w0)]
        for _ in range(layers - 1):
            modules += [nn.Linear(hidden, hidden), Sine(w0)]
        modules += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*modules)
        with torch.no_grad():
            linear = [m for m in self.net if isinstance(m, nn.Linear)]
            linear[0].weight.uniform_(-1.0 / din, 1.0 / din)
            for layer in linear[1:]:
                bound = math.sqrt(6.0 / layer.weight.shape[1]) / w0
                layer.weight.uniform_(-bound, bound)

    def features(self, x):
        scaled = 2.0 * (x - self.lo) / (self.hi - self.lo) - 1.0
        return torch.cat((scaled[:, :2], x[:, 2:3].cos(), x[:, 2:3].sin(), scaled[:, 3:4]), 1)

    def forward(self, x):
        return self.net(self.features(x))


class ExactBoundaryValue(nn.Module):
    """V(z,t)=ell(z)+t*N(z,t), with terminal time t=0."""
    def __init__(self, hidden=512, layers=3):
        super().__init__(); self.net = SIREN(hidden, layers)
        with torch.no_grad():
            self.net.net[-1].weight.zero_(); self.net.net[-1].bias.zero_()

    def forward(self, x):
        return terminal(x[:, :3])[:, None] + x[:, 3:4] * self.net(x)


def value_and_grads(model, z, t):
    inp = torch.cat((z, t[:, None]), 1).requires_grad_(True)
    value = model(inp).squeeze(1)
    grad = torch.autograd.grad(value.sum(), inp, create_graph=True)[0]
    return value, grad[:, 3], grad[:, :3]


class DeepReachReferenceValue(nn.Module):
    """Paper Air3D exact model: raw coordinates and four sine hidden layers."""
    def __init__(self, hidden=512, extra_hidden=3, value_scale=25.0):
        super().__init__()
        self.value_scale = value_scale
        lo, hi = torch.tensor(REFERENCE_STATE_LO), torch.tensor(REFERENCE_STATE_HI)
        self.register_buffer("state_mid", (lo + hi) / 2)
        self.register_buffer("state_half", (hi - lo) / 2)
        modules = [nn.Linear(4, hidden), Sine(30.0)]
        for _ in range(extra_hidden):
            modules += [nn.Linear(hidden, hidden), Sine(30.0)]
        modules += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*modules)
        with torch.no_grad():
            linear = [m for m in self.net if isinstance(m, nn.Linear)]
            linear[0].weight.uniform_(-1.0/4, 1.0/4)
            for layer in linear[1:]:
                bound = math.sqrt(6.0/layer.weight.shape[1]) / 30.0
                layer.weight.uniform_(-bound, bound)

    def correction(self, x):
        """Learnable correction N(z,tau) scaled by value_scale; V = ell + tau*correction."""
        state, tau = x[:, :3], x[:, 3:4]
        normalized_state = (state - self.state_mid) / self.state_half
        return (self.value_scale * self.net(torch.cat((tau, normalized_state), 1))).squeeze(1)

    def forward(self, x):
        """x=(normalized x, normalized y, theta, positive normalized horizon)."""
        state, tau = x[:, :3], x[:, 3:4]
        normalized_state = (state - self.state_mid) / self.state_half
        raw = self.net(torch.cat((tau, normalized_state), 1))
        return terminal(state)[:, None] + self.value_scale * tau * raw
