"""Paper-faithful DeepReach exact-value SIREN for the five-state game."""
import math
import torch
from torch import nn

from kcs_nomoto import STATE_HI, STATE_LO, terminal


class Sine(nn.Module):
    def __init__(self, w0=30.0):
        super().__init__(); self.w0=w0
    def forward(self,x): return torch.sin(self.w0*x)


class DeepReach5D(nn.Module):
    """Input state=(x,y,psi,q_e,q_p), plus positive horizon tau."""
    def __init__(self, hidden=512, extra_hidden=3, value_scale=25.0):
        super().__init__(); self.value_scale=value_scale
        lo,hi=torch.tensor(STATE_LO),torch.tensor(STATE_HI)
        self.register_buffer("state_mid",(lo+hi)/2)
        self.register_buffer("state_half",(hi-lo)/2)
        modules=[nn.Linear(6,hidden),Sine()]
        for _ in range(extra_hidden): modules += [nn.Linear(hidden,hidden),Sine()]
        modules += [nn.Linear(hidden,1)]
        self.net=nn.Sequential(*modules)
        with torch.no_grad():
            linear=[m for m in self.net if isinstance(m,nn.Linear)]
            linear[0].weight.uniform_(-1/6,1/6)
            for layer in linear[1:]:
                b=math.sqrt(6/layer.weight.shape[1])/30
                layer.weight.uniform_(-b,b)

    def forward(self,x):
        state,tau=x[:,:5],x[:,5:6]
        normalized=(state-self.state_mid)/self.state_half
        raw=self.net(torch.cat((tau,normalized),1))
        return terminal(state)[:,None]+self.value_scale*tau*raw


def value_and_grads(model,z,tau):
    inp=torch.cat((z,tau[:,None]),1).requires_grad_(True)
    value=model(inp).squeeze(1)
    derivative=torch.autograd.grad(value.sum(),inp,create_graph=True)[0]
    return value,derivative[:,5],derivative[:,:5]
