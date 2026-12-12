"""Fast algebra checks for the five-state dynamics and exact value model."""
import torch
from kcs_nomoto import TBAR,explicit_game_hamiltonian,hamiltonian,terminal
from model import DeepReach5D


def main():
    torch.manual_seed(17);z=torch.empty(4096,5)
    lo=torch.tensor([-1.5,-2.5,-3.14159265,-1.,-1.]);hi=torch.tensor([4.,2.5,3.14159265,1.,1.])
    z=lo+(hi-lo)*torch.rand_like(z);grad=torch.randn_like(z)
    error=(hamiltonian(z,grad)-explicit_game_hamiltonian(z,grad)).abs().max()
    assert error<2e-6,error
    model=DeepReach5D();inp=torch.cat((z,torch.zeros(len(z),1)),1)
    boundary_error=(model(inp).squeeze(1)-terminal(z)).abs().max()
    assert boundary_error<1e-7,boundary_error
    assert abs(TBAR-1.4727106415)<1e-9
    print({"hamiltonian_max_error":float(error.detach()),
           "terminal_max_error":float(boundary_error.detach()),"Tbar":TBAR})


if __name__=="__main__":main()
