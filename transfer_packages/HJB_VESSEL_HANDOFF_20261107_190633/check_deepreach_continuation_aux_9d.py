"""Verify contact protection, hidden-PDE gradients and control-loss regression."""
import copy
import json
from pathlib import Path
import torch
import train_overnight as physics
from deepreach_continuation_aux_9d import continuation_pde_loss,training_terms
from train_deepreach_uniform_9d import auxiliary_error,uniform_regime_vi_loss,uniform_states,value_and_grads
from train_deepreach_uniform_gated_9d import upper_tail_mean
from validate_deepreach_uniform_9d import load_checkpoint,terminal_slope


def main():
    torch.set_num_threads(4)
    a=torch.tensor([-.4,-.7,.2],requires_grad=True)
    ref=torch.tensor([-.1,0.,-.2],requires_grad=True)
    aux,mask=continuation_pde_loss(a,ref,.05)
    ga,gr=torch.autograd.grad(aux,(a,ref),allow_unused=True)
    assert torch.equal(mask,torch.tensor([True,False,True]))
    assert torch.allclose(ga,torch.tensor([-1/3,0,1/3])) and gr is None
    # max(-.4,-.1) hides the negative PDE residual, whereas the auxiliary
    # supplies the missing derivative. Contact a<0,b=0 remains valid.
    vi=torch.maximum(a,ref.detach()).abs().mean()
    gv=torch.autograd.grad(vi,a)[0]
    assert gv[0]==0 and gv[1]==0
    empty,_=continuation_pde_loss(a,torch.zeros_like(a),.05)
    assert empty==0 and torch.equal(torch.autograd.grad(empty,a)[0],torch.zeros_like(a))
    path=Path('outputs/hji_9d_deepreach_smooth_aux_1p5_recovery_seed0_20261016/run/seed0_01.5s_slope_structured_02500.pt')
    model,_=load_checkpoint(path,'cuda');other=copy.deepcopy(model)
    gen=torch.Generator(device='cuda').manual_seed(948151)
    z=uniform_states(2048,'cuda',gen);t=1.5*torch.rand(2048,device='cuda',generator=gen);t[-64:]=0
    tm=t+(1.5-t)*torch.rand(2048,device='cuda',generator=gen)
    new,*_=training_terms(model,z,t,tm,64)
    v,vt,p=value_and_grads(other,z,t)
    res=torch.maximum(vt-physics.game_hamiltonian(z,p),v-physics.terminal(z))
    vi=uniform_regime_vi_loss(res,z,.5,.25)
    obstacle=upper_tail_mean(auxiliary_error((v-physics.terminal(z)).clamp_min(0),.01),.05)
    more=other(torch.cat((z,tm[:,None]),1)).squeeze(1)
    mono=upper_tail_mean(auxiliary_error((more-v).clamp_min(0),.01),.05)
    slope=upper_tail_mean(auxiliary_error(vt[-64:]-terminal_slope(z[-64:]),.05),.05)
    old=vi+.1*(obstacle+mono)+.5*slope
    assert torch.equal(new,old)
    gn=torch.autograd.grad(new,list(model.parameters()))
    go=torch.autograd.grad(old,list(other.parameters()))
    err=max(float((a-b).abs().max()) for a,b in zip(gn,go))
    assert err==0
    print(json.dumps({'hidden_pde_gradient_restored':True,'reference_contact_penalty_zero':True,
                      'reference_mask_gradient_absent':True,'empty_mask_loss_gradient_zero':True,
                      'control_loss_bitwise_identical':True,'control_parameter_gradient_max_error':err},indent=2))


if __name__=='__main__':main()
