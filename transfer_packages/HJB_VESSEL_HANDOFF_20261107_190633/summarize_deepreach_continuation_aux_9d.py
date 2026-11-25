"""Read-only, paired held-out diagnosis of a completed auxiliary trial."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import train_overnight as ph
from deepreach_continuation_aux_9d import reference_gap,branch_summary
from train_deepreach_uniform_9d import uniform_states,value_and_grads
from validate_deepreach_uniform_9d import load_checkpoint


def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    out=args.run.parent/'comparison.json'
    if out.exists(): parser.error('comparison already preserved')
    manifest=json.loads((args.run/'manifest.json').read_text())
    assert manifest['status']=='completed_no_promotion'
    torch.set_num_threads(4)
    g=torch.Generator(device='cuda').manual_seed(948301)
    z=uniform_states(65536,'cuda',g);t=1.5*torch.rand(len(z),device='cuda',generator=g)
    reference,_=load_checkpoint(Path(manifest['source']),'cuda')
    rg=reference_gap(reference,z,t)
    result={'source':manifest['source'],'updates_per_arm':manifest['updates_per_arm'],
            'aux_weight':manifest['aux_weight'],'uniform_diagnostic_seed':948301,'points':len(z),
            'matched_final_rng':len({x['final_rng_sha256'] for x in manifest['arms'].values()})==1,
            'initial_validation':manifest['initial_validation'],'arms':{}}
    paired_vi={}
    for arm in ('control','continuation_aux'):
        cp=args.run/arm/f"step{manifest['updates_per_arm']:05d}.pt"
        model,saved=load_checkpoint(cp,'cuda');parts=[]
        for zz,tt in zip(z.split(512),t.split(512)):
            v,vt,p=value_and_grads(model,zz,tt)
            parts.append(torch.stack([vt-ph.game_hamiltonian(zz,p),v-ph.terminal(zz)],1).detach())
        data=torch.cat(parts);vi=torch.maximum(data[:,0],data[:,1]).abs()
        paired_vi[arm]=vi.detach().cpu().double()
        slow=(z[:,7].abs()<.25)&(z[:,8].abs()<.25)
        summary=branch_summary(data[:,0],data[:,1],rg<-.05)
        summary['time_bins']={f'{i*.3:.1f}-{(i+1)*.3:.1f}':float(vi[(t>=i*.3)&(t<(i+1)*.3)].mean()) for i in range(5)}
        summary['yaw_groups']={name:{'n':int(mask.sum()),'vi_l1':float(vi[mask].mean()),
                           'share_of_uniform_error':float(vi[mask].sum()/vi.sum())}
                               for name,mask in [('slow',slow),('other',~slow)]}
        final=[r for r in manifest['arms'][arm]['checkpoints'] if r['step']==manifest['updates_per_arm']]
        row={'checkpoint':str(cp.resolve()),'final_validation':final,
             'all_four_endpoints_pass':all(r['passed'] for r in final) and len(final)==4,
             'paired_uniform_branch_diagnosis':summary,
             'any_intermediate_original_pass':[r['step'] for r in manifest['arms'][arm]['checkpoints'] if r['validation_seed']==81091 and r['passed']]}
        if arm=='control':
            historical=Path(manifest['source']).with_name('seed0_01.5s_slope_structured_03000.pt')
            old=torch.load(historical,map_location='cpu',weights_only=False)
            row['historical_control_replay_max_state_difference']=max(float((v.cpu()-old['net'][k]).abs().max()) for k,v in saved['net'].items())
        result['arms'][arm]=row
        del model,saved
    difference=paired_vi['continuation_aux']-paired_vi['control']
    result['paired_uniform_vi_difference']={
        'candidate_minus_control_mean':float(difference.mean()),
        'standard_error_of_paired_mean':float(difference.std()/len(difference)**.5),
        'note':'Uniform diagnostic points with fixed trained models; sampling uncertainty only, not uncertainty across training seeds.'}
    result['promotion']=False
    out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
