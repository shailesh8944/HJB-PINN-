from pathlib import Path
exec(Path(__file__).with_name('probe.py').read_text().split('cases=[]')[0])
counts=[]
for file in sorted((P/'runs/madr_full_002/madr_full_seed1').glob('dataset_stage4_update*.pt')):
 d=torch.load(file,map_location='cpu',weights_only=False);z=d['provenance']['starts'];heading=torch.atan2(z[:,2].sin(),z[:,2].cos()).abs()
 mask=(abs(z[:,0]-5)<=1)&(abs(z[:,1])<=.25)&(abs(heading-math.pi)<=math.radians(5))
 slow=z[:,3:].abs().max(1).values<=.1
 counts.append({'dataset':file.name,'starts':len(z),'near_headon_geometry':int(mask.sum()),'near_headon_and_near_rest':int((mask&slow).sum()),'rows':{k:len(v['states']) for k,v in d['data'].items()}})
(R/'target_coverage.json').write_text(json.dumps(counts,indent=2));print(counts,flush=True)
# Same dynamics and feedback; shorten the outcome window, not the policy query horizon.
source=Path(__file__).with_name('probe.py').read_text().split('cases=[]')[0]
results=[]
for horizon in [1.3,1.5,3.,5.]:
 exec(source.replace('round(15/dt)',f'round({horizon}/dt)'))
 cases=[dict(heading=h,duration=dur,a=[-.5,-math.sqrt(3)/2],label=label) for h in [178,180] for dur,label in [(0,'self'),(3,'turn_prefix')]]
 rows,_=run(cases,.025);results.append({'outcome_horizon':horizon,'rows':rows})
(R/'horizon_incentive.json').write_text(json.dumps(results,indent=2))
for r in results:print(r,flush=True)
