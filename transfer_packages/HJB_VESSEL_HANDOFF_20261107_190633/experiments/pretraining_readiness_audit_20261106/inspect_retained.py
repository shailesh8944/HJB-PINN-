"""Read-only checks of retained evidence; writes only beside this script."""
import ast, csv, hashlib, importlib.util, json, math, sys, tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'mavsim_deepreach_controller'))
from deepreach_policy import DeepReachPolicy, SIG0, SIG1, EPS_H, M11, M22, M23, DELTA

def save(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def num(row,k):
 try: return float(row[k])
 except (KeyError,ValueError,TypeError): return None

def inventory():
 files=sorted((ROOT/'COLLABORATION').rglob('*.md'))
 docs=[]
 for p in files:
  s=p.read_text(); docs.append(dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),headings=[l for l in s.splitlines() if l.startswith('#')]))
 save('collaboration_inventory.json',docs)
 manifests=[]
 for p in sorted((ROOT/'Deep reachability/output/nocoriolis_recheck').glob('*/manifest.json')):
  d=json.loads(p.read_text()); rows=[]
  for run in d.get('runs',[]):
   st=run.get('stages',[])
   if st:
    last=st[-1]; rows.append(dict(seed=run.get('seed'),stage=last.get('stage'),horizon=last.get('horizon'),passed=last.get('passed'),failed=[k for k,v in last.get('checks',{}).items() if not v.get('pass')]))
  manifests.append(dict(path=str(p.relative_to(ROOT)),settings=d.get('settings'),status=d.get('status'),final=rows))
 save('step34_lineage.json',manifests)
 return len(docs),len(manifests)

def journal():
 results=[]
 for p in sorted((ROOT/'mavsim_deepreach_controller/journal_results').rglob('raw_controller_log.csv')):
  with p.open() as f:
   reader=csv.DictReader(f); fields=reader.fieldnames or []; rows=list(reader)
  active=[r for r in rows if r.get('phase') in ('policy','extension') and r.get('commands_enabled','1') in ('1','1.0','True','true')]
  meta={}
  if (p.parent/'run_meta.json').exists(): meta=json.loads((p.parent/'run_meta.json').read_text())
  rec=dict(path=str(p.relative_to(ROOT)),rows=len(rows),active_rows=len(active),label=meta.get('label'),scenario=meta.get('scenario_id'),plant=meta.get('plant'),model=meta.get('model'))
  flags=[k for k in fields if k.endswith('_active')]
  rec['assistance_activated']={k:sum((num(r,k) or 0)>0 for r in active) for k in flags}
  rec['assistance_status']='activated' if any(rec['assistance_activated'].values()) else 'no_activation_logged_configuration_must_be_checked'
  if active:
   rec['initial_state']={k:num(active[0],k) for k in ('X','Y','psi_rel','ue','ve','up','vp','re','rp')}
   rec['initial_value']=num(active[0],'V'); rec['min_sep']=min(num(r,'separation_m') for r in active)
   rec['domain_exit_rows']=sum(num(r,'in_domain')==0 for r in active)
   for timekey in ['sim_time_s','wall_s']:
    ts=[num(r,timekey) for r in active]; ds=[b-a for a,b in zip(ts,ts[1:]) if a is not None and b is not None and b>a]
    if ds:rec[timekey+'_median_dt']=float(np.median(ds));rec[timekey+'_max_dt']=max(ds)
   for player in ['p','e']:
    ys=[num(r,f'raw_{player}_tau_r_Nm') for r in active]; ys=[y for y in ys if y is not None]
    if ys: rec[player+'_yaw']=dict(mean_abs=float(np.mean(np.abs(ys))),weak_fraction=float(np.mean(np.abs(ys)<.1)),sign_switches=sum(a*b<0 for a,b in zip(ys,ys[1:])))
  results.append(rec)
 save('journal_inventory.json',results)
 return results

def probes():
 paths=sorted((ROOT/'mavsim_deepreach_controller').glob('model_ens_*.npz'))
 policy=DeepReachPolicy(','.join(map(str,paths)),symmetrise=True)
 out=[]
 for speed in [0.,.8]:
  for heading in [180.,179.,181.,135.,-145.]:
   z=np.array([4.,0.,math.radians(heading),speed,0.,speed,0.,0.,0.])
   q=policy.command(z,15.);g=q['gradient']; row=dict(speed=speed,heading=heading,value=q['value'],p_yaw=float(q['pursuer_tau'][1]),e_yaw=float(q['evader_tau'][1]))
   for player,iu,iv,ir in [('p',5,6,8),('e',3,4,7)]:
    c0=g[iu]/M11;c1=(M22*g[ir]-M23*g[iv])/DELTA;s=SIG0*c0*c0+SIG1*c1*c1
    row[player+'_regularization_ratio']=float(math.sqrt(s/(s+EPS_H)))
   out.append(row)
 save('ensemble_anchor_probes.json',out)
 # Replay selected retained ensembles to distinguish actual raw output from applied assistance.
 replay=[]
 for name in ['20261105_150233_symmetrised','20261105_172002_symmetrised','20261105_194330_symmetrised','20261105_224515_symmetrised','20261105_225801_symmetrised','20261105_230237_symmetrised']:
  p=ROOT/'mavsim_deepreach_controller/journal_results/scenarios_20261102'/name/'raw_controller_log.csv'
  rows=list(csv.DictReader(p.open())); rr=[]
  for r in rows:
   if r.get('phase')!='policy':continue
   z=np.array([float(r[k]) for k in ['X','Y','psi_rel','ue','ve','up','vp','re','rp']]); q=policy.command(z,float(r['remaining_s']))
   rr.append(dict(elapsed=num(r,'policy_elapsed_s'),remaining=num(r,'remaining_s'),sep=num(r,'separation_m'),p_yaw_raw=num(r,'raw_p_tau_r_Nm'),e_yaw_raw=num(r,'raw_e_tau_r_Nm'),p_yaw_applied=num(r,'applied_p_tau_r_Nm'),e_yaw_applied=num(r,'applied_e_tau_r_Nm'),re=num(r,'re'),rp=num(r,'rp'),value_error=q['value']-float(r['V']),p_replay_error=float(q['pursuer_tau'][1])-float(r['raw_p_tau_r_Nm']),e_replay_error=float(q['evader_tau'][1])-float(r['raw_e_tau_r_Nm'])))
  replay.append(dict(run=name,rows=rr,max_value_error=max(abs(r['value_error']) for r in rr),max_p_yaw_error=max(abs(r['p_replay_error']) for r in rr),max_e_yaw_error=max(abs(r['e_replay_error']) for r in rr)))
 save('selected_raw_replay.json',replay)
 return out,replay

def source_checks():
 p=ROOT/'experiments/deepreach_frozen_scratch_20261106/source/train_frozen.py'; src=p.read_text(); tree=ast.parse(src)
 ladder=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ladder_horizon'); ns={};exec(compile(ast.Module(body=[ladder],type_ignores=[]),str(p),'exec'),ns)
 schedule=[]
 for step in range(1,150001):
  h=ns['ladder_horizon'](step-1,150000,15,.8,.5)
  if not schedule or schedule[-1]['horizon']!=h:schedule.append(dict(start_step=step,horizon=h))
 # Isolated reproduction of the exact pretraining checkpoint block, no torch needed.
 block=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and getattr(n,'lineno',0)==805)
 ns={'_REF':{'best':None},'rm':None,'pstep':2500}
 try:exec(compile(ast.Module(body=[block],type_ignores=[]),str(p),'exec'),ns);error=None
 except Exception as e:error=f'{type(e).__name__}: {e}'
 lr_assignments=[n.lineno for n in ast.walk(tree) if isinstance(n,ast.Assign) and any('_LR_DROPPED' in ast.unparse(t) for t in n.targets)]
 # Gate robustness tests in temporary data directory, without touching experiment inputs.
 spec=importlib.util.spec_from_file_location('audit_preflight',ROOT/'experiments/deepreach_frozen_scratch_20261106/preflight.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 cfg=json.loads((m.ROOT/'experiment.json').read_text());gate=cfg['teacher_gate'];gate_tests={}
 with tempfile.TemporaryDirectory() as td:
  m.ROOT=Path(td);(m.ROOT/'data').mkdir()
  for name,states,horizons,values,metric in [('empty',np.zeros((0,9)),np.array([15.]),np.zeros((0,1)),0.),('only_15s',np.zeros((1,9)),np.array([15.]),np.zeros((1,1)),0.),('nan_metrics',np.zeros((1,9)),np.array([15.]),np.zeros((1,1)),float('nan'))]:
   path=m.ROOT/gate['dataset'];np.savez(path,states=states,horizons=horizons,values=values)
   record={k:True for k in ['finite','domain_contained','multistart_agreement','reflection_pass','dt_refinement_pass','independent_best_responses']}
   record.update({k:metric for k in ['max_exploitability','max_reflection_value_error','max_reflection_costate_error','max_dt_value_error_m']});record['dataset_sha256']=m.sha256(path)
   (m.ROOT/gate['verification']).write_text(json.dumps(record));gate_tests[name]=m.check_teacher(cfg)
 save('fresh_source_checks.json',dict(pretraining_error_without_reference=error,lr_flag_assignment_lines=lr_assignments,ladder=schedule,gate_adversarial_inputs=gate_tests,notes='AST execution reproduces extracted code only. Full PyTorch training was not run. Synthetic evidence assertions are for rejection tests, not scientific verification.'))
 return error,gate_tests

if __name__=='__main__':
 docs,manifests=inventory();j=journal();p,r=probes();err,g=source_checks()
 print(json.dumps(dict(collaboration_documents=docs,step34_manifests=manifests,journal_csvs=len(j),active_journals=sum(bool(x['active_rows']) for x in j),pretrain_error=err,gate_checks=g,anchor_probes=p,replay=[{k:v for k,v in x.items() if k!='rows'} for x in r]),indent=2))
