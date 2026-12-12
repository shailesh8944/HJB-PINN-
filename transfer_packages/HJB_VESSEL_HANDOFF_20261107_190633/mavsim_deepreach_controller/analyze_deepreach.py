#!/usr/bin/env python3
"""Analyse one logged two-vessel DeepReach rollout."""
import argparse,csv,json,math
from pathlib import Path
import matplotlib.pyplot as plt

NUMERIC=['sim_time_s','elapsed_s','policy_elapsed_s','remaining_s','p_x_m','p_y_m','p_yaw_rad',
 'e_x_m','e_y_m','e_yaw_rad','separation_m','X','Y','psi_rel','ue','ve','up','vp','re','rp','V',
 'p_port_N','p_stbd_N','e_port_N','e_stbd_N','p_port_rpm','p_stbd_rpm','e_port_rpm','e_stbd_rpm']

def load(path):
 rows=[]
 with path.open(newline='') as f:
  for r in csv.DictReader(f):
   for k in NUMERIC:r[k]=float(r[k])
   r['in_domain']=int(r['in_domain']);r['commands_enabled']=int(r['commands_enabled']);rows.append(r)
 return rows

def main():
 ap=argparse.ArgumentParser();ap.add_argument('csv',type=Path);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--checkpoint',default='unspecified')
 ap.add_argument('--checkpoint-status',default='unspecified')
 a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True);rows=load(a.csv)
 policy=[r for r in rows if r['phase'] in ('policy','extension')]
 if not policy:raise SystemExit('No policy-phase samples found')
 initial,final=policy[0],policy[-1]; minimum=min(policy,key=lambda r:r['separation_m'])
 range_rates=[(b['separation_m']-a0['separation_m'])/(b['sim_time_s']-a0['sim_time_s'])
              for a0,b in zip(policy,policy[1:]) if b['sim_time_s']>a0['sim_time_s']]
 pursuer_los=[]
 for a0,b in zip(policy,policy[1:]):
  dt=b['sim_time_s']-a0['sim_time_s']
  dx,dy=a0['e_x_m']-a0['p_x_m'],a0['e_y_m']-a0['p_y_m']; distance=math.hypot(dx,dy)
  if dt>0 and distance>1e-9:
   pvx=(b['p_x_m']-a0['p_x_m'])/dt; pvy=(b['p_y_m']-a0['p_y_m'])/dt
   pursuer_los.append((pvx*dx+pvy*dy)/distance)
 saturation=sum(1 for r in policy for k in ('p_port_rpm','p_stbd_rpm','e_port_rpm','e_stbd_rpm') if r[k]>=2127.9)
 m={'status':'captured' if minimum['separation_m']<=1 else 'not_captured',
  'source':str(a.csv),'policy_samples':len(policy),'policy_duration_s':final['policy_elapsed_s']-initial['policy_elapsed_s'],
  'initial_separation_m':initial['separation_m'],'minimum_separation_m':minimum['separation_m'],
  'minimum_separation_time_s':minimum['policy_elapsed_s'],'final_separation_m':final['separation_m'],
  'initial_value':initial['V'],'final_value':final['V'],
  'initial_mean_range_rate_mps':sum(range_rates[:max(1,min(5,len(range_rates)))])/max(1,min(5,len(range_rates))),
  'mean_range_rate_mps':sum(range_rates)/len(range_rates),
  'closing_interval_fraction':sum(x<0 for x in range_rates)/len(range_rates),
  'mean_pursuer_velocity_toward_evader_mps':sum(pursuer_los)/len(pursuer_los),
  'pursuer_toward_evader_interval_fraction':sum(x>0 for x in pursuer_los)/len(pursuer_los),
  'domain_exit_samples':sum(1 for r in policy if not r['in_domain']),
  'rpm_saturation_count':saturation,
  'receding_horizon_extension':any(r['phase']=='extension' for r in policy),
  'maximum_horizon_cycle':max(int(float(r.get('horizon_cycle',0))) for r in policy),
  'pursuit_guard_samples':sum(int(float(r.get('pursuit_guard_active',0))) for r in policy),
  'checkpoint':a.checkpoint,'checkpoint_status':a.checkpoint_status,
  'interpretation_limit':'MAVSim passive calibration plant does not exactly match trained step-34 dynamics'}
 (a.out/'metrics.json').write_text(json.dumps(m,indent=2))
 fig,ax=plt.subplots(figsize=(9,8));ax.plot([r['p_x_m'] for r in policy],[r['p_y_m'] for r in policy],label='pursuer');ax.plot([r['e_x_m'] for r in policy],[r['e_y_m'] for r in policy],label='evader');ax.scatter([initial['p_x_m'],initial['e_x_m']],[initial['p_y_m'],initial['e_y_m']],marker='o');ax.axis('equal');ax.grid(True,alpha=.3);ax.legend();ax.set_xlabel('X [m]');ax.set_ylabel('Y [m]');ax.set_title('DeepReach MAVSim rollout');fig.tight_layout();fig.savefig(a.out/'trajectories.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True);t=[r['policy_elapsed_s'] for r in policy]
 axes[0].plot(t,[r['separation_m'] for r in policy]);axes[0].axhline(1,color='r',ls='--',label='capture radius');axes[0].legend();axes[0].set_ylabel('Separation [m]')
 axes[1].plot(t,[r['V'] for r in policy]);axes[1].axhline(0,color='k',lw=1);axes[1].set_ylabel('V')
 for k,label,ls in [('p_port_rpm','P port','-'),('p_stbd_rpm','P stbd','--'),('e_port_rpm','E port','-'),('e_stbd_rpm','E stbd','--')]:axes[2].plot(t,[r[k] for r in policy],label=label,ls=ls)
 axes[2].set_ylabel('RPM');axes[2].set_xlabel('Policy time [s]');axes[2].legend(ncol=2)
 for ax in axes:ax.grid(True,alpha=.3)
 fig.tight_layout();fig.savefig(a.out/'timeseries.png',dpi=180);plt.close(fig)
 lines=['# DeepReach MAVSim rollout','',f'- Outcome: **{m["status"]}**',f'- Initial separation: {m["initial_separation_m"]:.3f} m',f'- Minimum separation: {m["minimum_separation_m"]:.3f} m at {m["minimum_separation_time_s"]:.2f} s',f'- Final separation: {m["final_separation_m"]:.3f} m',f'- Mean range rate: {m["mean_range_rate_mps"]:.3f} m/s; closing intervals: {100*m["closing_interval_fraction"]:.1f}%',f'- Pursuer velocity toward evader: {m["mean_pursuer_velocity_toward_evader_mps"]:.3f} m/s; toward-evader intervals: {100*m["pursuer_toward_evader_interval_fraction"]:.1f}%',f'- Initial/final value: {m["initial_value"]:.4f} / {m["final_value"]:.4f}',f'- Receding-horizon extension: {m["receding_horizon_extension"]}',f'- Pursuit-guard samples: {m["pursuit_guard_samples"]}',f'- Domain-exit samples: {m["domain_exit_samples"]}',f'- RPM saturation events: {m["rpm_saturation_count"]}','','This is a functional simulator rollout. Any receding-horizon extension or pursuit-guard intervention makes it a hybrid diagnostic rather than validation of the unmodified finite-horizon checkpoint. The calibrated passive MAVSim plant also does not exactly match the step-34 training dynamics.','','![Trajectories](trajectories.png)','','![Time series](timeseries.png)']
 (a.out/'REPORT.md').write_text('\n'.join(lines));print(a.out/'REPORT.md')

if __name__=='__main__':main()
