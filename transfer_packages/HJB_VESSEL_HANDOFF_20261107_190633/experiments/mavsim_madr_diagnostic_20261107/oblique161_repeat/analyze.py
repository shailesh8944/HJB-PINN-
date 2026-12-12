from pathlib import Path
import csv,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
src=Path('/mnt/newvolume/HJB-PINN1/mavsim_deepreach_controller/logs/controller_1794045038.csv')
shutil.copy2(src,p/'oblique.csv')
r=list(csv.DictReader(src.open()));r=[x for x in r if x['phase'] in ('policy','extension')]
a=lambda k:np.array([float(x[k]) for x in r])
t=a('policy_elapsed_s');d=a('separation_m');capt=np.flatnonzero(d<=1)
summary={'samples':len(r),'first_policy_time_s':float(t[0]),'last_policy_time_s':float(t[-1]),'initial_separation_m':float(d[0]),'minimum_sampled_separation_m':float(d.min()),'minimum_time_s':float(t[d.argmin()]),'final_active_separation_m':float(d[-1]),'first_sampled_capture_s':float(t[capt[0]]) if len(capt) else None,'domain_exit_samples':int((a('in_domain')==0).sum()),'effective_calls_per_wall_second':float((len(r)-1)/(a('wall_s')[-1]-a('wall_s')[0])),'median_policy_ms':float(np.median(a('policy_ms'))),'max_sim_update_gap_s':float(np.diff(a('sim_time_s')).max()),'query_horizons_s':list(np.unique(a('remaining_s'))),'initial_value':float(a('V')[0]),'max_abs_pursuer_yaw_torque_before_capture_Nm':float(abs(a('raw_p_tau_r_Nm')[:capt[0]+1]).max()) if len(capt) else None,'max_abs_evader_yaw_torque_before_capture_Nm':float(abs(a('raw_e_tau_r_Nm')[:capt[0]+1]).max()) if len(capt) else None}
(p/'metrics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
fig,ax=plt.subplots(3,1,figsize=(9,9))
ax[0].plot(a('p_x_m'),a('p_y_m'),label='Pursuer');ax[0].plot(a('e_x_m'),a('e_y_m'),label='Evader');ax[0].set(xlabel='x (m)',ylabel='y (m)',title='MAVSIM: 4 m oblique (161 degrees), seed 1, rolling 1.3 s lookahead');ax[0].axis('equal');ax[0].legend()
ax[1].plot(t,d);ax[1].axhline(1,color='red',linestyle='--',label='Capture radius');ax[1].set(ylabel='Separation (m)');ax[1].legend()
ax[2].plot(t,a('raw_p_tau_r_Nm'),label='Pursuer');ax[2].plot(t,a('raw_e_tau_r_Nm'),label='Evader');ax[2].set(xlabel='Policy elapsed time (s)',ylabel='Yaw torque (Nm)');ax[2].legend()
for x in ax:x.grid(alpha=.3)
fig.tight_layout();fig.savefig(p/'oblique.png',dpi=150)
