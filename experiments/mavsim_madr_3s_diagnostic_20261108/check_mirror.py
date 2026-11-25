import csv,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
pairs=[('178_182','case2_5m_178deg.csv','case3_5m_182deg.csv'),('161_199','case6_5m_161deg.csv','case7_5m_199deg.csv')]
out={}
for label,p1,p2 in pairs:
 def read(p):
  r=[x for x in csv.DictReader((R/p).open()) if x['phase'] in ('policy','extension')]
  return {k:np.array([float(x[k]) for x in r]) for k in r[0] if k not in ['phase'] and all(x[k] not in ['nan',''] for x in r)}
 a,b=read(p1),read(p2);t=np.arange(.5,min(a['policy_elapsed_s'][-1],b['policy_elapsed_s'][-1]),.5)
 def gap(k,sign=1):return np.interp(t,a['policy_elapsed_s'],a[k])-sign*np.interp(t,b['policy_elapsed_s'],b[k])
 out[label]={'n_common_times':len(t),'mean_abs_sep_gap_m':float(np.mean(abs(gap('separation_m')))),'max_abs_sep_gap_m':float(np.max(abs(gap('separation_m')))),'mean_abs_x_gap_m':float(np.mean(abs(gap('X')))),'mean_abs_y_mirror_gap_m':float(np.mean(abs(gap('Y',-1)))),'mean_abs_p_yaw_torque_mirror_gap_Nm':float(np.mean(abs(gap('raw_p_tau_r_Nm',-1)))),'mean_abs_e_yaw_torque_mirror_gap_Nm':float(np.mean(abs(gap('raw_e_tau_r_Nm',-1)))),'max_abs_p_yaw_torque_mirror_gap_Nm':float(np.max(abs(gap('raw_p_tau_r_Nm',-1)))),'max_abs_e_yaw_torque_mirror_gap_Nm':float(np.max(abs(gap('raw_e_tau_r_Nm',-1)))),'callback_hz':[float((len(x['wall_s'])-1)/(x['wall_s'][-1]-x['wall_s'][0])) for x in [a,b]]}
print(json.dumps(out,indent=2));(R/'mirror_quantification.json').write_text(json.dumps(out,indent=2))
