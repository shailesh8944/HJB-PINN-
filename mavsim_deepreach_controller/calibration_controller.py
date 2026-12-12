#!/usr/bin/env python3
"""Deterministic mirrored open-loop calibration for two MAVSim ASVs."""
import csv
import os
import time
from pathlib import Path

from base_controller import BaseController


# (name, duration_s, port_rpm, starboard_rpm). Vessel 2 mirrors turn phases.
PHASES = [
    ('settle', 5, 0, 0),
    ('straight_600', 15, 600, 600), ('coast_1', 10, 0, 0),
    ('straight_1000', 15, 1000, 1000), ('coast_2', 10, 0, 0),
    ('straight_1500', 15, 1500, 1500), ('coast_3', 12, 0, 0),
    ('port_only_900', 15, 900, 0), ('coast_4', 12, 0, 0),
    ('starboard_only_900', 15, 0, 900), ('coast_5', 12, 0, 0),
    ('differential_port_high', 15, 1200, 600), ('coast_6', 12, 0, 0),
    ('differential_starboard_high', 15, 600, 1200), ('final_coast', 15, 0, 0),
]


class CalibrationController(BaseController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.enabled=os.getenv('CALIBRATION_ENABLE_COMMANDS','0')=='1'
        self.t0=None
        out=Path(os.getenv('DEEPREACH_LOG_DIR','/tmp/deepreach_logs')); out.mkdir(parents=True,exist_ok=True)
        self.path=out/f'calibration_{int(time.time())}.csv'
        self.fp=open(self.path,'w',newline='',buffering=1); self.csv=csv.writer(self.fp)
        self.csv.writerow(['sim_time_s','elapsed_s','vessel','phase','phase_elapsed_s',
          'x_m','y_m','yaw_rad','u_mps','v_mps','r_radps','port_rpm','starboard_rpm','commands_enabled'])

    def _phase(self, elapsed):
        start=0.0
        for name,duration,port,starboard in PHASES:
            if elapsed < start+duration:
                return name,elapsed-start,port,starboard
            start += duration
        return 'complete',elapsed-start,0,0

    def _thrusters(self,vessel,port,starboard):
        names=self.get_thruster_names(vessel); by_id={int(n.rsplit('_',1)[-1]):n for n in names}
        if 1 not in by_id or 2 not in by_id: return {n:0.0 for n in names}
        return {by_id[1]:float(starboard),by_id[2]:float(port)}

    def control_loop(self,vessel_states):
        if not vessel_states: return {}
        now=max(float(getattr(s,'timestamp',0.0) or 0.0) for s in vessel_states.values())
        if self.t0 is None:self.t0=now
        elapsed=max(0.0,now-self.t0); name,phase_t,port,starboard=self._phase(elapsed)
        result={}
        for vessel,state in sorted(vessel_states.items()):
            # Mirrored turning inputs expose port/starboard or model asymmetry.
            p,s=(starboard,port) if vessel=='sookshma_02' and port!=starboard else (port,starboard)
            if not self.enabled:p=s=0
            self.csv.writerow([now,elapsed,vessel,name,phase_t,float(state.position.x),float(state.position.y),
              float(state.euler_angles.z),float(state.linear_velocity.x),float(state.linear_velocity.y),
              float(state.angular_velocity.z),p,s,int(self.enabled)])
            result[vessel]=self._thrusters(vessel,p,s)
        return result

    def __del__(self):
        try:self.fp.close()
        except Exception:pass
