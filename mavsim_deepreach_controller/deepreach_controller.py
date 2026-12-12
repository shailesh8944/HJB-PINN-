#!/usr/bin/env python3
"""MAVSim controller entry point: DeepReach or independent waypoint tracking."""
import csv, math, os, time
import numpy as np
from pathlib import Path
from base_controller import BaseController
from deepreach_policy import DeepReachPolicy, relative_state

class DeepReachController(BaseController):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        model_path=os.getenv('DEEPREACH_MODEL_PATH') or None
        self.policy=DeepReachPolicy(model_path); self.t0=None
        self.enabled=os.getenv('DEEPREACH_ENABLE_COMMANDS','0')=='1'
        self.pursuit_guard=os.getenv('DEEPREACH_PURSUIT_GUARD','0')=='1'
        self.pursuer_yaw_strength=os.getenv('DEEPREACH_PURSUER_YAW_STRENGTH','0')=='1'
        self.pursuer_yaw_gain=float(os.getenv('DEEPREACH_PURSUER_YAW_GAIN','1.75'))
        self.pursuer_min_yaw=float(os.getenv('DEEPREACH_PURSUER_MIN_YAW_NM','0.60'))
        self.value_branch_selector=os.getenv('DEEPREACH_VALUE_BRANCH_SELECTOR','0')=='1'
        self.branch_lookahead=float(os.getenv('DEEPREACH_BRANCH_LOOKAHEAD_S','1.0'))
        self.branch_margin=float(os.getenv('DEEPREACH_BRANCH_MARGIN_M','0.20'))
        self.branch_release_margin=float(os.getenv('DEEPREACH_BRANCH_RELEASE_MARGIN_M','0.05'))
        self.evader_yaw_hold=os.getenv('DEEPREACH_EVADER_YAW_HOLD','0')=='1'
        self.evader_min_yaw=float(os.getenv('DEEPREACH_EVADER_MIN_YAW_NM','0.50'))
        self.danger_yaw_assist=os.getenv('DEEPREACH_DANGER_YAW_ASSIST','0')=='1'
        self.danger_range=float(os.getenv('DEEPREACH_DANGER_RANGE_M','5.5'))
        self.danger_headon=math.radians(float(os.getenv('DEEPREACH_DANGER_HEADON_DEG','140')))
        self.danger_bearing=math.radians(float(os.getenv('DEEPREACH_DANGER_BEARING_DEG','30')))
        self.danger_min_yaw=float(os.getenv('DEEPREACH_DANGER_MIN_YAW_NM','1.0'))
        self.danger_tie_sign=1.0 if float(os.getenv('DEEPREACH_DANGER_TIE_SIGN','1'))>=0 else -1.0
        # SB1 symmetry branch commit: HYBRID evader layer, disabled by default.
        self.symmetry_branch_commit=os.getenv('DEEPREACH_SYMMETRY_BRANCH_COMMIT','0')=='1'
        self.sbc_eps=float(os.getenv('DEEPREACH_SBC_EPS','0.02'))
        self.sbc_yaw_eps=float(os.getenv('DEEPREACH_SBC_YAW_EPS_NM','0.05'))
        self.sbc_hold=float(os.getenv('DEEPREACH_SBC_HOLD_S','2.0'))
        self.sbc_delta=float(os.getenv('DEEPREACH_SBC_DELTA_M','0.05'))
        self.sbc_tie=1.0 if float(os.getenv('DEEPREACH_SBC_TIE_SIGN','1'))>=0 else -1.0
        self._sbc_until=-1.0; self._sbc_latch=None; self._sbc_choice=''; self._sbc_decision_ms=0.0
        # Decision precomputed in a background thread during warmup (boats held
        # at zero RPM, state frozen). A live MAVSIM loop measured ~100 ms per
        # policy call (1.6 ms standalone), so the 140-call decision takes ~12 s
        # and must never run inline in control_loop. (Stationary sessions seen
        # on 2026-11-22 were a MAVSIM-side fault: plain runs freeze too.)
        self._sbc_pre=None
        self.sbc_sync=os.getenv('DEEPREACH_SBC_SYNC','0')=='1'   # offline tests only; never in MAVSIM
        if self.symmetry_branch_commit and (self.value_branch_selector or self.danger_yaw_assist or self.evader_yaw_hold):
            raise ValueError('SB1 symmetry branch commit must not be combined with other evader assistance layers')
        self.warmup=float(os.getenv('DEEPREACH_WARMUP_S','3.0'))
        self.run_s=float(os.getenv('DEEPREACH_RUN_S','10.0'))
        self.trained_horizon=float(self.policy.meta['horizon_s'])
        self.query_horizon=float(os.environ.get('DEEPREACH_QUERY_HORIZON_S',self.trained_horizon))
        self.clock_mode=os.environ.get('DEEPREACH_CLOCK_MODE','countdown')
        if self.clock_mode not in ('countdown','rolling') or not 0 < self.query_horizon <= self.trained_horizon:
            raise ValueError('invalid clock mode or query horizon')
        if self.run_s <= 0: raise ValueError('DEEPREACH_RUN_S must be positive')
        if self.pursuer_yaw_gain < 1.0: raise ValueError('DEEPREACH_PURSUER_YAW_GAIN must be >= 1')
        if self.pursuer_min_yaw < 0.0: raise ValueError('DEEPREACH_PURSUER_MIN_YAW_NM must be >= 0')
        if self.branch_lookahead <= 0.0: raise ValueError('DEEPREACH_BRANCH_LOOKAHEAD_S must be positive')
        if self.branch_margin < 0.0: raise ValueError('DEEPREACH_BRANCH_MARGIN_M must be >= 0')
        if not 0.0 <= self.branch_release_margin <= self.branch_margin:
            raise ValueError('branch release margin must be between 0 and branch margin')
        if self.evader_min_yaw < 0.0: raise ValueError('DEEPREACH_EVADER_MIN_YAW_NM must be >= 0')
        out=Path(os.getenv('DEEPREACH_LOG_DIR','/tmp/deepreach_logs')); out.mkdir(parents=True,exist_ok=True)
        self.fp=open(out/f'controller_{int(time.time())}.csv','w',newline='',buffering=1); self.csv=csv.writer(self.fp)
        self.csv.writerow(['wall_s','call_n','policy_ms','sim_time_s','elapsed_s','policy_elapsed_s','phase','remaining_s','horizon_cycle',
          'p_x_m','p_y_m','p_yaw_rad','e_x_m','e_y_m','e_yaw_rad','separation_m',
          'X','Y','psi_rel','ue','ve','up','vp','re','rp','V','in_domain',
          'raw_p_tau_r_Nm','applied_p_tau_r_Nm','pursuit_guard_active','pursuer_yaw_strength_active',
          'branch_selector_active','branch_raw_value','branch_flipped_value','branch_improvement_m',
          'evader_branch_selector_active','evader_branch_raw_value','evader_branch_flipped_value','evader_branch_improvement_m',
          'evader_yaw_hold_active',
          'raw_e_tau_r_Nm','applied_e_tau_r_Nm','danger_yaw_assist_active',
          'sbc_active','sbc_choice','sbc_decision_ms',
          'p_port_N','p_stbd_N','e_port_N','e_stbd_N','p_port_rpm','p_stbd_rpm',
          'e_port_rpm','e_stbd_rpm','commands_enabled'])

    def _apply_pursuit_guard(self,z,q):
        """Reject a pursuer turn that initially bends away from the evader.

        This is an explicitly logged simulator integration guard, not part of
        the trained HJI policy.  At a head-on symmetry point the LOS error is
        zero, so use the opposite body-turn sign to the oppositely-oriented
        evader.  Once the LOS moves off centre, turn toward its bearing.
        """
        raw=float(q['pursuer_tau'][1])
        los=math.atan2(float(z[1]),float(z[0]))
        if abs(los)>1e-3:
            desired=math.copysign(1.0,los)
        else:
            em=float(q['evader_tau'][1])
            desired=-math.copysign(1.0,em) if abs(em)>1e-9 else 0.0
        if desired and raw*desired<0:
            tau=q['pursuer_tau'].copy(); tau[1]=desired*abs(raw)
            force=self.policy.allocate(tau)
            rpm=tuple(self.policy.force_to_rpm(x) for x in force)
            q=dict(q,pursuer_tau=tau,pursuer_force=force,pursuer_rpm=rpm)
            return q,1,raw
        return q,0,raw

    def _thrusters(self,vname,port_rpm,stbd_rpm):
        names=self.get_thruster_names(vname)
        by_id={int(n.rsplit('_',1)[-1]):n for n in names}
        if 1 not in by_id or 2 not in by_id: return {n:0.0 for n in names}
        # sookshma_multi.mavsim: actuator 1=starboard, actuator 2=port.
        return {by_id[1]:float(stbd_rpm),by_id[2]:float(port_rpm)}

    def _apply_pursuer_yaw_strength(self,q):
        """Strengthen the learned pursuer yaw without changing its sign.

        This is a logged actuator/tracking layer for an A/B experiment.  It
        does not choose a line-of-sight direction and cannot repair a wrong
        learned branch.  The policy's own yaw sign is preserved exactly, the
        magnitude gets a configurable gain/floor, and allocation provides the
        physical saturation.
        """
        raw=float(q['pursuer_tau'][1])
        if abs(raw) <= 1e-10:
            return q,0
        mag=max(abs(raw)*self.pursuer_yaw_gain,self.pursuer_min_yaw)
        # Differential-thrust yaw authority for the frozen T200 allocation.
        limit=float(self.policy.ARM*self.policy.FMAX) if hasattr(self.policy,'ARM') else 2.6503
        applied=math.copysign(min(mag,limit),raw)
        if abs(applied-raw) <= 1e-10:
            return q,0
        tau=q['pursuer_tau'].copy(); tau[1]=applied
        force=self.policy.allocate(tau)
        rpm=tuple(self.policy.force_to_rpm(x) for x in force)
        return dict(q,pursuer_tau=tau,pursuer_force=force,pursuer_rpm=rpm),1

    @staticmethod
    def _nu_dot(u,v,r):
        """Frozen symmetric no-Coriolis plant used by the trained ensemble."""
        av,ar=abs(v),abs(r)
        X=(28.5721*u-15.982*u*u+73.3826*v*v+20.4587*r*r+16.4984*v*r
           +55.7021*u**3-36.2765*u*v*v-44.7408*u*r*r-82.1422*u*v*r-44.2545*abs(u)*u)
        Y=(32.837*v-6.80627*r-28.4202*u*v-16.6802*u*r+66.2334*v**3+8.26366*r**3
           +2.75094*u*u*v-1.0423*u*u*r+148.983*v*v*r-4.43673*v*r*r-8.63508*av*v)
        N=(6.74496*v+.974895*r-11.1648*u*v-9.47937*u*r+43.9947*v**3+16.8805*r**3
           +13.2957*u*u*v+9.21704*u*u*r+62.4145*v*v*r-8.60609*v*r*r-6.27807*ar*r)
        return (-X/21.72,(2.8632*(-Y)-.762*(-N))/(29.214*2.8632-.762**2),
                (-.762*(-Y)+29.214*(-N))/(29.214*2.8632-.762**2))

    def _relative_deriv(self,z,tp,te):
        X,Y,psi,ue,ve,ui,vi,re,ri=np.asarray(z,dtype=float)
        due,dve,dre=self._nu_dot(ue,ve,re); dui,dvi,dri=self._nu_dot(ui,vi,ri)
        D=29.214*2.8632-.762**2
        return np.array([ue*math.cos(psi)-ve*math.sin(psi)-ui+ri*Y,
          ue*math.sin(psi)+ve*math.cos(psi)-vi-ri*X,re-ri,
          due+te[0]/21.72,dve-.762*te[1]/D,dui+tp[0]/21.72,dvi-.762*tp[1]/D,
          dre+29.214*te[1]/D,dri+29.214*tp[1]/D])

    def _rollout_relative(self,z,tp,te,dt):
        q=np.asarray(z,dtype=float).copy(); n=max(1,int(math.ceil(dt/.1))); h=dt/n
        for _ in range(n):
            k1=self._relative_deriv(q,tp,te); k2=self._relative_deriv(q+.5*h*k1,tp,te)
            k3=self._relative_deriv(q+.5*h*k2,tp,te); k4=self._relative_deriv(q+h*k3,tp,te)
            q += h*(k1+2*k2+2*k3+k4)/6
            q[2]=math.atan2(math.sin(q[2]),math.cos(q[2]))
        return q

    def _apply_value_branch_selector(self,z,remaining,q):
        dt=min(self.branch_lookahead,max(0.0,remaining))
        if dt <= 1e-9 or abs(float(q['pursuer_tau'][1])) <= 1e-10:
            return q,0,float('nan'),float('nan'),0.0
        raw=q['pursuer_tau'].copy(); flipped=raw.copy(); flipped[1]*=-1
        te=q['evader_tau']
        zr=self._rollout_relative(z,raw,te,dt); zf=self._rollout_relative(z,flipped,te,dt)
        vr=float(self.policy.value_gradient(zr,max(0.0,remaining-dt))[0])
        vf=float(self.policy.value_gradient(zf,max(0.0,remaining-dt))[0])
        improvement=vr-vf
        if improvement <= self.branch_margin:
            return q,0,vr,vf,improvement
        force=self.policy.allocate(flipped); rpm=tuple(self.policy.force_to_rpm(x) for x in force)
        return dict(q,pursuer_tau=flipped,pursuer_force=force,pursuer_rpm=rpm),1,vr,vf,improvement

    def _apply_evader_branch_selector(self,z,remaining,q):
        """Evader counterpart: select the yaw branch that maximizes future V."""
        dt=min(self.branch_lookahead,max(0.0,remaining))
        if dt <= 1e-9 or abs(float(q['evader_tau'][1])) <= 1e-10:
            return q,0,float('nan'),float('nan'),0.0
        raw=q['evader_tau'].copy(); flipped=raw.copy(); flipped[1]*=-1
        tp=q['pursuer_tau']
        zr=self._rollout_relative(z,tp,raw,dt); zf=self._rollout_relative(z,tp,flipped,dt)
        vr=float(self.policy.value_gradient(zr,max(0.0,remaining-dt))[0])
        vf=float(self.policy.value_gradient(zf,max(0.0,remaining-dt))[0])
        improvement=vf-vr
        if improvement <= self.branch_margin:
            return q,0,vr,vf,improvement
        force=self.policy.allocate(flipped); rpm=tuple(self.policy.force_to_rpm(x) for x in force)
        return dict(q,evader_tau=flipped,evader_force=force,evader_rpm=rpm),1,vr,vf,improvement

    def _apply_evader_yaw_hold(self,q):
        """Keep a value-selected evader branch above effective yaw authority."""
        raw=float(q['evader_tau'][1])
        if abs(raw)<=1e-10 or abs(raw)>=self.evader_min_yaw:
            return q,0
        tau=q['evader_tau'].copy(); tau[1]=math.copysign(self.evader_min_yaw,raw)
        force=self.policy.allocate(tau); rpm=tuple(self.policy.force_to_rpm(x) for x in force)
        return dict(q,evader_tau=tau,evader_force=force,evader_rpm=rpm),1

    def _apply_dual_branch_selector(self,z,remaining,q):
        """Two-by-two min-max yaw game with a persistent indifference branch."""
        dt=min(self.branch_lookahead,max(0.0,remaining))
        if dt <= 1e-9:
            nan=float('nan'); return q,0,nan,nan,0.0,0,nan,nan,0.0
        pr=q['pursuer_tau'].copy(); er=q['evader_tau'].copy()
        pm=pr.copy(); pp=pr.copy(); pm[1]=-abs(pr[1]); pp[1]=abs(pr[1])
        em=er.copy(); ep=er.copy(); em[1]=-abs(er[1]); ep[1]=abs(er[1])
        combos=((pm,em),(pm,ep),(pp,em),(pp,ep))
        zz=np.stack([self._rollout_relative(z,tp,te,dt) for tp,te in combos])
        vv=self.policy.values(zz,max(0.0,remaining-dt)).reshape(2,2)
        # Pursuer minimizes its worst evader response. Inside the 0.20 m
        # indifference band, retain the last confident absolute branch rather
        # than falling back to a noisy raw costate sign on every call.
        worst=np.max(vv,axis=1); pdiff=float(worst[0]-worst[1])
        raw_pi=1 if pr[1]>=0 else 0
        pbest=1 if pdiff>0 else 0; pprev=getattr(self,'_p_branch_index',raw_pi)
        if abs(pdiff)>self.branch_margin: pi=pbest
        elif pprev!=pbest and abs(pdiff)>self.branch_release_margin: pi=pbest
        else: pi=pprev
        self._p_branch_index=pi
        # Evader best-responds by maximizing V, with the same indifference hold.
        ediff=float(vv[pi,1]-vv[pi,0]); raw_ei=1 if er[1]>=0 else 0
        ebest=1 if ediff>0 else 0; eprev=getattr(self,'_e_branch_index',raw_ei)
        if abs(ediff)>self.branch_margin: ei=ebest
        elif eprev!=ebest and abs(ediff)>self.branch_release_margin: ei=ebest
        else: ei=eprev
        self._e_branch_index=ei
        pflip=abs(float(pr[1]))>1e-10 and pi!=raw_pi
        eflip=abs(float(er[1]))>1e-10 and ei!=raw_ei
        tp=(pm,pp)[pi]; te=(em,ep)[ei]
        if pflip:
            force=self.policy.allocate(tp); q=dict(q,pursuer_tau=tp,pursuer_force=force,
                pursuer_rpm=tuple(self.policy.force_to_rpm(x) for x in force))
        if eflip:
            force=self.policy.allocate(te); q=dict(q,evader_tau=te,evader_force=force,
                evader_rpm=tuple(self.policy.force_to_rpm(x) for x in force))
        p_raw=float(worst[raw_pi]); p_alt=float(worst[1-raw_pi]); pimp=p_raw-p_alt
        e_raw=float(vv[pi,raw_ei]); e_alt=float(vv[pi,1-raw_ei]); eimp=e_alt-e_raw
        return q,int(pflip),p_raw,p_alt,pimp,int(eflip),e_raw,e_alt,eimp

    def _apply_symmetry_branch_commit(self,z,t,q):
        """SB1 HYBRID evader layer (experiments/symmetry_branch_commit_20261121).

        Only near the reflection fixed set (Y=0, sin psi=0, v=r=0) where the
        reflection-averaged value has zero odd costates and the raw evader yaw
        is ~0. Scores raw feedback and fixed +/- turns over SB1 hold seconds in
        the frozen plant against the neural pursuer, plus learned terminal V;
        commits the best branch for the hold, deterministic tie side. Not raw
        HJI inference; logged; never a training label. Returns q, active, choice.
        """
        if t < self._sbc_until:
            if self._sbc_latch is not None:
                return self._sbc_apply(q,self._sbc_latch),1,self._sbc_choice
            return q,0,'cooldown'
        a=math.sqrt(float(z[1])**2+math.sin(float(z[2]))**2+float(z[4])**2+float(z[6])**2
                    +float(z[7])**2+float(z[8])**2)
        if a>=self.sbc_eps or abs(float(q['evader_tau'][1]))>=self.sbc_yaw_eps:
            return q,0,''
        pre=self._sbc_pre
        if pre is not None and float(np.abs(np.asarray(z,dtype=float)-pre[0]).max())<0.02:
            choice,latch,scores,ms=pre[1:]; src='precomputed'
        else:
            # Never block the MAVSIM loop (~12 s decision live). Decide in the
            # background; raw feedback meanwhile.
            if not self.sbc_sync:
                self._sbc_start_background(z)
                return q,0,'pending'
            choice,latch,scores,ms=self._sbc_decide(z); src='sync'   # offline tests only
        self._sbc_decision_ms=ms; self._sbc_scores=scores
        self._sbc_until=t+self.sbc_hold; self._sbc_choice=choice; self._sbc_latch=latch
        print(f'[deepreach] SB1 decision t={t:.2f}s asym={a:.3g} choice={choice} src={src} '
              f'ms={ms:.0f} scores={scores}',flush=True)
        if latch is None: return q,0,'raw'
        return self._sbc_apply(q,latch),1,choice

    def _sbc_precompute(self,z):
        """Run the SB1 decision during warmup if the start state is on the symmetry set."""
        z=np.asarray(z,dtype=float)
        a=math.sqrt(z[1]**2+math.sin(z[2])**2+z[4]**2+z[6]**2+z[7]**2+z[8]**2)
        q=self.policy.command(z,self.query_horizon)
        if a>=self.sbc_eps or abs(float(q['evader_tau'][1]))>=self.sbc_yaw_eps:
            print(f'[deepreach] SB1 precompute: start not on symmetry set (asym={a:.3g}); no decision',flush=True)
            self._sbc_pre=None; return
        self._sbc_pre=(z.copy(),*self._sbc_decide(z))
        print(f'[deepreach] SB1 precomputed (background): choice={self._sbc_pre[1]} ms={self._sbc_pre[4]:.0f}',flush=True)

    def _sbc_start_background(self,z):
        th=getattr(self,'_sbc_thread',None)
        if th is not None and th.is_alive(): return
        import threading
        self._sbc_thread=threading.Thread(target=self._sbc_precompute,args=(np.asarray(z,dtype=float).copy(),),daemon=True)
        self._sbc_thread.start()

    def _sbc_busy(self):
        th=getattr(self,'_sbc_thread',None)
        return th is not None and th.is_alive()

    def _sbc_decide(self,z):
        """Score raw / +-60/90/120 deg evader prefixes; returns (choice, latch, scores, ms)."""
        import deepreach_policy as dp
        cands=[('raw',None)]
        for th in (60.,90.,120.):
            for s,tag in ((1.,'+'),(-1.,'-')):
                r=math.radians(th)
                cands.append((f'th{th:g}{tag}',np.array([dp.FMAX+dp.ALPHA_U*math.cos(r),s*dp.ALPHA_R*math.sin(r)])))
        h=0.1; n=int(round(self.sbc_hold/h)); scores={}
        t0=time.monotonic()
        for name,te in cands:
            zz=np.asarray(z,dtype=float).copy(); mn=math.hypot(zz[0],zz[1])-1.0; ok=True
            for _ in range(n):
                qq=self.policy.command(zz,self.query_horizon)
                zz=self._rollout_relative(zz,qq['pursuer_tau'],qq['evader_tau'] if te is None else te,h)
                if not ((zz>=self.policy.lo[:9])&(zz<=self.policy.hi[:9])).all(): ok=False; break
                mn=min(mn,math.hypot(zz[0],zz[1])-1.0)
            scores[name]=min(mn,float(self.policy.values(zz,self.query_horizon)[0])) if ok else -float('inf')
        ms=(time.monotonic()-t0)*1e3
        best=max(v for k,v in scores.items() if k!='raw')
        choice='raw'; latch=None
        if best-scores['raw']>self.sbc_delta:
            tied=[k for k,v in scores.items() if k!='raw' and v>=best-1e-6]
            pref=[k for k in tied if (k.endswith('+'))==(self.sbc_tie>0)]
            choice=(pref or tied)[0]; latch=dict(cands)[choice]
        return choice,latch,scores,ms

    def _sbc_apply(self,q,te):
        force=self.policy.allocate(te); rpm=tuple(self.policy.force_to_rpm(x) for x in force)
        return dict(q,evader_tau=te.copy(),evader_force=force,evader_rpm=rpm)

    def _apply_danger_yaw_assist(self,z,q):
        """Apply a logged minimum evader turn in close near-head-on encounters.

        This is a hybrid simulator safety/diagnostic layer, not part of the
        learned HJI policy.  Away from the exact symmetry point it preserves
        the learned yaw sign.  At the tie it uses a configured deterministic
        sign, because a single-valued controller must select one branch.
        """
        sep=math.hypot(float(z[0]),float(z[1]))
        bearing=math.atan2(float(z[1]),float(z[0]))
        headon=abs(float(z[2]))
        raw=float(q['evader_tau'][1])
        danger=(sep<=self.danger_range and headon>=self.danger_headon
                and abs(bearing)<=self.danger_bearing)
        if not danger or abs(raw)>=self.danger_min_yaw:
            return q,0,raw
        sign=math.copysign(1.0,raw) if abs(raw)>1e-8 else self.danger_tie_sign
        tau=q['evader_tau'].copy(); tau[1]=sign*self.danger_min_yaw
        force=self.policy.allocate(tau)
        rpm=tuple(self.policy.force_to_rpm(x) for x in force)
        return dict(q,evader_tau=tau,evader_force=force,evader_rpm=rpm),1,raw

    def control_loop(self,vessel_states):
        # Wall-clock instrumentation. The vessel timestamp alone cannot tell a
        # SLOW CLIENT LOOP from a SERVER that only publishes state at ~1 Hz:
        # in both cases consecutive timestamps differ by ~1 s. Wall clock plus
        # a call counter discriminates - if we are called at 10 Hz but the
        # timestamp changes only every 10th call, the server is the limit.
        if not hasattr(self,'_t_start'):
            self._t_start=time.monotonic(); self._calls=0; self._policy_ms=0.0
        self._calls+=1
        _c0=time.monotonic()
        pursuer=vessel_states.get('sookshma_01'); evader=vessel_states.get('sookshma_02')
        if pursuer is None or evader is None:
            # Log the miss instead of returning silently. A whole session was
            # spent discovering that this guard fires before any logging, so a
            # failed run produced ZERO rows and told us nothing about the call
            # rate - which is the one thing we were trying to measure.
            if self._calls == 1 or self._calls % 25 == 0:
                import sys as _s
                print(f'[deepreach] control_loop call {self._calls} at '
                      f'wall {time.monotonic()-self._t_start:.2f}s: vessels seen='
                      f'{sorted(vessel_states.keys())} pursuer={pursuer is not None} '
                      f'evader={evader is not None}', file=_s.stderr, flush=True)
            return {name:{n:0.0 for n in self.get_thruster_names(name)} for name in vessel_states}
        stamps=[float(getattr(pursuer,'timestamp',0) or 0),float(getattr(evader,'timestamp',0) or 0)]
        now=max(stamps)
        if self.t0 is None:self.t0=now
        elapsed=max(0.0,now-self.t0); policy_elapsed=max(0.0,elapsed-self.warmup)
        if self.symmetry_branch_commit and elapsed<self.warmup:
            # SB1 decision runs in a BACKGROUND thread during warmup while the
            # boats are held at 0 RPM; the loop keeps returning (zero) commands
            # every cycle. Warmup is frozen at 1 s until the decision is ready.
            if not getattr(self,'_sbc_pre_done',False) and elapsed>=1.0:
                self._sbc_pre_done=True
                self._sbc_start_background(relative_state(pursuer,evader))
            if self._sbc_busy():
                self.t0=now-min(elapsed,1.0); elapsed=min(elapsed,1.0); policy_elapsed=0.0
        # Native operation is one trained finite horizon (self.trained_horizon,
        # read from the model - 15 s for the accepted ensemble, 10 s for the old
        # step34 export; do NOT hardcode it). Longer requested runs restart that
        # time coordinate at each boundary; this is receding-horizon use, never
        # an extension of the learned horizon. Running SHORTER than the horizon
        # truncates the endgame: a 10 s run against a 15 s model stopped with
        # remaining_s = 5.1 s unused, discarding the phase where V -> ell.
        cycle=int(policy_elapsed//self.query_horizon) if policy_elapsed>0 else 0
        cycle_elapsed=policy_elapsed-cycle*self.query_horizon
        remaining=self.query_horizon if self.clock_mode=='rolling' else max(0.0,self.query_horizon-cycle_elapsed)
        if policy_elapsed >= self.run_s: remaining=0.0
        z=relative_state(pursuer,evader); q=self.policy.command(z,remaining)
        self._policy_ms=(time.monotonic()-_c0)*1000.0
        raw_p_tau_r=float(q['pursuer_tau'][1]); guard_active=0; yaw_strength_active=0
        branch_active=0; branch_raw_v=float('nan'); branch_flip_v=float('nan'); branch_improvement=0.0
        ebranch_active=0; ebranch_raw_v=float('nan'); ebranch_flip_v=float('nan'); ebranch_improvement=0.0
        evader_hold_active=0
        raw_e_tau_r=float(q['evader_tau'][1]); danger_assist_active=0
        if self.pursuit_guard:
            q,guard_active,raw_p_tau_r=self._apply_pursuit_guard(z,q)
        if self.value_branch_selector:
            (q,branch_active,branch_raw_v,branch_flip_v,branch_improvement,
             ebranch_active,ebranch_raw_v,ebranch_flip_v,ebranch_improvement)=self._apply_dual_branch_selector(z,remaining,q)
        if self.evader_yaw_hold:
            q,evader_hold_active=self._apply_evader_yaw_hold(q)
        if self.pursuer_yaw_strength:
            q,yaw_strength_active=self._apply_pursuer_yaw_strength(q)
        if self.danger_yaw_assist:
            q,danger_assist_active,raw_e_tau_r=self._apply_danger_yaw_assist(z,q)
        sbc_active=0; sbc_choice=''
        if self.symmetry_branch_commit and policy_elapsed>0 and policy_elapsed<self.run_s:
            q,sbc_active,sbc_choice=self._apply_symmetry_branch_commit(z,policy_elapsed,q)
        active=self.enabled and elapsed>=self.warmup and policy_elapsed<self.run_s
        pr=q['pursuer_rpm'] if active else (0.,0.); er=q['evader_rpm'] if active else (0.,0.)
        phase='warmup' if elapsed<self.warmup else ('complete' if policy_elapsed>=self.run_s else ('policy' if cycle==0 else 'extension'))
        lo=self.policy.lo[:9]; hi=self.policy.hi[:9]; in_domain=int(((z>=lo)&(z<=hi)).all())
        sep=float((z[0]**2+z[1]**2)**0.5)
        self.csv.writerow([time.monotonic()-self._t_start,self._calls,self._policy_ms,now,elapsed,policy_elapsed,phase,remaining,cycle,
          float(pursuer.position.x),float(pursuer.position.y),float(pursuer.euler_angles.z),
          float(evader.position.x),float(evader.position.y),float(evader.euler_angles.z),sep,
          *z,q['value'],in_domain,raw_p_tau_r,float(q['pursuer_tau'][1]),guard_active,yaw_strength_active,
          branch_active,branch_raw_v,branch_flip_v,branch_improvement,
          ebranch_active,ebranch_raw_v,ebranch_flip_v,ebranch_improvement,
          evader_hold_active,
          raw_e_tau_r,float(q['evader_tau'][1]),danger_assist_active,
          sbc_active,sbc_choice,self._sbc_decision_ms,
          *q['pursuer_force'],*q['evader_force'],*pr,*er,int(active)])
        return {'sookshma_01':self._thrusters('sookshma_01',*pr),'sookshma_02':self._thrusters('sookshma_02',*er)}

    def __del__(self):
        try:self.fp.close()
        except Exception:pass
