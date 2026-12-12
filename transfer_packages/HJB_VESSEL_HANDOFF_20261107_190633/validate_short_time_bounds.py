"""Conservative interval enclosures for short head-on encounters.

Uses outward-rounded mpmath interval arithmetic and checks a Picard inclusion
at every step. Both players can choose ANY measurable input in a rectangle
containing the entire training ellipse. If the resulting position enclosure
lies inside the collision disc, every admissible control pair has collided.
This is a local check of the assumed ODE, not validation of real-vessel physics.
"""
import argparse
import json
from pathlib import Path
from mpmath import iv
import train_overnight as m

iv.dps = 30


class I:
    """Small adapter allowing the trainer's polynomial to use interval inputs."""
    def __init__(self, x):
        self.x = x.x if isinstance(x,I) else iv.mpf(x)
    def __add__(self,o): return I(self.x+I(o).x)
    __radd__=__add__
    def __neg__(self): return I(-self.x)
    def __sub__(self,o): return self+-I(o)
    def __rsub__(self,o): return I(o)+-self
    def __mul__(self,o): return I(self.x*I(o).x)
    __rmul__=__mul__
    def __truediv__(self,o): return I(self.x/I(o).x)
    def __pow__(self,o): return I(self.x**o)
    def abs(self): return I(abs(self.x))


def hull(a,b):
    return I(iv.mpf([min(a.x.a,b.x.a),max(a.x.b,b.x.b)]))


def inflate(x):
    width=x.x.delta
    eps=width*iv.mpf('0.1')+iv.mpf('1e-20')
    return I(iv.mpf([(x.x-eps).a,(x.x+eps).b]))


def contained(a,b):
    return a.x.a >= b.x.a and a.x.b <= b.x.b


def dynamics(z):
    X,Y,psi,ue,ve,ui,vi,re,ri=z
    cp=I(iv.cos(psi.x));sp=I(iv.sin(psi.x))
    # Independent rectangular supersets for both players, including all
    # correlations and time-varying selections allowed by the ellipse.
    surge=I(m.FMAX)+I([-1,1])*I(m.ALPHA_U)
    yaw=I([-1,1])*I(m.ALPHA_R)
    due,dve,dre=m.nu_dot0(ue,ve,re)
    dui,dvi,dri=m.nu_dot0(ui,vi,ri)
    due+=surge/m.M11;dui+=surge/m.M11
    dve-=m.M23*yaw/m.DELTA;dvi-=m.M23*yaw/m.DELTA
    dre+=m.M22*yaw/m.DELTA;dri+=m.M22*yaw/m.DELTA
    return [ue*cp-ve*sp-ui+ri*Y,ue*sp+ve*cp-vi-ri*X,re-ri,
            due,dve,dui,dvi,dre,dri]


def enclose(distance, dt='0.001', horizon='0.2'):
    # Enclose mathematical pi rather than use a point floating approximation.
    z=[I(str(distance)),I(0),I(iv.pi),I('.8'),I(0),I('.8'),I(0),I(0),I(0)]
    step=I(dt); span=I(iv.mpf([0,iv.mpf(dt).b]))
    steps=round(float(horizon)/float(dt))
    output=[]
    max_iterations=0
    first_inside=None
    for k in range(steps):
        d=dynamics(z)
        tube=[inflate(hull(x,x+span*f)) for x,f in zip(z,d)]
        for iteration in range(30):
            deriv=dynamics(tube)
            candidate=[x+span*f for x,f in zip(z,deriv)]
            if all(contained(a,b) for a,b in zip(candidate,tube)):
                break
            tube=[b if contained(a,b) else inflate(hull(a,b)) for a,b in zip(candidate,tube)]
        else:
            raise RuntimeError(f'Failed Picard enclosure at step {k}: reduce time step')
        max_iterations=max(max_iterations,iteration+1)
        z=[x+step*f for x,f in zip(z,deriv)]
        distance_sq=z[0]**2+z[1]**2
        upper=iv.sqrt(distance_sq.x).b
        inside=bool(upper < 1)
        if inside and first_inside is None:
            first_inside=(k+1)*float(dt)
        output.append(dict(time=(k+1)*float(dt),max_distance=float(upper),
                           X=[float(z[0].x.a),float(z[0].x.b)],
                           Y=[float(z[1].x.a),float(z[1].x.b)]))
        # The reachability question is settled once the whole enclosure is
        # inside the target. Continuing intervals after capture is unnecessary.
        if inside:
            break
    return dict(initial_separation=distance,speed_each=.8,dt=float(dt),horizon=float(horizon),
                interval_precision_decimal_digits=iv.dps,
                all_picard_inclusions_passed=True,max_picard_iterations=max_iterations,
                all_control_pairs_captured_by=first_inside,endpoint=output[-1],trace=output)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='outputs/hji_9d_seed0_150k_run2_20261009/validation_20261011/interval_bounds.json')
    args=ap.parse_args()
    results=[]
    for distance in [1.1,1.2]:
        for dt in ['0.001','0.0005']:
            r=enclose(distance,dt)
            results.append(r)
            print(distance,dt,r['all_control_pairs_captured_by'],r['endpoint'],flush=True)
    path=Path(args.out);path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
