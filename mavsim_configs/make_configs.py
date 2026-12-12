#!/usr/bin/env python3
"""Generate MAVSIM scenario/plant variants from sookshma_multi.mavsim.

Two independent axes.

PLANT -- `sookshma_multi.mavsim` ships Y_u_av = 5.81447, N_u_ar = -0.209728
(the two parity-breaking damping regressors) live, with coriolis_flag = True.
That is the deployment model; it matches neither DeepReach training lineage
(step34 was no-Coriolis with those regressors live; the symmetric retrain
zeroed them).  It is also not port/starboard symmetric, so a mirrored-pair test
cannot be clean against it no matter how symmetric the policy is.

  deployment        parity live, Coriolis on   -- as shipped; realistic target
  matched_step34    parity live, Coriolis off  -- step34's training physics
  matched_symmetric parity zeroed, Coriolis off-- retrain's training physics;
                                                  the only symmetric plant, so
                                                  the only one where mirrored
                                                  trajectories must coincide

SCENARIO -- pursuer sookshma_01 always at the origin heading 0.  The evader is
placed at bearing b, separation d, with relative heading h, matching the offline
audit's convention.  The port/starboard reflection is (x,y,psi) -> (x,-y,-psi),
so C90P/C90M and OB60P/OB60M are exact mirror pairs and H4 is self-mirror.
"""
import json, math, shutil, zipfile
from pathlib import Path

SRC = Path('/mnt/newvolume/HJB-PINN1/sookshma_multi.mavsim')
OUT = Path(__file__).resolve().parent

PLANTS = {
    'deployment':        dict(parity=True,  coriolis=True),
    'matched_step34':    dict(parity=True,  coriolis=False),
    'matched_symmetric': dict(parity=False, coriolis=False),
}
PARITY_LIVE = dict(Y_u_av=5.81447, N_u_ar=-0.209728)
PARITY_ZERO = dict(Y_u_av=0.0,     N_u_ar=0.0)

# id -> (separation m, bearing deg, relative heading deg)
SCENARIOS = {
    'H4':    (4.0,   0.0, 180.0),   # head-on, self-mirror
    'C90P':  (4.0,   0.0,  90.0),   # 90 deg crossing
    'C90M':  (4.0,   0.0, -90.0),   # exact mirror of C90P
    'OB60P': (4.0,  60.0, 180.0),   # oblique
    'OB60M': (4.0, -60.0, 180.0),   # exact mirror of OB60P
    'C45P':  (4.0,   0.0,  45.0),   # 45 deg crossing (matches the L4BDA3 session)
    'C45M':  (4.0,   0.0, -45.0),   # exact mirror of C45P
}

def build(plant, scen, d, bearing, heading):
    cfg = json.loads(ZSRC.read('config.json').decode('utf-8', errors='replace'))
    p = PLANTS[plant]
    coeffs = PARITY_LIVE if p['parity'] else PARITY_ZERO
    for a in cfg['agents']:
        a['hydrodynamics'].update(coeffs)
        a['hydrodynamics']['coriolis_flag'] = p['coriolis']
    br = math.radians(bearing)
    z = cfg['agents'][0]['initial_conditions']['initial_position'][2]
    cfg['agents'][0]['initial_conditions']['initial_position'] = [0.0, 0.0, z]
    cfg['agents'][0]['initial_conditions']['initial_orientation'] = [0.0, 0.0, 0.0]
    cfg['agents'][1]['initial_conditions']['initial_position'] = [
        round(d*math.cos(br), 6), round(d*math.sin(br), 6), z]
    cfg['agents'][1]['initial_conditions']['initial_orientation'] = [0.0, 0.0, float(heading)]
    name = f'sookshma_{plant}_{scen}.mavsim'
    dst = OUT/name
    with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename == 'config.json':
                zout.writestr('config.json', json.dumps(cfg, indent=2))
            else:
                zout.writestr(item, zin.read(item.filename))
    return name, dict(plant=plant, scenario=scen, separation_m=d, bearing_deg=bearing,
                      relative_heading_deg=heading, coriolis=p['coriolis'],
                      Y_u_av=coeffs['Y_u_av'], N_u_ar=coeffs['N_u_ar'],
                      pursuer='sookshma_01', evader='sookshma_02')

ZSRC = zipfile.ZipFile(SRC)
index = {}
for plant in PLANTS:
    for scen, (d, b, h) in SCENARIOS.items():
        name, meta = build(plant, scen, d, b, h)
        index[name] = meta
        print(f'{name:48s} coriolis={meta["coriolis"]!s:5s} Y_u_av={meta["Y_u_av"]:<8g} '
              f'evader@({meta["separation_m"]*math.cos(math.radians(b)):+.3f},'
              f'{meta["separation_m"]*math.sin(math.radians(b)):+.3f}) psi={h:+.0f}')
(OUT/'INDEX.json').write_text(json.dumps(dict(
    source=str(SRC),
    note='pursuer sookshma_01 at origin heading 0; mirror pairs C90P/C90M and OB60P/OB60M; '
         'only the matched_symmetric plant is reflection symmetric',
    configs=index), indent=2)+'\n')
print(f'\n{len(index)} configs written to {OUT}')
