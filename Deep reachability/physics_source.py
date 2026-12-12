"""Resolve the training physics a checkpoint was actually fitted to.

Audit scripts used to begin with

    DR = ROOT / "Deep reachability"
    sys.path.insert(0, str(DR))
    from hydrodynamics import damping

which imports whatever currently sits in that shared directory.  That source
is the deployment/full-dynamics model: it keeps both parity-breaking damping
regressors live AND adds rigid-body Coriolis (`b_u += m v r`, `b_v -= m u r`).
No DeepReach checkpoint in this project was trained on it, so every closed-loop
audit written that way silently rolled out the wrong plant.  The Coriolis sway
term alone is ~11x the yaw moment's own sway authority at u=0.8, r=0.5.

Call `activate(checkpoint)` BEFORE importing config/hydrodynamics/
vessel_dynamics/value_network/controlled_tests.  It prepends the matching
recorded lineage from `physics_snapshots/` to `sys.path` and returns a
provenance dict to record in the audit's result file.

An unregistered checkpoint raises.  That is deliberate: silently defaulting to
the shared directory is the defect this module exists to remove.  To audit a
checkpoint under the deployment dynamics on purpose, pass
`lineage="deployment"` explicitly.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = ROOT/'physics_snapshots'
DEPLOYMENT = ROOT/'Deep reachability'

# Checkpoint path substring -> recorded lineage.  Most specific match wins.
# Every entry is backed by a physics declaration in that experiment's own
# launch.json / README / REPORT; see EVIDENCE below.  Do not add an entry by
# inference -- an unregistered checkpoint is meant to raise.
REGISTRY = (
    # FROZEN PLANT (2026-11-03): parity zero, M23 = M32 = 0.7620, no Coriolis.
    # Joint hash a868286c610735f8fac7fba7b3fe2b63f34867940bac8a949a0e3f0130c12c02.
    # Everything trained from 2026-11-03 resolves here.
    ('experiments/frozen_plant_',                                    'frozen_nocoriolis_symmetric'),
    ('output/frozen_plant_',                                         'frozen_nocoriolis_symmetric'),
    # symmetric: both parity-breaking regressors zeroed
    ('experiments/step34_symmetry_full_retrain_20261101',            'nocoriolis_symmetric'),
    ('experiments/step34_symmetry_dynamics_transfer_20261101',       'nocoriolis_symmetric'),
    ('experiments/step34_raw_policy_hji_refinement_20261102',        'nocoriolis_symmetric'),
    ('experiments/step34_symmetric_action_boundary_refinement_20261102', 'nocoriolis_symmetric'),
    # parity-breaking regressors live (step34 lineage and its refinements)
    ('output/nocoriolis_recheck',                                    'nocoriolis_parity_live'),
    ('experiments/step34_iterative_refinement_20261101',             'nocoriolis_parity_live'),
    ('experiments/step34_domain_consistent_refinement_20261101',     'nocoriolis_parity_live'),
)

EVIDENCE = {
    'experiments/step34_symmetry_full_retrain_20261101':
        'launch.json physics_change_only: Dy_u_absv 5.81447->0.0, Dn_u_absr -0.209728->0.0',
    'experiments/step34_symmetry_dynamics_transfer_20261101':
        'launch.json same two-coefficient change; result.json records both at 0.0',
    'experiments/step34_raw_policy_hji_refinement_20261102':
        'README: starts from symmetric retrain seed1 update 60000, "physics ... unchanged"',
    'experiments/step34_symmetric_action_boundary_refinement_20261102':
        'REPORT: "unchanged verified reflection-symmetric no-Coriolis 9D dynamics"',
    'output/nocoriolis_recheck':
        'train_overnight.py coefficients live; identify_saved_dynamics.py selects mode="none" '
        '(0.0044 m MAE, 0/384 capture disagreements) over rigid_body_coriolis (0.1387 m, 7/384)',
    'experiments/step34_iterative_refinement_20261101':
        'launch.json "physics": "no Coriolis; M nu_dot = tau - D(nu)"; README "unchanged full 9D '
        'no-Coriolis ablation"; derived from the step34 checkpoint',
    'experiments/step34_domain_consistent_refinement_20261101':
        'result.json "physics": "unchanged full-9D no-Coriolis"; derived from the step34 lineage',
}


def lineage_for(checkpoint):
    """Return the recorded lineage name for a checkpoint path, or None."""
    s = str(Path(checkpoint)).replace('\\', '/')
    best = None
    for frag, name in REGISTRY:
        if frag in s and (best is None or len(frag) > len(best[0])):
            best = (frag, name)
    return best[1] if best else None


def activate(checkpoint=None, lineage=None):
    """Prepend the matching physics lineage to sys.path and return provenance.

    Either `checkpoint` (resolved through REGISTRY) or an explicit `lineage`
    name must identify the physics.  `lineage="deployment"` selects the shared
    full-dynamics source in `Deep reachability` on purpose.
    """
    if lineage is None:
        if checkpoint is None:
            raise ValueError('physics_source.activate needs a checkpoint or an explicit lineage')
        lineage = lineage_for(checkpoint)
        if lineage is None:
            raise LookupError(
                f'No recorded training physics for checkpoint:\n  {checkpoint}\n'
                f'Add it to physics_source.REGISTRY, or pass lineage="deployment" '
                f'to audit it under the full deployment dynamics on purpose.')
    if lineage == 'deployment':
        # Historically this meant "the live Deep reachability modules". Those were
        # corrected on 2026-11-03 to the frozen plant, so 'deployment' now resolves
        # to the archived pre-fix snapshot, keeping older audits reproducible.
        path = SNAPSHOTS/'legacy_deployment_rigidbody_coriolis'
        info = dict(lineage='legacy_deployment_rigidbody_coriolis', coriolis=True,
                    parity_breaking_live=True,
                    note='archived pre-2026-11-03 shared modules; not a training lineage')
    else:
        path = SNAPSHOTS/lineage
        if not path.is_dir():
            raise FileNotFoundError(f'physics lineage not found: {path}')
        man = json.loads((SNAPSHOTS/'MANIFEST.json').read_text())['lineages'][lineage]
        info = dict(lineage=lineage, coriolis=man['coriolis'],
                    Dy_u_absv=man['Dy_u_absv'], Dn_u_absr=man['Dn_u_absr'],
                    description=man['description'])
    sys.path.insert(0, str(path))
    # The deployment dir must stay importable for helper modules that live only
    # there (e.g. equivariant_value), but AFTER the lineage so physics resolves
    # to the lineage first.
    if str(DEPLOYMENT) not in sys.path:
        sys.path.append(str(DEPLOYMENT))
    info['module_root'] = str(path)
    info['checkpoint'] = str(checkpoint) if checkpoint else None
    return info


# Every module whose contents can change the dynamics or the value/control maps.
PHYSICS_MODULES = ('config', 'hydrodynamics', 'vessel_dynamics', 'value_network',
                   'controlled_tests')


def verify(info):
    """Confirm the imported modules match the activated lineage. Call after import.

    `activate` appends the deployment directory as a fallback so helper modules
    that live only there stay importable, which means a module missing from a
    lineage snapshot would resolve there silently.  This checks every physics
    module actually came from the lineage, not just hydrodynamics.
    """
    import importlib
    want = Path(info['module_root'])
    wrong = []
    for name in PHYSICS_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue                      # not imported by this script; nothing to check
        got = Path(mod.__file__).parent
        if got != want:
            wrong.append(f'  {name}: imported from {got}')
    if wrong:
        raise RuntimeError(
            'physics module mismatch -- expected all of these under\n'
            f'  {want}\nbut got:\n' + '\n'.join(wrong) +
            '\nactivate() must run before any physics import.')
    if info['lineage'] != 'deployment':
        import hydrodynamics
        for k in ('Dy_u_absv', 'Dn_u_absr'):
            if hydrodynamics.TA[k] != info[k]:
                raise RuntimeError(f'{k} is {hydrodynamics.TA[k]}, expected {info[k]}')
        if 'MASS * v * r' in Path(hydrodynamics.__file__).read_text():
            raise RuntimeError('lineage claims no Coriolis but nu_dot0 contains a '
                               'rigid-body Coriolis term')
    return True
