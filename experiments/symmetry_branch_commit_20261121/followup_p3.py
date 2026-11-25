"""DISCLOSED FOLLOW-UP (not pre-registered): strengthen P3 after the pre-registered
run showed mirror-asymmetric P3 outcomes (raw 5 m 179.9 escaped, its mirror 180.1
was captured), i.e. the single-seed search is not converged. For each state and
evader: 3 search seeds plus a warm start from the MIRRORED best sequence of the
mirror state (a valid pursuer: true best responses mirror). Report the min.
"""
import json, math
import torch
from sbc import SBC, CKPT, load_model, initial, simulate, best_response, pursuer_seq_from_neural

dev = 'cuda'
m, _ = load_model(CKPT, dev); m = m.double()
CASES = [dict(range=r, heading=h) for r in (4., 5.) for h in (180., 179.9, 180.1)]
MIRROR = {0: 0, 1: 2, 2: 1, 3: 3, 4: 5, 5: 4}
EV = {'raw': lambda: SBC(m, False), 'sbc+': lambda: SBC(m, True, 1.)}
z = initial(CASES, dev); out = {}
for name, f in EV.items():
    seqs = []; warm = pursuer_seq_from_neural(m, z, f())
    for s in (1, 2, 3):
        sq, _ = best_response(m, z, f, seed=s, seed_seq=warm); seqs.append(sq)
    # mirror round: warm start each state from mirrored best of its mirror partner
    finals = [simulate(m, z, f(), 'seq', 0.025, pseq=sq) for sq in seqs]
    best_ix = [min(range(3), key=lambda j: finals[j]['min_sep_m'][i]) for i in range(len(CASES))]
    bestseq = torch.stack([seqs[best_ix[i]][i] for i in range(len(CASES))])
    mir = bestseq[[MIRROR[i] for i in range(len(CASES))]].clone(); mir[..., 1] *= -1
    sq4, _ = best_response(m, z, f, seed=4, seed_seq=mir); seqs.append(sq4)
    finals.append(simulate(m, z, f(), 'seq', 0.025, pseq=sq4))
    out[name] = []
    for i, c in enumerate(CASES):
        trials = [dict(min_sep_m=r['min_sep_m'][i], capture_s=None if math.isnan(r['capture_s'][i]) else r['capture_s'][i]) for r in finals]
        out[name].append(dict(c, trials=trials, strongest=min(trials, key=lambda x: x['min_sep_m'])))
    print(name, json.dumps([(c['range'], c['heading'], x['strongest']) for c, x in zip(CASES, out[name])]), flush=True)
json.dump(out, open('followup_p3.json', 'w'), indent=1)
