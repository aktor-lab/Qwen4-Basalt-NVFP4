"""Internal run 16 GB partial-residency gate on RTX 5060 Ti box: 19f107de (40b560297b + 6b8c080c port + #1290) vs af7153c7.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Base/champ arms reuse internal run logs (same binaries, same settings, same card) via the tag cache in parity_gate.run_identity.
"""
import json
import sys
import parity_gate as pg

pg.SPECS.update({
    'df2t16': (8, 16, 'df2_max_t=16,df2_solo_policy=0'),
    'df2t40': (8, 40, 'df2_max_t=40,df2_solo_policy=0'),
})
SPEC_ARMS = ('mtp8', 'df2t8', 'df2t16', 'df2t40')
ARMS = []
for e in (128, 256, 6300):
    ARMS += [('base', e, 's0', 'solo', 0, 'A')]
    ARMS += [('cand', e, 's0', 'solo', d, r) for d in (0, 1) for r in 'AB']
    ARMS += [('cand', e, s, 'solo', 0, r) for s in SPEC_ARMS for r in 'AB']
    ARMS += [('cand', e, s, 'solo', 1, 'A') for s in ('mtp8', 'df2t8')]
for e in (128, 256, 5600):
    ARMS += [('base', e, 's0', 'batch', 0, 'A'), ('champ', e, 's0', 'batch', 0, 'A')]
    ARMS += [('cand', e, s, 'batch', 0, r) for s in ('s0', 'mtp8', 'df2t8') for r in 'AB']
    ARMS += [('cand', e, s, 'batch', 0, 'A') for s in ('df2t16', 'df2t40')]
ARMS += [('base', 128, 's0', 'solo', 0, 'B')]

R = {}
for a in ARMS:
    which, slots, sname, mode, det, rep = a
    R[a] = pg.run_identity(f'id-{which}-{mode}-{sname}-e{slots}-det{det}-{rep}', which, slots, sname, mode, det)

P = []  # (name, a, b, gating)
for e in (128, 256, 6300):
    c = lambda s, d=0, r='A': ('cand', e, s, 'solo', d, r)
    P.append((f'GATE_solo_e{e}_s0_cand_vs_base', ('base', e, 's0', 'solo', 0, 'A'), c('s0'), True))
    P.append((f'GATE_solo_e{e}_s0_cand_AA', c('s0'), c('s0', 0, 'B'), True))
    P.append((f'GATE_solo_e{e}_s0_cand_det1_AA', c('s0', 1), c('s0', 1, 'B'), True))
    for s in SPEC_ARMS:
        P.append((f'GATE_solo_e{e}_{s}_vs_s0_cand', c('s0'), c(s), True))
        P.append((f'GATE_solo_e{e}_{s}_cand_AA', c(s), c(s, 0, 'B'), True))
    for s in ('mtp8', 'df2t8'):
        P.append((f'INFO_solo_e{e}_{s}_vs_s0_cand_det1', c('s0', 1), c(s, 1), False))
    P.append((f'INFO_solo_e{e}_s0_det1_vs_det0', c('s0'), c('s0', 1), False))
P.append(('INFO_solo_e128_s0_base_AA', ('base', 128, 's0', 'solo', 0, 'A'), ('base', 128, 's0', 'solo', 0, 'B'), False))
for e in (128, 256, 5600):
    c = lambda s, r='A': ('cand', e, s, 'batch', 0, r)
    P.append((f'GATE_batch_e{e}_s0_cand_AA', c('s0'), c('s0', 'B'), True))
    for s in ('mtp8', 'df2t8', 'df2t16', 'df2t40'):
        P.append((f'GATE_batch_e{e}_{s}_vs_s0_cand', c('s0'), c(s), True))
    for s in ('mtp8', 'df2t8'):
        P.append((f'GATE_batch_e{e}_{s}_cand_AA', c(s), c(s, 'B'), True))
    P.append((f'INFO_batch_e{e}_s0_cand_vs_base', ('base', e, 's0', 'batch', 0, 'A'), c('s0'), False))
    P.append((f'INFO_batch_e{e}_s0_cand_vs_champ', ('champ', e, 's0', 'batch', 0, 'A'), c('s0'), False))

comps = []
for n, a, b, g in P:
    r = pg.cmp(n, R.get(a), R.get(b))
    r['gating'] = g
    comps.append(r)
gates = [c for c in comps if c['gating']]
summary = dict(
    authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
    bins=pg.BINS,
    runs={r['tag']: {k: v for k, v in r.items() if k != 'output_ids'} for r in R.values()},
    comparisons=comps,
    gate_pass=all(c['pass'] for c in gates),
    gate_failed=[c['name'] for c in gates if not c['pass']],
    crashes=[r['tag'] for r in R.values() if r.get('crashed')],
)
(pg.LOGS / 'gate36-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
with open(pg.LOGS / 'gate36-ids.jsonl', 'w') as f:
    for r in R.values():
        f.write(json.dumps(dict(tag=r['tag'], output_ids=r['output_ids'])) + '\n')
print('GATE36_PASS=', summary['gate_pass'], 'failed=', summary['gate_failed'], 'crashes=', summary['crashes'], flush=True)
