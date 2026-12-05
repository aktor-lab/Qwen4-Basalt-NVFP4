"""Parity gate phase 2: A/A controls, batch-crash triage, production-cache cross-checks (RTX 5060 Ti box).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import parity_gate as pg

ARMS = [  # which, slots, spec, mode, det, rep
    ('base', 128, 'mtp8', 'solo', 0, 'B'), ('cand', 128, 'mtp8', 'solo', 0, 'B'), ('cand', 128, 'df2t8', 'solo', 0, 'B'),
    ('cand', 128, 'mtp8', 'solo', 1, 'B'),
    ('base', 128, 's0', 'solo', 0, 'B'),
    ('cand', 128, 's0', 'batch', 0, 'B'), ('base', 128, 's0', 'batch', 0, 'B'),
    ('base', 128, 'mtp8', 'batch', 0, 'B'), ('cand', 128, 'mtp8', 'batch', 0, 'B'), ('cand', 128, 'df2t8', 'batch', 0, 'B'),
    ('base', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 's0', 'solo', 1, 'A'),
    ('base', 6300, 'mtp8', 'solo', 0, 'A'), ('cand', 6300, 'mtp8', 'solo', 0, 'A'), ('cand', 6300, 'mtp8', 'solo', 0, 'B'),
    ('cand', 6300, 'mtp8', 'solo', 1, 'A'),
    ('cand', 6300, 'df2t8', 'solo', 0, 'A'), ('cand', 6300, 'df2t8', 'solo', 0, 'B'), ('cand', 6300, 'df2t8', 'solo', 1, 'A'),
    ('champ', 6300, 's0', 'solo', 0, 'A'), ('champ', 6300, 'df2t8', 'solo', 0, 'A'),
    ('base', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 's0', 'batch', 0, 'B'),
    ('base', 5600, 'mtp8', 'batch', 0, 'A'), ('cand', 5600, 'mtp8', 'batch', 0, 'A'),
    ('cand', 5600, 'df2t8', 'batch', 0, 'A'), ('cand', 5600, 'df2t8', 'batch', 0, 'B'),
    ('champ', 5600, 's0', 'batch', 0, 'A'),
]
R = {}
# reuse phase-1 runs (cached by tag)
for l in open(pg.LOGS / 'parity-ids.jsonl'):
    d = json.loads(l)
    _, which, mode, sname, e, det, rep = d['tag'].split('-')
    R[(which, int(e[1:]), sname, mode, int(det[3:]), rep)] = dict(tag=d['tag'], output_ids=d['output_ids'], complete=bool(d['output_ids']))
for a in ARMS:
    which, slots, sname, mode, det, rep = a
    R[a] = pg.run_identity(f'id-{which}-{mode}-{sname}-e{slots}-det{det}-{rep}', which, slots, sname, mode, det)
P = [
    ('AA_base_solo_mtp8_e128_det0', ('base', 128, 'mtp8', 'solo', 0, 'A'), ('base', 128, 'mtp8', 'solo', 0, 'B')),
    ('AA_cand_solo_mtp8_e128_det0', ('cand', 128, 'mtp8', 'solo', 0, 'A'), ('cand', 128, 'mtp8', 'solo', 0, 'B')),
    ('AA_cand_solo_mtp8_e128_det1', ('cand', 128, 'mtp8', 'solo', 1, 'A'), ('cand', 128, 'mtp8', 'solo', 1, 'B')),
    ('AA_cand_solo_df2t8_e128_det0', ('cand', 128, 'df2t8', 'solo', 0, 'A'), ('cand', 128, 'df2t8', 'solo', 0, 'B')),
    ('AA_base_solo_s0_e128_det0', ('base', 128, 's0', 'solo', 0, 'A'), ('base', 128, 's0', 'solo', 0, 'B')),
    ('AA_base_batch_mtp8_e128', ('base', 128, 'mtp8', 'batch', 0, 'A'), ('base', 128, 'mtp8', 'batch', 0, 'B')),
    ('AA_cand_batch_mtp8_e128', ('cand', 128, 'mtp8', 'batch', 0, 'A'), ('cand', 128, 'mtp8', 'batch', 0, 'B')),
    ('AA_cand_batch_df2t8_e128', ('cand', 128, 'df2t8', 'batch', 0, 'A'), ('cand', 128, 'df2t8', 'batch', 0, 'B')),
    ('X_batch_mtp8_e128_cand_vs_base', ('base', 128, 'mtp8', 'batch', 0, 'A'), ('cand', 128, 'mtp8', 'batch', 0, 'A')),
    ('X_batch_s0_e128_cand_vs_base', ('base', 128, 's0', 'batch', 0, 'B'), ('cand', 128, 's0', 'batch', 0, 'B')),
    ('X_solo_s0_e6300_cand_vs_base', ('base', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 's0', 'solo', 0, 'A')),
    ('X_solo_mtp8_e6300_cand_vs_base', ('base', 6300, 'mtp8', 'solo', 0, 'A'), ('cand', 6300, 'mtp8', 'solo', 0, 'A')),
    ('AA_cand_solo_mtp8_e6300', ('cand', 6300, 'mtp8', 'solo', 0, 'A'), ('cand', 6300, 'mtp8', 'solo', 0, 'B')),
    ('AA_cand_solo_df2t8_e6300', ('cand', 6300, 'df2t8', 'solo', 0, 'A'), ('cand', 6300, 'df2t8', 'solo', 0, 'B')),
    ('L_cand_solo_mtp8_vs_s0_e6300', ('cand', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 'mtp8', 'solo', 0, 'A')),
    ('L_cand_solo_df2t8_vs_s0_e6300', ('cand', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 'df2t8', 'solo', 0, 'A')),
    ('L_base_solo_mtp8_vs_s0_e6300', ('base', 6300, 's0', 'solo', 0, 'A'), ('base', 6300, 'mtp8', 'solo', 0, 'A')),
    ('L_cand_det1_solo_mtp8_vs_s0_e6300', ('cand', 6300, 's0', 'solo', 1, 'A'), ('cand', 6300, 'mtp8', 'solo', 1, 'A')),
    ('L_cand_det1_solo_df2t8_vs_s0_e6300', ('cand', 6300, 's0', 'solo', 1, 'A'), ('cand', 6300, 'df2t8', 'solo', 1, 'A')),
    ('D_cand_solo_s0_e6300_det1_vs_det0', ('cand', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 's0', 'solo', 1, 'A')),
    ('L_champ_solo_df2t8_vs_s0_e6300', ('champ', 6300, 's0', 'solo', 0, 'A'), ('champ', 6300, 'df2t8', 'solo', 0, 'A')),
    ('NOTE_solo_s0_e6300_cand_vs_champ', ('champ', 6300, 's0', 'solo', 0, 'A'), ('cand', 6300, 's0', 'solo', 0, 'A')),
    ('X_batch_s0_e5600_cand_vs_base', ('base', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 's0', 'batch', 0, 'A')),
    ('AA_cand_batch_s0_e5600', ('cand', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 's0', 'batch', 0, 'B')),
    ('X_batch_mtp8_e5600_cand_vs_base', ('base', 5600, 'mtp8', 'batch', 0, 'A'), ('cand', 5600, 'mtp8', 'batch', 0, 'A')),
    ('L_cand_batch_mtp8_vs_s0_e5600', ('cand', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 'mtp8', 'batch', 0, 'A')),
    ('L_cand_batch_df2t8_vs_s0_e5600', ('cand', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 'df2t8', 'batch', 0, 'A')),
    ('AA_cand_batch_df2t8_e5600', ('cand', 5600, 'df2t8', 'batch', 0, 'A'), ('cand', 5600, 'df2t8', 'batch', 0, 'B')),
    ('NOTE_batch_s0_e5600_cand_vs_champ', ('champ', 5600, 's0', 'batch', 0, 'A'), ('cand', 5600, 's0', 'batch', 0, 'A')),
]
comps = [pg.cmp(n, R.get(a), R.get(b)) for n, a, b in P]
json.dump(dict(authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
               runs={r['tag']: {k: v for k, v in r.items() if k != 'output_ids'} for k, r in R.items() if k in ARMS},
               comparisons=comps), open(pg.LOGS / 'parity2-summary.json', 'w'), indent=2)
with open(pg.LOGS / 'parity2-ids.jsonl', 'w') as f:
    for k in ARMS:
        f.write(json.dumps(dict(tag=R[k]['tag'], output_ids=R[k]['output_ids'])) + '\n')
print('PARITY2_DONE', flush=True)
