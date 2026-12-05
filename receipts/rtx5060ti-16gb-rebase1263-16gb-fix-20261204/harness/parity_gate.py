"""16 GB low-cache deterministic parity gate: rebase1263 (40b560297b) vs base-af7153c7 on RTX 5060 Ti box.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path('<work>/runs/basalt-16gb-r1263fix')
LOGS = ROOT / 'logs'
BINS = {'base': '/work/bins/base-af7153c7', 'cand': '/work/bins/fix16gb-19f107de', 'champ': '/work/bins/champ-4849207c8c'}
DF2 = 'df2_max_t=8,df2_solo_policy=0'
# name -> (spec, df2_width, exp)
SPECS = {'s0': (0, 0, 'none'), 'mtp8': (8, 0, 'none'), 'df2t8': (8, 8, DF2)}


def run_identity(tag, which, slots, sname, mode, det):
    spec, df2_w, expf = SPECS[sname]
    jp = LOGS / f'{tag}.json'
    if not (jp.exists() and jp.read_text().strip()):
        cmd = ['./run-identity.sh', tag, BINS[which], str(slots), str(spec), 'direct', str(df2_w), mode, '8', '0', str(det), 'int8', expf]
        rc = subprocess.run(cmd, cwd=ROOT).returncode
    else:
        rc = 0
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = ''
    for ext in ('err', 'error'):
        p = LOGS / f'{tag}.{ext}'
        if p.exists():
            txt += p.read_text(errors='replace') + '\n'
    crashed = any(w in txt for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'out of memory', 'CUDA_ERROR'))
    out = d.get('output_ids') if d else None
    n = 4 if mode == 'batch' else 3
    complete = rc == 0 and not crashed and isinstance(out, list) and len(out) == n and all(0 < len(r) <= 128 for r in out)  # Internal run: EOS before 128 allowed; cmp checks lengths
    gp = LOGS / f'{tag}.gpu'
    frees = [int(float(l.split(',')[1])) for l in gp.read_text().splitlines() if l.count(',') >= 5] if gp.exists() else []
    rootend = (LOGS / f'{tag}.root.end').read_text().split() if (LOGS / f'{tag}.root.end').exists() else []
    vb, va = LOGS / f'{tag}.vault.before', LOGS / f'{tag}.vault.after'
    res = dict(tag=tag, bin=which, slots=slots, spec=sname, mode=mode, det=det, rc=rc, crashed=crashed, complete=complete,
               min_free_mib=min(frees) if frees else None,
               root_avail_bytes=int(rootend[-1]) if rootend else None,
               vault_unchanged=vb.exists() and va.exists() and vb.read_bytes() == va.read_bytes(),
               output_ids=out, err_tail=txt.splitlines()[-6:] if not complete else [])
    print(f"{'OK' if complete else 'FAIL':4s} {tag:44s} rc={rc} crash={crashed} min_free={res['min_free_mib']} root={res['root_avail_bytes']}", flush=True)
    return res


def cmp(name, a, b):
    if not a or not b or not a['complete'] or not b['complete']:
        r = dict(name=name, a=a and a['tag'], b=b and b['tag'], **{'pass': False}, reason='incomplete_or_crashed')
        print(f"CMP  {name:46s} pass=False incomplete", flush=True)
        return r
    oa, ob = a['output_ids'], b['output_ids']
    diffs = [next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2))) for r1, r2 in zip(oa, ob)]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(oa, ob))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    ok = diffs == [None] * len(oa)
    print(f"CMP  {name:46s} pass={ok!s:5s} matched={matched}/{total} first_diff={diffs}", flush=True)
    return dict(name=name, a=a['tag'], b=b['tag'], matched=matched, total=total, first_diff=diffs, **{'pass': ok})


def main():
    R = {}
    order = []
    for slots in (128, 256):
        for mode in ('solo', 'batch'):
            for sname in ('s0', 'mtp8', 'df2t8'):
                order.append(('base', slots, sname, mode, 0, 'A'))
                order.append(('cand', slots, sname, mode, 1, 'A'))
                order.append(('cand', slots, sname, mode, 0, 'A'))
            order.append(('cand', slots, 's0', mode, 1, 'B'))
            order.append(('cand', slots, 'df2t8', mode, 1, 'B'))
            order.append(('champ', slots, 's0', mode, 0, 'A'))
    for which, slots, sname, mode, det, rep in order:
        key = (which, slots, sname, mode, det, rep)
        tag = f'id-{which}-{mode}-{sname}-e{slots}-det{det}-{rep}'
        R[key] = run_identity(tag, which, slots, sname, mode, det)
    comps = []
    for slots in (128, 256):
        for mode in ('solo', 'batch'):
            g = lambda w, s, det, rep='A': R.get((w, slots, s, mode, det, rep))
            p = f'{mode}_e{slots}'
            for s in ('s0', 'mtp8', 'df2t8'):
                comps.append(cmp(f'GATE_{p}_{s}_cand-det1_vs_base', g('base', s, 0), g('cand', s, 1)))
                comps.append(cmp(f'GATE_{p}_{s}_cand-det0_vs_base', g('base', s, 0), g('cand', s, 0)))
                comps.append(cmp(f'{p}_{s}_cand_det1_vs_det0', g('cand', s, 1), g('cand', s, 0)))
            comps.append(cmp(f'{p}_s0_cand_det1_AA', g('cand', 's0', 1), g('cand', 's0', 1, 'B')))
            comps.append(cmp(f'{p}_df2t8_cand_det1_AA', g('cand', 'df2t8', 1), g('cand', 'df2t8', 1, 'B')))
            for s in ('mtp8', 'df2t8'):
                comps.append(cmp(f'{p}_{s}_vs_s0_cand_det1', g('cand', 's0', 1), g('cand', s, 1)))
                comps.append(cmp(f'{p}_{s}_vs_s0_base', g('base', 's0', 0), g('base', s, 0)))
            comps.append(cmp(f'NOTE_{p}_s0_cand_vs_champ-9e738488-lineage', g('champ', 's0', 0), g('cand', 's0', 1)))
            comps.append(cmp(f'NOTE_{p}_s0_base_vs_champ-9e738488-lineage', g('champ', 's0', 0), g('base', 's0', 0)))
    summary = dict(
        authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
        bins=BINS,
        runs={r['tag']: {k: v for k, v in r.items() if k != 'output_ids'} for r in R.values()},
        comparisons=comps,
    )
    gates = [c for c in comps if c['name'].startswith('GATE_')]
    summary['gate_pass'] = all(c['pass'] for c in gates)
    summary['gate_matched'] = sum(c.get('matched', 0) for c in gates)
    summary['gate_total'] = sum(c.get('total', 0) for c in gates)
    (LOGS / 'parity-gate-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with open(LOGS / 'parity-ids.jsonl', 'w') as f:
        for r in R.values():
            f.write(json.dumps(dict(tag=r['tag'], output_ids=r['output_ids'])) + '\n')
    print('GATE_PASS=', summary['gate_pass'], summary['gate_matched'], '/', summary['gate_total'], flush=True)


if __name__ == '__main__':
    main()
