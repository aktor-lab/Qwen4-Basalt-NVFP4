"""Internal run optbot29 Arm B: Tier-1 greedy parity on RTX 5060 Ti box (16 GB, 128 expert slots, CPU-tier misses).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Oracle: same-candidate host-planned --spec 0 (host_moe_plan=1). Solo runs with --deterministic-parity; batch c=4 runs the
real batched path (--deterministic-parity forces o.batch=0, so it cannot gate batching).
"""
import json, pathlib, re, subprocess, sys

ROOT = pathlib.Path('<work>/runs/basalt-16gb-optbot29')
LOGS = ROOT / 'logs'
ENGINE = '/cas/0f716fe2e9a0ed9a58531b50950d8a0a1f15f303dac62b9a9337ec4b2bb80a87/basalt'
SLOTS = '128'
PIN = 'a3b_down_stream_min=65'
DF2 = 'df2_max_t=16,df2_solo_policy=0'
PLAN = {'H': 'host_moe_plan=1', 'D': 'host_moe_plan=0'}
# name -> (spec, drafter)
SPECS = {'s0': ('0', 'none'), 'mtp8': ('8', 'mtp'), 'df2t16': ('8', 'df2')}


def run(mode, sname, plan, det, rep):
    spec, drafter = SPECS[sname]
    exp = ','.join([PLAN[plan], PIN] + ([DF2] if drafter == 'df2' else []))
    tag = f'B-{mode}-{sname}-{plan}-det{det}-{rep}'
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-identity.sh', 'identity.py', tag, ENGINE, SLOTS, spec, drafter, mode, str(det), exp], cwd=ROOT).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = ''.join((LOGS / f'{tag}.{e}').read_text(errors='replace') + '\n' for e in ('err', 'error') if (LOGS / f'{tag}.{e}').exists())
    crashed = any(w in txt for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'out of memory', 'CUDA_ERROR', 'illegal memory'))
    out = d.get('output_ids') if d else None
    n = 4 if mode == 'batch' else 3
    complete = rc == 0 and not crashed and isinstance(out, list) and len(out) == n and all(0 < len(r) <= 128 for r in out)
    hits = [tuple(map(int, m)) for m in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)]
    lookups = sum(b for _, b in hits); nhits = sum(a for a, _ in hits)
    dm_off = re.findall(r'device-planned MoE tail is off: (.*)', txt)
    gp = LOGS / f'{tag}.gpu'
    rows = [l.split(',') for l in gp.read_text().splitlines() if l.count(',') >= 6] if gp.exists() else []
    res = dict(tag=tag, mode=mode, spec=sname, plan=plan, det=det, exp=exp, rc=rc, crashed=crashed, complete=complete,
               decode_lookups=lookups, decode_hits=nhits, decode_misses=lookups - nhits,
               dm_tail_off_reasons=dm_off, dm_tail_active=(not dm_off) if txt else None,
               windows=sorted(set(re.findall(r'captured the (\d+-token window|batch window for \d+ rows)', txt))),
               serve_lines=re.findall(r'basalt serve: (prompt .*)', txt),
               min_free_mib=min(int(float(r[1])) for r in rows) if rows else None,
               power_limit_w=rows[0][6].strip() if rows else None,
               vault_unchanged=(LOGS / f'{tag}.vault.before').read_bytes() == (LOGS / f'{tag}.vault.after').read_bytes() if (LOGS / f'{tag}.vault.after').exists() else None,
               output_ids=out, err_tail=txt.splitlines()[-8:] if not complete else [])
    print(f"{'OK' if complete else 'FAIL':4s} {tag:34s} rc={rc} misses={res['decode_misses']}/{lookups} dm_off={dm_off[:1]} min_free={res['min_free_mib']}", flush=True)
    return res


def cmp(name, a, b, gating=True):
    if not a or not b or not a['complete'] or not b['complete']:
        print(f"CMP  {name:40s} pass=False incomplete", flush=True)
        return dict(name=name, a=a and a['tag'], b=b and b['tag'], gating=gating, reason='incomplete_or_crashed', **{'pass': False})
    oa, ob = a['output_ids'], b['output_ids']
    diffs = [next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2))) for r1, r2 in zip(oa, ob)]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(oa, ob))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    ok = diffs == [None] * len(oa)
    print(f"CMP  {name:40s} pass={ok!s:5s} matched={matched}/{total} first_diff={diffs}", flush=True)
    return dict(name=name, a=a['tag'], b=b['tag'], gating=gating, matched=matched, total=total, first_diff=diffs, **{'pass': ok})


def main():
    modes = sys.argv[1:] or ['solo', 'batch']
    R, comps = {}, []
    for mode in modes:
        det = 1 if mode == 'solo' else 0
        order = [('s0', 'H', 'A'), ('s0', 'H', 'B'), ('s0', 'D', 'A'), ('mtp8', 'H', 'A'), ('mtp8', 'D', 'A'), ('df2t16', 'H', 'A'), ('df2t16', 'D', 'A')]
        for s, p, r in order:
            R[(mode, s, p, r)] = run(mode, s, p, det, r)
            if s == 's0' and p == 'H' and r == 'A' and not R[(mode, s, p, r)]['complete']:
                break
        o = R.get((mode, 's0', 'H', 'A'))
        comps.append(cmp(f'GATE_{mode}_s0_host_AA', o, R.get((mode, 's0', 'H', 'B'))))
        for s, p, _ in order[2:]:
            comps.append(cmp(f'GATE_{mode}_{s}_{"device" if p == "D" else "host"}_vs_s0_host', o, R.get((mode, s, p, 'A'))))
    runs = list(R.values())
    miss_ok = all(r['decode_misses'] > 0 for r in runs if r['complete'])
    gates = [c for c in comps if c['gating']]
    summary = dict(authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'], engine=ENGINE, slots=SLOTS,
                   runs={r['tag']: {k: v for k, v in r.items() if k != 'output_ids'} for r in runs}, comparisons=comps,
                   cpu_tier_misses_all_runs=miss_ok,
                   gate_matched=sum(c.get('matched', 0) for c in gates), gate_total=sum(c.get('total', 0) for c in gates),
                   gate_pass=miss_ok and all(c['pass'] for c in gates), gate_failed=[c['name'] for c in gates if not c['pass']])
    (LOGS / f'gateB-{"-".join(modes)}-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with open(LOGS / f'gateB-{"-".join(modes)}-ids.jsonl', 'w') as f:
        for r in runs:
            f.write(json.dumps(dict(tag=r['tag'], output_ids=r['output_ids'])) + '\n')
    print('GATEB_PASS=', summary['gate_pass'], summary['gate_matched'], '/', summary['gate_total'], 'failed=', summary['gate_failed'], flush=True)


if __name__ == '__main__':
    main()
