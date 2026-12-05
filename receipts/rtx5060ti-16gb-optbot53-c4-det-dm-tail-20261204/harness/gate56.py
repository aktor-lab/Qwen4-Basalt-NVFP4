"""Internal run optbot53 Arms B/C: Tier-1 greedy parity on RTX 5060 Ti box (16 GB, CPU-tier misses), candidate 9876d94a.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
usage: gate56.py PHASE SLOTS   PHASE in batchAA | solo | batchspec
  batchAA  : c=4 real BGEN --spec 0, 2 launches host_moe_plan=1 + 2 launches host_moe_plan=0 -> H A/A, D A/A, D vs H (512 each)
  solo     : --deterministic-parity, s0 H A/B + D A/B, then MTP/DFlash2 H and D, all vs s0 H A (384 each)
  batchspec: c=4 real BGEN MTP/DFlash2 H and D vs batchAA s0 H A oracle at the same SLOTS
"""
import json, pathlib, re, subprocess, sys

ROOT = pathlib.Path('<work>/runs/basalt-16gb-optbot53')
LOGS = ROOT / 'logs'
ENGINE = '/cas/9faee67219811a376684c8c1377f00f1d93dd5bab74aed274601930fd3651eea/basalt'
PHASE, SLOTS = sys.argv[1], sys.argv[2]
PIN = 'a3b_down_stream_min=65'
DF2 = 'df2_max_t=16,df2_solo_policy=0'
PLAN = {'H': 'host_moe_plan=1', 'D': 'host_moe_plan=0'}
SPECS = {'s0': ('0', 'none'), 'mtp8': ('8', 'mtp'), 'df2t16': ('8', 'df2')}
CRASH = ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'out of memory', 'CUDA_ERROR', 'illegal memory')


def run(mode, sname, plan, rep):
    det = 1 if mode == 'solo' else 0
    spec, drafter = SPECS[sname]
    exp = ','.join([PLAN[plan], PIN] + ([DF2] if drafter == 'df2' else []))
    tag = f'S{SLOTS}-{mode}-{sname}-{plan}-det{det}-{rep}'
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-identity.sh', 'identity.py', tag, ENGINE, SLOTS, spec, drafter, mode, str(det), exp], cwd=ROOT).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = ''.join((LOGS / f'{tag}.{e}').read_text(errors='replace') + '\n' for e in ('err', 'error') if (LOGS / f'{tag}.{e}').exists())
    crashed = any(w in txt for w in CRASH)
    out = d.get('output_ids') if d else None
    n = 4 if mode == 'batch' else 3
    complete = rc == 0 and not crashed and isinstance(out, list) and len(out) == n and all(0 < len(r) <= 128 for r in out)
    hits = [tuple(map(int, m)) for m in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)]
    lookups = sum(b for _, b in hits); nhits = sum(a for a, _ in hits)
    dm_off = re.findall(r'device-planned MoE tail is off: (.*)', txt)
    dm_on = 'the MoE tail planned on the device' in txt
    seq = [int(x) for x in re.findall(r'captured the batch window for (\d+) rows', txt)]
    gp = LOGS / f'{tag}.gpu'
    rows = [l.split(',') for l in gp.read_text().splitlines() if l.count(',') >= 6] if gp.exists() else []
    res = dict(tag=tag, mode=mode, spec=sname, plan=plan, det=det, slots=int(SLOTS), exp=exp, rc=rc, crashed=crashed, complete=complete,
               decode_lookups=lookups, decode_hits=nhits, decode_misses=lookups - nhits,
               dm_tail_off_reasons=sorted(set(dm_off)), dm_tail_device=dm_on,
               windows=sorted(set(re.findall(r'captured the (\d+-token window|batch window for \d+ rows)', txt))),
               batch_row_width_sequence=seq,
               staging_lines=sorted(set(re.findall(r'.*(?:stag|PCIe|pcie).*', txt)))[:12],
               expert_cache_lines=sorted(set(re.findall(r'.*expert cache \d+ slots.*', txt)))[:4],
               serve_lines=re.findall(r'basalt serve: (prompt .*)', txt),
               min_free_mib=min(int(float(r[1])) for r in rows) if rows else None,
               max_power_w=max(float(r[4]) for r in rows if r[4].strip().replace('.', '').isdigit()) if rows else None,
               power_limit_w=rows[0][6].strip() if rows else None,
               vault_unchanged=(LOGS / f'{tag}.vault.before').read_bytes() == (LOGS / f'{tag}.vault.after').read_bytes() if (LOGS / f'{tag}.vault.after').exists() else None,
               output_ids=out, err_tail=txt.splitlines()[-8:] if not complete else [])
    print(f"{'OK' if complete else 'FAIL':4s} {tag:34s} rc={rc} misses={res['decode_misses']}/{lookups} dm_device={dm_on} off={res['dm_tail_off_reasons'][:1]} min_free={res['min_free_mib']}", flush=True)
    return res


def load(tag):
    for l in (LOGS / 'all-ids.jsonl').read_text().splitlines() if (LOGS / 'all-ids.jsonl').exists() else []:
        r = json.loads(l)
        if r['tag'] == tag:
            return r
    return None


def cmp(name, a, b):
    if not a or not b or not a.get('complete') or not b.get('complete'):
        print(f"CMP  {name:44s} pass=False incomplete", flush=True)
        return dict(name=name, a=a and a['tag'], b=b and b['tag'], reason='incomplete_or_crashed', **{'pass': False})
    oa, ob = a['output_ids'], b['output_ids']
    diffs = [next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2))) for r1, r2 in zip(oa, ob)]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(oa, ob))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    ok = diffs == [None] * len(oa)
    print(f"CMP  {name:44s} pass={ok!s:5s} matched={matched}/{total} first_diff={diffs}", flush=True)
    return dict(name=name, a=a['tag'], b=b['tag'], matched=matched, total=total, first_diff=diffs, **{'pass': ok})


def main():
    R, comps, stop = {}, [], False

    def go(mode, s, p, r):
        nonlocal stop
        if stop:
            return None
        x = run(mode, s, p, r)
        R[x['tag']] = x
        with open(LOGS / 'all-ids.jsonl', 'a') as f:
            f.write(json.dumps({k: x[k] for k in ('tag', 'complete', 'output_ids')}) + '\n')
        if not x['complete']:
            stop = True
        return x

    def gate(name, a, b):
        nonlocal stop
        if stop and (a is None or b is None):
            comps.append(dict(name=name, reason='not_run_after_failure', **{'pass': False}))
            return
        c = cmp(name, a, b)
        comps.append(c)
        if not c['pass']:
            stop = True

    if PHASE == 'batchAA':
        ha = go('batch', 's0', 'H', 'A'); hb = go('batch', 's0', 'H', 'B')
        gate('batch_s0_host_AA', ha, hb)
        da = go('batch', 's0', 'D', 'A'); db = go('batch', 's0', 'D', 'B')
        gate('batch_s0_device_AA', da, db)
        gate('batch_s0_device_vs_host', ha, da)
    elif PHASE == 'solo':
        ha = go('solo', 's0', 'H', 'A'); hb = go('solo', 's0', 'H', 'B')
        gate('solo_s0_host_AA', ha, hb)
        da = go('solo', 's0', 'D', 'A'); db = go('solo', 's0', 'D', 'B')
        gate('solo_s0_device_AA', da, db)
        gate('solo_s0_device_vs_host', ha, da)
        for s in ('mtp8', 'df2t16'):
            for p in 'HD':
                x = go('solo', s, p, 'A')
                gate(f'solo_{s}_{"host" if p == "H" else "device"}_vs_s0_host', ha, x)
    elif PHASE == 'batchspec':
        ha = run('batch', 's0', 'H', 'A')   # reuses the batchAA launch's logs (no new launch when its json exists)
        R[ha['tag']] = ha
        for s in ('mtp8', 'df2t16'):
            for p in 'HD':
                x = go('batch', s, p, 'A')
                gate(f'batch_{s}_{"host" if p == "H" else "device"}_vs_s0_host', ha, x)
    runs = list(R.values())
    miss_ok = bool(runs) and all(r['decode_misses'] > 0 for r in runs if r['complete'])
    summary = dict(authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'], item=56, engine=ENGINE, phase=PHASE, slots=int(SLOTS),
                   runs={r['tag']: {k: v for k, v in r.items() if k != 'output_ids'} for r in runs}, comparisons=comps,
                   cpu_tier_misses_all_runs=miss_ok,
                   gate_matched=sum(c.get('matched', 0) for c in comps), gate_total=sum(c.get('total', 0) for c in comps),
                   gate_pass=miss_ok and not stop and all(c['pass'] for c in comps), gate_failed=[c['name'] for c in comps if not c['pass']])
    (LOGS / f'gate-{PHASE}-S{SLOTS}-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'GATE {PHASE} S{SLOTS} PASS=', summary['gate_pass'], summary['gate_matched'], '/', summary['gate_total'], 'failed=', summary['gate_failed'], flush=True)
    sys.exit(0 if summary['gate_pass'] else 1)


if __name__ == '__main__':
    main()
