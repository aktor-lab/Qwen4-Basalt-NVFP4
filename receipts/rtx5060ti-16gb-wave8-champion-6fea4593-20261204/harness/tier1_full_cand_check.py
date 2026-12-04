"""Item #62 Tier-1 full parity check for candidate 6fea4593 (S6300 solo+zeroslot, S128/S5600 c=4 batch, ref S6300 comparison).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path('/home/lasse/runs/basalt-16gb-wave8-champion-6fea4593')
LOGS = ROOT / 'logs'
REF_BIN = '/cas/41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463/basalt'
CAND_BIN = '/cas/13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05/basalt'
BINS = {'ref': REF_BIN, 'cand': CAND_BIN}
EXP_FIXED = 'a3b_down_stream_min=65,df2_max_t=8'
CRASH = ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'out of memory', 'CUDA_ERROR', 'illegal memory')


def run_solo(role, slots, mode, drafter, det=1, rep=''):
    suf = f'-{rep}' if rep else ''
    tag = f't1-{role}-S{slots}-{mode}-{drafter}-det{det}{suf}'
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(
            ['./run-docker.sh', 'parity_worker.py', tag, BINS[role], str(slots), mode, str(det), drafter, EXP_FIXED],
            cwd=ROOT,
        ).returncode
    return collect(tag, role, slots, mode, drafter, det, rc, 6 if mode == 'zeroslot' else 3)


def run_batch(role, slots, drafter, rep):
    tag = f't1-{role}-S{slots}-batch-{drafter}-{rep}'
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(
            ['./run-docker.sh', 'parity_batch_worker.py', tag, BINS[role], str(slots), drafter, EXP_FIXED],
            cwd=ROOT,
        ).returncode
    return collect(tag, role, slots, 'batch', drafter, 0, rc, 4)


def collect(tag, role, slots, mode, drafter, det, rc, expected_n):
    jp = LOGS / f'{tag}.json'
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = ''.join(
        (LOGS / f'{tag}.{e}').read_text(errors='replace') + '\n'
        for e in ('err', 'error')
        if (LOGS / f'{tag}.{e}').exists()
    )
    crashed = any(w in txt for w in CRASH)
    out = d.get('output_ids') if d else None
    complete = (
        rc == 0
        and not crashed
        and isinstance(out, list)
        and len(out) == expected_n
        and all(0 < len(r) <= 128 for r in out)
    )
    hits = [tuple(map(int, m)) for m in re.findall(r'decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)', txt)]
    lookups = sum(b for _, b in hits)
    nhits = sum(a for a, _ in hits)
    acc = [tuple(map(int, m)) for m in re.findall(r'drafts accepted (\d+) of (\d+)', txt)]
    gp = LOGS / f'{tag}.gpu'
    rows = [l.split(',') for l in gp.read_text().splitlines() if l.count(',') >= 6] if gp.exists() else []
    res = dict(
        tag=tag, role=role, slots=slots, mode=mode, drafter=drafter, det=det, exp=EXP_FIXED,
        rc=rc, crashed=crashed, complete=complete,
        decode_lookups=lookups, decode_hits=nhits, decode_misses=lookups - nhits,
        drafts_accepted=sum(a for a, _ in acc) if acc else 0,
        drafts_offered=sum(b for _, b in acc) if acc else 0,
        min_free_mib=min(int(float(r[1])) for r in rows) if rows else None,
        power_limit_w=rows[0][6].strip() if rows else None,
        vault_unchanged=(
            (LOGS / f'{tag}.vault.before').read_bytes() == (LOGS / f'{tag}.vault.after').read_bytes()
            if (LOGS / f'{tag}.vault.after').exists()
            else None
        ),
        output_ids=out,
        err_tail=txt.splitlines()[-8:] if not complete else [],
    )
    print(
        f"{'OK' if complete else 'FAIL':4s} {tag:44s} rc={rc} misses={res['decode_misses']}/{lookups} "
        f"acc={res['drafts_accepted']}/{res['drafts_offered']} free={res['min_free_mib']} vault={res['vault_unchanged']}",
        flush=True,
    )
    if not complete:
        for line in res['err_tail']:
            print('  ERR:', line, flush=True)
    return res


def cmp_out(name, a, b):
    if not a or not b or not a.get('complete') or not b.get('complete'):
        print(f'CMP  {name:52s} PASS=False incomplete', flush=True)
        return dict(name=name, a=a and a['tag'], b=b and b['tag'], passed=False, reason='incomplete_or_crashed')
    oa, ob = a['output_ids'], b['output_ids']
    diffs = [next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2))) for r1, r2 in zip(oa, ob)]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(oa, ob))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    ok = diffs == [None] * len(oa)
    print(f'CMP  {name:52s} PASS={str(ok):5s} matched={matched}/{total} first_diff={diffs}', flush=True)
    return dict(name=name, a=a['tag'], b=b['tag'], passed=ok, matched=matched, total=total, first_diff=diffs)


def cmp_rep(name, r):
    if not r or not r.get('complete'):
        return dict(name=name, tag=r and r['tag'], passed=False, reason='incomplete')
    o = r['output_ids']
    first, second = o[:3], o[3:]
    diffs = [next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2))) for r1, r2 in zip(first, second)]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(first, second))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(first, second))
    ok = diffs == [None] * 3
    print(f'REP  {name:52s} PASS={str(ok):5s} matched={matched}/{total} first_diff={diffs}', flush=True)
    return dict(name=name, tag=r['tag'], passed=ok, matched=matched, total=total, first_diff=diffs)


def main():
    runs, comps = {}, []
    def save(r):
        runs[r['tag']] = r
        return r

    print('\n=== S6300 SOLO + ZEROSLOT (det=1 & det=0) ===', flush=True)
    rs0 = save(run_solo('ref', 6300, 'solo', 'spec0', det=1))
    rdf = save(run_solo('ref', 6300, 'solo', 'dflash2_ext', det=1))
    cs0 = save(run_solo('cand', 6300, 'solo', 'spec0', det=1))
    cdf = save(run_solo('cand', 6300, 'solo', 'dflash2_ext', det=1))
    cs0_d0 = save(run_solo('cand', 6300, 'solo', 'spec0', det=0, rep='A'))
    cdf_d0_a = save(run_solo('cand', 6300, 'solo', 'dflash2_ext', det=0, rep='A'))
    cdf_d0_b = save(run_solo('cand', 6300, 'solo', 'dflash2_ext', det=0, rep='B'))
    cz_s0 = save(run_solo('cand', 6300, 'zeroslot', 'spec0', det=1))
    cz_df = save(run_solo('cand', 6300, 'zeroslot', 'dflash2_ext', det=1))

    comps.append(cmp_out('S6300 solo ref dflash2_ext vs ref spec0 (det1)', rs0, rdf))
    comps.append(cmp_out('S6300 solo cand spec0 vs ref spec0 (det1)', rs0, cs0))
    comps.append(cmp_out('S6300 solo cand dflash2_ext vs cand spec0 (det1)', cs0, cdf))
    comps.append(cmp_out('S6300 solo cand dflash2_ext vs cand spec0 (det0)', cs0_d0, cdf_d0_a))
    comps.append(cmp_out('S6300 solo cand dflash2_ext A/A (det0)', cdf_d0_a, cdf_d0_b))
    comps.append(cmp_rep('S6300 zeroslot cand spec0 repeat[3..5] vs [0..2]', cz_s0))
    comps.append(cmp_rep('S6300 zeroslot cand dflash2_ext repeat[3..5] vs [0..2]', cz_df))

    print('\n=== BATCH c=4 PARITY (S128 and S5600) ===', flush=True)
    for slots in (128, 5600):
        bs0_a = save(run_batch('cand', slots, 'spec0', 'A'))
        bs0_b = save(run_batch('cand', slots, 'spec0', 'B'))
        bdf_a = save(run_batch('cand', slots, 'dflash2_ext', 'A'))
        bdf_b = save(run_batch('cand', slots, 'dflash2_ext', 'B'))
        comps.append(cmp_out(f'S{slots} batch cand spec0 A/A', bs0_a, bs0_b))
        comps.append(cmp_out(f'S{slots} batch cand dflash2_ext A/A', bdf_a, bdf_b))
        comps.append(cmp_out(f'S{slots} batch cand dflash2_ext vs spec0', bs0_a, bdf_a))

    summary = dict(
        authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
        candidate_commit='6fea45931921c69e71ea48935dcafc3044f28420',
        reference_commit='6bd4e4148035c62dc48501e44976f39dec952ab3',
        comparisons=comps,
        runs={k: {kk: vv for kk, vv in v.items() if kk != 'output_ids'} for k, v in runs.items()},
    )
    (LOGS / 'tier1-full-cand-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with open(LOGS / 'tier1-full-cand-ids.jsonl', 'w') as f:
        for k, v in runs.items():
            f.write(json.dumps(dict(tag=k, output_ids=v.get('output_ids'))) + '\n')
    print('FULL_CAND_CHECK_DONE', flush=True)


if __name__ == '__main__':
    main()
