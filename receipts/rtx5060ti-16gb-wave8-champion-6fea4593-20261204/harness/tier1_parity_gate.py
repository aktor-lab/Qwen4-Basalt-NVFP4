"""Internal run Tier-1 exact greedy parity orchestrator on RTX 5060 Ti box (16 GB low-cache).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path('<work>/runs/basalt-16gb-wave8-champion-6fea4593')
LOGS = ROOT / 'logs'
REF_BIN = '/cas/41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463/basalt'
CAND_BIN = '/cas/13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05/basalt'
BINS = {'ref': REF_BIN, 'cand': CAND_BIN}
EXP_FIXED = 'a3b_down_stream_min=65,df2_max_t=8'
CRASH = ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'out of memory', 'CUDA_ERROR', 'illegal memory')


def run_one(role, slots, mode, drafter, det=1):
    tag = f't1-{role}-S{slots}-{mode}-{drafter}-det{det}'
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(
            ['./run-docker.sh', 'parity_worker.py', tag, BINS[role], str(slots), mode, str(det), drafter, EXP_FIXED],
            cwd=ROOT,
        ).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = ''.join(
        (LOGS / f'{tag}.{e}').read_text(errors='replace') + '\n'
        for e in ('err', 'error')
        if (LOGS / f'{tag}.{e}').exists()
    )
    crashed = any(w in txt for w in CRASH)
    out = d.get('output_ids') if d else None
    expected_n = 6 if mode == 'zeroslot' else 3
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
        tag=tag,
        role=role,
        slots=slots,
        mode=mode,
        drafter=drafter,
        det=det,
        exp=EXP_FIXED,
        rc=rc,
        crashed=crashed,
        complete=complete,
        decode_lookups=lookups,
        decode_hits=nhits,
        decode_misses=lookups - nhits,
        drafts_accepted=sum(a for a, _ in acc) if acc else 0,
        drafts_offered=sum(b for _, b in acc) if acc else 0,
        expert_cache_lines=sorted(set(re.findall(r'.*expert cache \d+ slots.*', txt)))[:4],
        drafter_lines=sorted(set(re.findall(r'.*(?:dflash|DFlash|drafter|MTP|mtp).*', txt)))[:8],
        min_free_mib=min(int(float(r[1])) for r in rows) if rows else None,
        power_limit_w=rows[0][6].strip() if rows else None,
        vault_unchanged=(
            (LOGS / f'{tag}.vault.before').read_bytes() == (LOGS / f'{tag}.vault.after').read_bytes()
            if (LOGS / f'{tag}.vault.after').exists()
            else None
        ),
        output_ids=out,
        err_tail=txt.splitlines()[-10:] if not complete else [],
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


def cmp_outputs(name, a, b):
    if not a or not b or not a.get('complete') or not b.get('complete'):
        print(f'CMP  {name:52s} PASS=False incomplete', flush=True)
        return dict(name=name, a=a and a['tag'], b=b and b['tag'], passed=False, reason='incomplete_or_crashed')
    oa, ob = a['output_ids'], b['output_ids']
    diffs = []
    for r1, r2 in zip(oa, ob):
        d = next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2)))
        diffs.append(d)
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(oa, ob))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    ok = diffs == [None] * len(oa)
    print(f'CMP  {name:52s} PASS={str(ok):5s} matched={matched}/{total} first_diff={diffs}', flush=True)
    return dict(name=name, a=a['tag'], b=b['tag'], passed=ok, matched=matched, total=total, first_diff=diffs)


def cmp_zeroslot_repeat(name, r):
    if not r or not r.get('complete'):
        return dict(name=name, tag=r and r['tag'], passed=False, reason='incomplete')
    o = r['output_ids']
    first, second = o[:3], o[3:]
    diffs = [
        next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2)))
        for r1, r2 in zip(first, second)
    ]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(first, second))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(first, second))
    ok = diffs == [None] * 3
    print(f'REP  {name:52s} PASS={str(ok):5s} matched={matched}/{total} first_diff={diffs}', flush=True)
    return dict(name=name, tag=r['tag'], passed=ok, matched=matched, total=total, first_diff=diffs)


def main():
    runs = {}
    comps = []
    all_passed = True

    for slots in (128, 6300):
        print(f'\n=== SLOTS={slots} ===', flush=True)
        # 1. --spec 0 (solo)
        ref_s0 = run_one('ref', slots, 'solo', 'spec0')
        cand_s0 = run_one('cand', slots, 'solo', 'spec0')
        runs[ref_s0['tag']] = ref_s0
        runs[cand_s0['tag']] = cand_s0
        c = cmp_outputs(f'S{slots} solo spec0: cand vs ref', ref_s0, cand_s0)
        comps.append(c)
        if not c['passed']:
            all_passed = False

        # 2. explicit --dflash2 /dflash2 (solo)
        ref_df2 = run_one('ref', slots, 'solo', 'dflash2_ext')
        cand_df2 = run_one('cand', slots, 'solo', 'dflash2_ext')
        runs[ref_df2['tag']] = ref_df2
        runs[cand_df2['tag']] = cand_df2
        c1 = cmp_outputs(f'S{slots} solo dflash2_ext: cand vs ref', ref_df2, cand_df2)
        c2 = cmp_outputs(f'S{slots} solo dflash2_ext vs cand spec0', cand_s0, cand_df2)
        comps.extend([c1, c2])
        if not (c1['passed'] and c2['passed']):
            all_passed = False

        # 3. --drafter dflash2 (solo)
        ref_dr = run_one('ref', slots, 'solo', 'drafter_df2')
        cand_dr = run_one('cand', slots, 'solo', 'drafter_df2')
        runs[ref_dr['tag']] = ref_dr
        runs[cand_dr['tag']] = cand_dr
        c3 = cmp_outputs(f'S{slots} solo drafter_df2: cand vs ref', ref_dr, cand_dr)
        comps.append(c3)
        if not c3['passed']:
            all_passed = False

        # 4. --drafter dflash2 --dflash2 /dflash2 (solo)
        ref_dre = run_one('ref', slots, 'solo', 'drafter_df2_ext')
        cand_dre = run_one('cand', slots, 'solo', 'drafter_df2_ext')
        runs[ref_dre['tag']] = ref_dre
        runs[cand_dre['tag']] = cand_dre
        c4 = cmp_outputs(f'S{slots} solo drafter_df2_ext: cand vs ref', ref_dre, cand_dre)
        c5 = cmp_outputs(f'S{slots} solo drafter_df2_ext vs cand spec0', cand_s0, cand_dre)
        comps.extend([c4, c5])
        if not (c4['passed'] and c5['passed']):
            all_passed = False

        # 5. Consecutive pos-0 zero_slot requests on conv/struct/prose (6 requests in 1 process)
        for dm in ('spec0', 'dflash2_ext', 'drafter_df2'):
            rz = run_one('ref', slots, 'zeroslot', dm)
            cz = run_one('cand', slots, 'zeroslot', dm)
            runs[rz['tag']] = rz
            runs[cz['tag']] = cz
            cz_cmp = cmp_outputs(f'S{slots} zeroslot {dm}: cand vs ref', rz, cz)
            cz_rep = cmp_zeroslot_repeat(f'S{slots} zeroslot {dm}: cand repeat[3..5] vs [0..2]', cz)
            comps.extend([cz_cmp, cz_rep])
            if not (cz_cmp['passed'] and cz_rep['passed']):
                all_passed = False

        if not all_passed:
            print(f'FAIL-CLOSED after SLOTS={slots}', flush=True)
            break

    summary = dict(
        authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
        candidate_commit='6fea45931921c69e71ea48935dcafc3044f28420',
        candidate_sha256='13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05',
        reference_commit='6bd4e4148035c62dc48501e44976f39dec952ab3',
        reference_sha256='41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463',
        passed=all_passed,
        comparisons=comps,
        runs={k: {kk: vv for kk, vv in v.items() if kk != 'output_ids'} for k, v in runs.items()},
    )
    (LOGS / 'tier1-parity-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    with open(LOGS / 'tier1-output-ids.jsonl', 'w') as f:
        for k, v in runs.items():
            f.write(json.dumps(dict(tag=k, output_ids=v.get('output_ids'))) + '\n')
    print(f'\nTIER1_PARITY_VERDICT={"PASS" if all_passed else "FAIL"}', flush=True)
    sys.exit(0 if all_passed else 1)


if __name__ == '__main__':
    main()
