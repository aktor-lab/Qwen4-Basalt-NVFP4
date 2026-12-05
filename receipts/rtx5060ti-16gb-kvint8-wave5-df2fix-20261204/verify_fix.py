"""Post-fix verification suite for 16 GB partial-residency DFlash2 on RTX 5060 Ti box.
Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import pathlib
import subprocess

ROOT = pathlib.Path('<work>/runs/basalt-16gb-wave6')
LOGS = ROOT / 'logs'
BIN = '/work/bins/fix-16gb-df2'


def run_measure(tag, ctx, new, spec, slots, fixture, streams, df2_w, kv, expf):
    cmd = [
        './run-measure.sh', tag, str(ctx), str(new), str(spec), str(slots),
        '8', '0', 'on', fixture, BIN, str(streams), 'direct', str(df2_w), kv, expf,
    ]
    p = subprocess.run(cmd, cwd=ROOT)
    jp = LOGS / f'{tag}.json'
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    err_txt = (LOGS / f'{tag}.error').read_text(errors='replace') if (LOGS / f'{tag}.error').exists() else ''
    eng_txt = (LOGS / f'{tag}.engine').read_text(errors='replace') if (LOGS / f'{tag}.engine').exists() else ''
    crashed = any(w in (err_txt + eng_txt) for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped'))
    ok = p.returncode == 0 and d is not None and not d.get('error') and not d.get('preempted') and not crashed
    if d is not None:
        d['rc'] = p.returncode
        d['crashed'] = crashed
        d['ok'] = ok
    print(
        f"{'OK' if ok else 'FAIL':4s} {tag:38s} rc={p.returncode} crash={crashed} "
        f"pre={d.get('preempted') if d else None} slots={slots} "
        f"tps={d.get('decode_tps') if d else None} min_free={d.get('min_free_mib') if d else None}",
        flush=True,
    )
    return d


def run_identity(tag, slots, spec, df2_w, mode, det, expf):
    cmd = [
        './run-identity.sh', tag, BIN, str(slots), str(spec),
        'direct', str(df2_w), mode, '8', '0', str(det), 'int8', expf,
    ]
    p = subprocess.run(cmd, cwd=ROOT)
    jp = LOGS / f'{tag}.json'
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    err_txt = (LOGS / f'{tag}.err').read_text(errors='replace') if (LOGS / f'{tag}.err').exists() else ''
    err2_txt = (LOGS / f'{tag}.error').read_text(errors='replace') if (LOGS / f'{tag}.error').exists() else ''
    crashed = any(w in (err_txt + err2_txt) for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped'))
    out_ids = d.get('output_ids') if d else None
    expected_n = 4 if mode == 'batch' else 3
    expected_len = 128
    complete = (
        p.returncode == 0
        and not crashed
        and isinstance(out_ids, list)
        and len(out_ids) == expected_n
        and all(len(row) == expected_len for row in out_ids)
    )
    print(
        f"{'OK' if complete else 'FAIL':4s} {tag:38s} rc={p.returncode} crash={crashed} "
        f"lens={[len(r) for r in out_ids] if out_ids else None}",
        flush=True,
    )
    return {
        'tag': tag,
        'rc': p.returncode,
        'crashed': crashed,
        'complete': complete,
        'output_ids': out_ids,
        'err_tail': (err_txt + '\n' + err2_txt).splitlines()[-8:],
    }


def cmp(name, a, b):
    if not a or not b or not a.get('complete') or not b.get('complete'):
        return {'name': name, 'pass': False, 'reason': 'incomplete_or_crashed'}
    oa, ob = a['output_ids'], b['output_ids']
    diffs = [next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None) for r1, r2 in zip(oa, ob)]
    ok = diffs == [None] * len(oa)
    total_toks = sum(len(r) for r in oa)
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    print(f"CMP  {name:38s} pass={str(ok):5s} matched={matched}/{total_toks} first_diff={diffs}", flush=True)
    return {'name': name, 'pass': ok, 'matched': matched, 'total': total_toks, 'first_diff': diffs}


def main():
    summary = {
        'authors': ['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
        'measure': {},
        'identity': {},
        'comparisons': [],
    }

    # 1. Crash regression & speed sanity
    measure_arms = [
        ('fast-fix-crash-c4-df2t16-e5600', 8192, 64, 8, 5600, 'code', 4, 16, 'int8', 'df2_max_t=16,df2_solo_policy=0'),
        ('fast-fix-crash-c4-df2t16-e4200', 8192, 64, 8, 4200, 'code', 4, 16, 'int8', 'df2_max_t=16,df2_solo_policy=0'),
        ('fast-fix-c1-df2t8-e6300',        8192, 64, 8, 6300, 'code', 1,  8, 'int8', 'df2_max_t=8,df2_solo_policy=0'),
        ('fast-fix-c1-df2t16-e6300',       8192, 64, 8, 6300, 'code', 1, 16, 'int8', 'df2_max_t=16,df2_solo_policy=0'),
        ('fast-fix-c4-df2t8-e6200',        8192, 64, 8, 6200, 'code', 4,  8, 'int8', 'df2_max_t=8,df2_solo_policy=0'),
        ('fast-fix-c4-df2t16-e5800',       8192, 64, 8, 5800, 'code', 4, 16, 'int8', 'df2_max_t=16,df2_solo_policy=0'),
        ('fast-fix-c1-s0-e7000',           8192, 64, 0, 7000, 'code', 1,  0, 'int8', 'none'),
        ('fast-fix-c1-s8-e6400',           8192, 64, 8, 6400, 'code', 1,  0, 'int8', 'none'),
        ('fast-fix-c4-s0-e6800',           8192, 64, 0, 6800, 'code', 4,  0, 'int8', 'none'),
    ]
    for arm in measure_arms:
        summary['measure'][arm[0]] = run_measure(*arm)

    # 2. Full cold parity matrix (Solo 384/384 at e128 + e6300, Batch 512/512 at e5600 + e6000)
    id_arms = [
        # Solo e128
        ('id-solo-s0-e128-A',       128, 0,  0, 'solo', 0, 'none'),
        ('id-solo-s0-e128-B',       128, 0,  0, 'solo', 0, 'none'),
        ('id-solo-df2t8-e128-A',    128, 8,  8, 'solo', 0, 'df2_max_t=8,df2_solo_policy=0'),
        ('id-solo-df2t16-e128-A',   128, 8, 16, 'solo', 0, 'df2_max_t=16,df2_solo_policy=0'),
        # Solo partial-residency optimal (e6300)
        ('id-solo-s0-e6300-A',     6300, 0,  0, 'solo', 0, 'none'),
        ('id-solo-s0-e6300-B',     6300, 0,  0, 'solo', 0, 'none'),
        ('id-solo-df2t8-e6300-A',  6300, 8,  8, 'solo', 0, 'df2_max_t=8,df2_solo_policy=0'),
        ('id-solo-df2t8-e6300-B',  6300, 8,  8, 'solo', 0, 'df2_max_t=8,df2_solo_policy=0'),
        ('id-solo-df2t16-e6300-A', 6300, 8, 16, 'solo', 0, 'df2_max_t=16,df2_solo_policy=0'),
        ('id-solo-df2t16-e6300-B', 6300, 8, 16, 'solo', 0, 'df2_max_t=16,df2_solo_policy=0'),
        # Solo MTP s=8 (det=0 and det=1)
        ('id-solo-mtps8-e6300-det0-A', 6300, 8, 0, 'solo', 0, 'none'),
        ('id-solo-mtps8-e6300-det1-A', 6300, 8, 0, 'solo', 1, 'none'),
        ('id-solo-mtps8-e6300-det1-B', 6300, 8, 0, 'solo', 1, 'none'),
        # Batch 512/512 at safe e5600 (t16, t8, s0), e4200 (t16 low residency), and e6000 (t8, s0)
        ('id-batch-s0-e5600-A',    5600, 0,  0, 'batch', 0, 'none'),
        ('id-batch-s0-e5600-B',    5600, 0,  0, 'batch', 0, 'none'),
        ('id-batch-df2t8-e5600-A', 5600, 8,  8, 'batch', 0, 'df2_max_t=8,df2_solo_policy=0'),
        ('id-batch-df2t16-e5600-A',5600, 8, 16, 'batch', 0, 'df2_max_t=16,df2_solo_policy=0'),
        ('id-batch-df2t16-e5600-B',5600, 8, 16, 'batch', 0, 'df2_max_t=16,df2_solo_policy=0'),
        ('id-batch-df2t16-e4200-A',4200, 8, 16, 'batch', 0, 'df2_max_t=16,df2_solo_policy=0'),
        ('id-batch-s0-e6000-A',    6000, 0,  0, 'batch', 0, 'none'),
        ('id-batch-df2t8-e6000-A', 6000, 8,  8, 'batch', 0, 'df2_max_t=8,df2_solo_policy=0'),
        ('id-batch-df2t8-e6000-B', 6000, 8,  8, 'batch', 0, 'df2_max_t=8,df2_solo_policy=0'),
    ]
    R = {}
    for arm in id_arms:
        res = run_identity(*arm)
        R[arm[0]] = res
        summary['identity'][arm[0]] = {k: v for k, v in res.items() if k != 'output_ids'}
        summary['identity'][arm[0]]['prefix15'] = [r[:15] for r in (res['output_ids'] or [])]

    pairs = [
        # Solo e128
        ('solo_s0_e128_AA',          'id-solo-s0-e128-A',        'id-solo-s0-e128-B'),
        ('solo_df2t8_vs_s0_e128',    'id-solo-s0-e128-A',        'id-solo-df2t8-e128-A'),
        ('solo_df2t16_vs_s0_e128',   'id-solo-s0-e128-A',        'id-solo-df2t16-e128-A'),
        # Solo cross-residency
        ('solo_s0_e128_vs_e6300',    'id-solo-s0-e128-A',        'id-solo-s0-e6300-A'),
        ('solo_df2t8_e128_vs_e6300', 'id-solo-df2t8-e128-A',     'id-solo-df2t8-e6300-A'),
        ('solo_df2t16_e128_vs_e6300','id-solo-df2t16-e128-A',    'id-solo-df2t16-e6300-A'),
        # Solo e6300
        ('solo_s0_e6300_AA',         'id-solo-s0-e6300-A',       'id-solo-s0-e6300-B'),
        ('solo_df2t8_e6300_AA',      'id-solo-df2t8-e6300-A',    'id-solo-df2t8-e6300-B'),
        ('solo_df2t16_e6300_AA',     'id-solo-df2t16-e6300-A',   'id-solo-df2t16-e6300-B'),
        ('solo_df2t8_vs_s0_e6300',   'id-solo-s0-e6300-A',       'id-solo-df2t8-e6300-A'),
        ('solo_df2t16_vs_s0_e6300',  'id-solo-s0-e6300-A',       'id-solo-df2t16-e6300-A'),
        ('solo_mtps8_det0_vs_s0',    'id-solo-s0-e6300-A',       'id-solo-mtps8-e6300-det0-A'),
        ('solo_mtps8_det1_AA',       'id-solo-mtps8-e6300-det1-A', 'id-solo-mtps8-e6300-det1-B'),
        ('solo_mtps8_det1_vs_s0',    'id-solo-s0-e6300-A',       'id-solo-mtps8-e6300-det1-A'),
        # Batch e5600, e4200 & e6000
        ('batch_s0_e5600_AA',        'id-batch-s0-e5600-A',      'id-batch-s0-e5600-B'),
        ('batch_df2t8_vs_s0_e5600',  'id-batch-s0-e5600-A',      'id-batch-df2t8-e5600-A'),
        ('batch_df2t16_e5600_AA',    'id-batch-df2t16-e5600-A',  'id-batch-df2t16-e5600-B'),
        ('batch_df2t16_vs_s0_e5600', 'id-batch-s0-e5600-A',      'id-batch-df2t16-e5600-A'),
        ('batch_df2t16_e4200_vs_s0', 'id-batch-s0-e5600-A',      'id-batch-df2t16-e4200-A'),
        ('batch_s0_e5600_vs_e6000',  'id-batch-s0-e5600-A',      'id-batch-s0-e6000-A'),
        ('batch_df2t8_e6000_AA',     'id-batch-df2t8-e6000-A',   'id-batch-df2t8-e6000-B'),
        ('batch_df2t8_vs_s0_e6000',  'id-batch-s0-e6000-A',      'id-batch-df2t8-e6000-A'),
    ]
    for name, a, b in pairs:
        summary['comparisons'].append(cmp(name, R[a], R[b]))

    (LOGS / 'fix-verify-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    all_pass = all(v and v.get('ok') for v in summary['measure'].values()) and all(c['pass'] for c in summary['comparisons'])
    print('OVERALL_VERIFY_PASS=', all_pass, flush=True)


if __name__ == '__main__':
    main()
