"""Internal run cold 8K ABBA (ref/cand/cand/ref) at c=1,4,8 on RTX 5060 Ti box (16 GB low-cache).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import csv
import json
import pathlib
import statistics
import subprocess
import sys

ROOT = pathlib.Path('<work>/runs/basalt-16gb-wave8-champion-6fea4593')
LOGS = ROOT / 'logs'
BINS = {
    'A': '/cas/41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463/basalt',  # ref 6bd4e414
    'B': '/cas/13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05/basalt',  # cand 6fea4593
}
# Cells: (drafter, c, slots)
CELLS = [
    ('spec0', 1, 7000),
    ('dflash2_ext', 1, 6300),
    ('dflash2_ext', 4, 6200),
    ('dflash2_ext', 8, 5600),
]
FIXTURES = ['code', 'structured', 'technical-prose']
CTX, NEW = '8192', '400'
CRASH = ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'illegal memory', 'out of memory', 'CUDA_ERROR')


def run_one(tag, arm, drafter, c, slots, fixture):
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(
            ['./run-docker.sh', 'measure62.py', tag, CTX, NEW, drafter, str(slots), fixture, BINS[arm], str(c)],
            cwd=ROOT,
        ).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else {}
    txt = ''.join(
        (LOGS / f'{tag}.{e}').read_text(errors='replace')
        for e in ('error', 'engine')
        if (LOGS / f'{tag}.{e}').exists()
    )
    frees, useds, pwrs, pl = [], [], [], None
    gp = LOGS / f'{tag}.gpu'
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            try:
                frees.append(int(float(row[1])))
                useds.append(int(float(row[2])))
                pwrs.append(float(row[4]))
                pl = row[6].strip()
            except (ValueError, IndexError):
                pass
    out = d.pop('output_ids', None)
    d.update(
        tag=tag, arm=arm, drafter=drafter, c=c, slots=slots, fixture=fixture, rc=rc,
        min_free_mib=min(frees) if frees else None,
        peak_used_mib=max(useds) if useds else None,
        max_power_w=max(pwrs) if pwrs else None,
        power_limit_w=pl,
        crashed=any(w in txt for w in CRASH),
        vault_unchanged=(
            (LOGS / f'{tag}.vault.before').read_bytes() == (LOGS / f'{tag}.vault.after').read_bytes()
            if (LOGS / f'{tag}.vault.after').exists()
            else None
        ),
        err_tail=[l[:240] for l in txt.splitlines()[-5:]] if rc else [],
    )
    d['ok'] = rc == 0 and d.get('decode_tps') is not None and not d['crashed'] and not d.get('preempted')
    print(
        f"{'OK' if d['ok'] else 'FAIL':4s} {tag:42s} dec={d.get('decode_tps') or -1:7.2f} e2e={d.get('e2e_tps') or -1:7.2f} "
        f"acc={d.get('drafts_accepted',0)}/{d.get('drafts_offered',0)} out={d.get('total_output_tokens')} "
        f"free={d['min_free_mib']} pwr={d['power_limit_w']} rc={rc}",
        flush=True,
    )
    with open(LOGS / 'abba-output-ids.jsonl', 'a') as f:
        f.write(json.dumps(dict(tag=tag, output_ids=out)) + '\n')
    d['_ids'] = out
    return d


def main():
    results = {}
    for drafter, c, slots in CELLS:
        for fixture in FIXTURES:
            name = f'{drafter}-c{c}-S{slots}-{fixture}'
            rs = [run_one(f'abba-{name}-{arm}{i}', arm, drafter, c, slots, fixture) for i, arm in enumerate('ABBA')]
            A = [r for r in rs if r['arm'] == 'A' and r['ok']]
            B = [r for r in rs if r['arm'] == 'B' and r['ok']]
            cand_rep = (len(B) == 2 and B[0]['_ids'] == B[1]['_ids'])
            ref_rep = (len(A) == 2 and A[0]['_ids'] == A[1]['_ids'])
            cell = dict(
                drafter=drafter, c=c, slots=slots, fixture=fixture,
                ref_ok=len(A), cand_ok=len(B),
                ref_repeatable=ref_rep, cand_repeatable=cand_rep,
                runs=[{k: v for k, v in r.items() if k != '_ids'} for r in rs],
            )
            if len(A) == 2:
                cell['ref_dec_tps'] = statistics.mean(r['decode_tps'] for r in A)
                cell['ref_e2e_tps'] = statistics.mean(r['e2e_tps'] for r in A)
            if len(B) == 2:
                cell['cand_dec_tps'] = statistics.mean(r['decode_tps'] for r in B)
                cell['cand_e2e_tps'] = statistics.mean(r['e2e_tps'] for r in B)
            if len(A) == 2 and len(B) == 2:
                cell['delta_dec_pct'] = 100.0 * (cell['cand_dec_tps'] / cell['ref_dec_tps'] - 1.0)
                cell['delta_e2e_pct'] = 100.0 * (cell['cand_e2e_tps'] / cell['ref_e2e_tps'] - 1.0)
                print(
                    f"CELL {name:34s} ref={cell['ref_dec_tps']:7.2f}/{cell['ref_e2e_tps']:6.2f} "
                    f"cand={cell['cand_dec_tps']:7.2f}/{cell['cand_e2e_tps']:6.2f} "
                    f"dDec={cell['delta_dec_pct']:+6.2f}% dE2E={cell['delta_e2e_pct']:+6.2f}% "
                    f"repA={ref_rep} repB={cand_rep}",
                    flush=True,
                )
            elif len(B) == 2:
                print(
                    f"CELL {name:34s} ref=FAIL({len(A)}/2) cand={cell['cand_dec_tps']:7.2f}/{cell['cand_e2e_tps']:6.2f} repB={cand_rep}",
                    flush=True,
                )
            results[name] = cell
            (LOGS / 'abba-8192-summary.json').write_text(json.dumps(dict(
                authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],
                candidate_commit='6fea45931921c69e71ea48935dcafc3044f28420',
                reference_commit='6bd4e4148035c62dc48501e44976f39dec952ab3',
                ctx=int(CTX), new=int(NEW),
                cells=results,
            ), indent=2) + '\n')
    print('ABBA62_DONE', flush=True)


if __name__ == '__main__':
    main()
