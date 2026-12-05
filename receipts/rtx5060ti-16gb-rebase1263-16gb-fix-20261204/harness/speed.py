"""16 GB 8K speed A/B on RTX 5060 Ti box: rebase1263 (40b560297b) vs champion fix-16gb-df2 (4849207c8c), ABBA order.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import csv, json, pathlib, statistics, subprocess

ROOT = pathlib.Path('<work>/runs/basalt-16gb-r1263fix')
LOGS = ROOT / 'logs'
BINS = {'champ': '/work/bins/champ-4849207c8c', 'cand': '/work/bins/fix16gb-19f107de'}
T8 = 'df2_max_t=8,df2_solo_policy=0'


def run(tag, which, ctx, new, spec, slots, fixture, streams, df2_w, expf):
    jp = LOGS / f'{tag}.json'
    cmd = ['./run-measure.sh', tag, str(ctx), str(new), str(spec), str(slots), '8', '0', 'on', fixture, BINS[which],
           str(streams), 'direct', str(df2_w), 'int8', expf]
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else {}
    txt = ''.join((LOGS / f'{tag}.{e}').read_text(errors='replace') for e in ('error', 'engine') if (LOGS / f'{tag}.{e}').exists())
    frees = []
    gp = LOGS / f'{tag}.gpu'
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            try:
                frees.append(int(float(row[1])))
            except (ValueError, IndexError):
                pass
    rootend = (LOGS / f'{tag}.root.end').read_text().split() if (LOGS / f'{tag}.root.end').exists() else []
    out = d.pop('output_ids', None)
    d.pop('args', None)
    d.update(tag=tag, bin=which, ctx=ctx, slots=slots, streams=streams, spec=spec, rc=rc,
             crashed=any(w in txt for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'illegal memory', 'out of memory')),
             min_free_mib=min(frees) if frees else None,
             root_avail_bytes=int(rootend[-1]) if rootend else None,
             out_lens=([len(o) for o in out] if out and isinstance(out[0], list) else (len(out) if out else None)),
             err_tail=[l[:300] for l in txt.splitlines()[-4:]] if rc else [])
    d['ok'] = rc == 0 and d.get('decode_tps') is not None and not d['crashed'] and not d.get('preempted')
    tps = d.get('decode_tps')
    print(f"{'OK' if d['ok'] else 'FAIL':4s} {tag:46s} tps={tps if tps else -1:7.2f} eng={d.get('engine_decode_tps') or -1:7.2f} "
          f"free={d['min_free_mib']} acc={d.get('drafts_accepted')}/{d.get('drafts_offered')} len={d['out_lens']} rc={rc}", flush=True)
    with open(LOGS / 'speed-ids.jsonl', 'a') as f:
        f.write(json.dumps(dict(tag=tag, output_ids=out)) + '\n')
    return d


CELLS = [  # name, ctx, spec, slots, streams, df2_w, exp, fixtures
    ('8k-c1-df2t8', 8192, 8, 6300, 1, 8, T8, ('code', 'technical-prose')),
    ('8k-c1-s0', 8192, 0, 7000, 1, 0, 'none', ('code', 'technical-prose')),
    ('8k-c1-mtp8', 8192, 8, 6400, 1, 0, 'none', ('code', 'technical-prose')),
    ('8k-c4-df2t8', 8192, 8, 6200, 4, 8, T8, ('code', 'technical-prose')),
    ('8k-c4-df2t40', 8192, 8, 6200, 4, 40, 'df2_max_t=40,df2_solo_policy=0', ('code',)),
    ('8k-c8-df2t8', 8192, 8, 5600, 8, 8, T8, ('code',)),
    ('8k-c8-df2t40', 8192, 8, 5600, 8, 40, 'df2_max_t=40,df2_solo_policy=0', ('code',)),
    ('8k-c4-df2t16-e5600-fixchk', 8192, 8, 5600, 4, 16, 'df2_max_t=16,df2_solo_policy=0', ('code',)),
    ('8k-c4-df2t16-e4200-fixchk', 8192, 8, 4200, 4, 16, 'df2_max_t=16,df2_solo_policy=0', ('code',)),
]
summary = {'authors': ['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'], 'cells': {}}
for name, ctx, spec, slots, streams, df2_w, expf, fxs in CELLS:
    runs = []
    for fx in fxs:
        for i, which in enumerate(('champ', 'cand', 'cand', 'champ')):
            runs.append(run(f'cold-{name}-{fx}-{which}-r{i // 2 + 1}', which, ctx, 400, spec, slots, fx, streams, df2_w, expf))
    cell = {'ctx': ctx, 'spec': spec, 'slots': slots, 'streams': streams, 'exp_flags': expf, 'runs': runs}
    for which in BINS:
        ok = [r for r in runs if r['bin'] == which and r['ok']]
        allr = [r for r in runs if r['bin'] == which]
        acc = sum(r.get('drafts_accepted') or 0 for r in ok)
        off = sum(r.get('drafts_offered') or 0 for r in ok)
        ttft = [max(r['ttft_s']) if isinstance(r['ttft_s'], list) else r['ttft_s'] for r in ok]
        cell[which] = {
            'ok_runs': len(ok), 'total_runs': len(allr),
            'mean_decode_tps': round(statistics.mean(r['decode_tps'] for r in ok), 2) if ok else None,
            'min_decode_tps': round(min(r['decode_tps'] for r in ok), 2) if ok else None,
            'max_decode_tps': round(max(r['decode_tps'] for r in ok), 2) if ok else None,
            'mean_engine_decode_tps': round(statistics.mean(r['engine_decode_tps'] for r in ok), 2) if ok else None,
            'mean_ttft_s': round(statistics.mean(ttft), 3) if ok else None,
            'acceptance_pct': round(100 * acc / off, 2) if off else None,
            'min_free_mib': min((r['min_free_mib'] for r in allr if r['min_free_mib'] is not None), default=None),
        }
    a, b = cell['champ']['mean_decode_tps'], cell['cand']['mean_decode_tps']
    cell['delta_pct'] = round(100 * (b / a - 1), 2) if a and b else None
    print(f"CELL {name:28s} champ={a} cand={b} delta={cell['delta_pct']}%", flush=True)
    summary['cells'][name] = cell
    (LOGS / 'speed-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('SPEED_DONE', flush=True)
