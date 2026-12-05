"""Internal run R A B B A R analysis (R = RC1 4e74c440, A = 55cecfda df2_dcut=0, B = 55cecfda df2_dcut=1).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Usage: analyze210.py LOGDIR [CONC] [PREFIXES=rabbar[,baraab]] > bench210-analysis.json
Per launch: warm = mean of the 3 warm-steady requests; H0 = the cold first request.
  agg_decode = (generated - streams) / (last token - first token); e2e = generated / (submit -> last token);
  stream_decode = sum of per-stream decode rates.
"""
import csv, json, pathlib, statistics as st, sys

L = pathlib.Path(sys.argv[1])
ORDERS = {'rabbar': ['rc1', 'dcut0', 'dcut1', 'dcut1', 'dcut0', 'rc1'], 'baraab': ['dcut1', 'dcut0', 'rc1', 'rc1', 'dcut0', 'dcut1']}
PREFIXES = (sys.argv[3] if len(sys.argv) > 3 else 'rabbar').split(',')  # pooled when several
K = ('warm_agg_decode', 'warm_stream_decode', 'warm_e2e', 'warm_tail_s', 'h0_agg_decode', 'h0_stream_decode', 'h0_e2e',
     'h0_tail_s', 'startup_s')
out = {}
for c in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '1,4,8').split(',')]:
    rows = []
    for i, (pfx, arm) in enumerate((p, a) for p in PREFIXES for a in ORDERS[p]):
        tag = f'{pfx}-c{c}-{arm}-{i % 6}'
        p = L / f'{tag}.json'
        if not p.exists() or not p.read_text().strip():
            continue
        d = json.loads(p.read_text())
        frees = []
        for r in csv.reader((L / f'{tag}.gpu').read_text().splitlines()):
            try:
                frees.append(int(float(r[1])))
            except (ValueError, IndexError):
                pass
        roots = [int(x.split()[0]) for x in (L / f'{tag}.root').read_text().split('\n') if x.strip()]
        w = d['warm']
        acc = sum(s['acc'] for s in d['serve']); off = sum(s['off'] for s in d['serve'])
        win = d.get('batch_windows') or []
        rows.append(dict(
            tag=tag, arm=arm, pos=i, startup_s=d['startup_s'],
            h0_agg_decode=d['h0']['agg_decode_tps'], h0_stream_decode=d['h0']['decode_tps'], h0_e2e=d['h0']['e2e_tps'],
            h0_tail_s=d['h0']['decode_tail_s'],
            warm_agg_decode=st.mean(x['agg_decode_tps'] for x in w), warm_stream_decode=st.mean(x['decode_tps'] for x in w),
            warm_e2e=st.mean(x['e2e_tps'] for x in w), warm_tail_s=st.mean(x['decode_tail_s'] for x in w),
            stalls_ge_500ms=d['h0']['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w),
            max_gap_s=max([d['h0']['max_tail_gap_s']] + [x['max_tail_gap_s'] for x in w]),
            drafts_acc=acc, drafts_off=off, accept_pct=100 * acc / off if off else None,
            window_ms=[float(x[2]) for x in win], rows_per_window=[float(x[1]) for x in win],
            dm_device=d['dm_device'], min_free_mib=min(frees) if frees else None, min_root_free_b=min(roots) if roots else None,
            batch_rows=d['batch_rows'], ids=[d['h0']['output_ids']] + [x['output_ids'] for x in w],
            fallbacks=d['fallback_lines'], dcut_lines=d.get('dcut_lines', []),
        ))
    if len(rows) < 6 * len(PREFIXES):
        out[f'c{c}'] = dict(incomplete=True, n=len(rows))
        continue
    by = {a: [r for r in rows if r['arm'] == a] for a in ('rc1', 'dcut0', 'dcut1')}
    m = {}
    for k in K:
        mean = {a: st.mean(r[k] for r in v) for a, v in by.items()}
        m[k] = dict({a: [round(r[k], 3) for r in v] for a, v in by.items()},
                    **{f'{a}_mean': round(x, 3) for a, x in mean.items()},
                    dcut1_vs_dcut0_pct=round(100 * (mean['dcut1'] - mean['dcut0']) / mean['dcut0'], 2),
                    dcut1_vs_rc1_pct=round(100 * (mean['dcut1'] - mean['rc1']) / mean['rc1'], 2),
                    dcut0_vs_rc1_pct=round(100 * (mean['dcut0'] - mean['rc1']) / mean['rc1'], 2),
                    dcut1_min_gt_dcut0_max=min(r[k] for r in by['dcut1']) > max(r[k] for r in by['dcut0']),
                    dcut1_max_lt_dcut0_min=max(r[k] for r in by['dcut1']) < min(r[k] for r in by['dcut0']))
    ids0 = rows[0]['ids']
    out[f'c{c}'] = dict(
        metrics=m, ids_equal_all=all(r['ids'] == ids0 for r in rows),
        accept={a: [round(r['accept_pct'], 2) if r['accept_pct'] is not None else None for r in v] for a, v in by.items()},
        drafts={a: [f"{r['drafts_acc']:.0f}/{r['drafts_off']:.0f}" for r in v] for a, v in by.items()},
        stalls={a: [r['stalls_ge_500ms'] for r in v] for a, v in by.items()},
        min_free_mib={a: min(r['min_free_mib'] for r in v) for a, v in by.items()},
        min_root_free_b=min(r['min_root_free_b'] for r in rows),
        launches=[{k: v for k, v in r.items() if k != 'ids'} for r in rows],
    )
json.dump(out, sys.stdout, indent=2)
print()
for c, o in out.items():
    if o.get('incomplete'):
        print(c, 'INCOMPLETE', o['n'], file=sys.stderr)
        continue
    m = o['metrics']
    print(c, ' '.join(f"{k}: rc1={m[k]['rc1_mean']:.2f} d0={m[k]['dcut0_mean']:.2f} d1={m[k]['dcut1_mean']:.2f} "
                       f"({m[k]['dcut1_vs_dcut0_pct']:+.2f}% vs d0, {m[k]['dcut1_vs_rc1_pct']:+.2f}% vs rc1)"
                       for k in ('warm_agg_decode', 'warm_stream_decode', 'warm_e2e', 'h0_agg_decode', 'h0_e2e')),
          'ids', o['ids_equal_all'], 'acc', o['accept'], 'stalls', o['stalls'], 'minfree', o['min_free_mib'],
          'root', o['min_root_free_b'], file=sys.stderr)
