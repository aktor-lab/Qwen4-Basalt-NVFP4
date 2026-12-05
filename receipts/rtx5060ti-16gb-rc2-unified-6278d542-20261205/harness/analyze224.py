"""Internal run two-order analysis (A = RC1 4e74c440, B = Unified RC2 6278d542), pooled over ABA + BAB.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Usage: analyze224.py LOGDIR [CONC] [PREFIXES=aba,bab] > bench224-analysis.json
Per launch: warm = mean of the 3 warm-steady requests; H0 = the cold first request of a fresh process.
  agg_decode = (generated - streams) / (last token - first token); e2e = generated / (submit -> last token);
  stream_decode = sum of per-stream decode rates.
"""
import csv, json, pathlib, statistics as st, sys

L = pathlib.Path(sys.argv[1])
ORDERS = {'aba': ['rc1', 'rc2', 'rc1'], 'bab': ['rc2', 'rc1', 'rc2']}
PREFIXES = (sys.argv[3] if len(sys.argv) > 3 else 'aba,bab').split(',')
K = ('warm_agg_decode', 'warm_stream_decode', 'warm_e2e', 'warm_tail_s', 'warm_ttft_s', 'h0_agg_decode', 'h0_stream_decode',
     'h0_e2e', 'h0_tail_s', 'startup_s')
out = {}
for c in [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '1,4,8').split(',')]:
    rows = []
    for pfx in PREFIXES:
        for i, arm in enumerate(ORDERS[pfx]):
            tag = f'{pfx}-c{c}-{arm}-{i}'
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
                tag=tag, order=pfx, arm=arm, pos=i, startup_s=d['startup_s'],
                h0_agg_decode=d['h0']['agg_decode_tps'], h0_stream_decode=d['h0']['decode_tps'], h0_e2e=d['h0']['e2e_tps'],
                h0_tail_s=d['h0']['decode_tail_s'], h0_stalls=d['h0']['stalls_ge_500ms'],
                warm_agg_decode=st.mean(x['agg_decode_tps'] for x in w), warm_stream_decode=st.mean(x['decode_tps'] for x in w),
                warm_e2e=st.mean(x['e2e_tps'] for x in w), warm_tail_s=st.mean(x['decode_tail_s'] for x in w),
                warm_ttft_s=st.mean(max(x['ttft_s']) for x in w),
                stalls_ge_500ms=d['h0']['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w),
                max_gap_s=max([d['h0']['max_tail_gap_s']] + [x['max_tail_gap_s'] for x in w]),
                drafts_acc=acc, drafts_off=off, accept_pct=100 * acc / off if off else None,
                window_ms=[float(x[2]) for x in win], rows_per_window=[float(x[1]) for x in win],
                dm_device=d['dm_device'], min_free_mib=min(frees) if frees else None, min_root_free_b=min(roots) if roots else None,
                vram_free_loaded=d.get('vram_free_loaded'),
                batch_rows=d['batch_rows'], ids=[d['h0']['output_ids']] + [x['output_ids'] for x in w],
                fallbacks=d['fallback_lines'],
            ))
    if len(rows) < 3 * len(PREFIXES):
        out[f'c{c}'] = dict(incomplete=True, n=len(rows))
        continue
    by = {a: [r for r in rows if r['arm'] == a] for a in ('rc1', 'rc2')}
    m = {}
    for k in K:
        mean = {a: st.mean(r[k] for r in v) for a, v in by.items()}
        med = {a: st.median(r[k] for r in v) for a, v in by.items()}
        m[k] = dict({a: [round(r[k], 3) for r in v] for a, v in by.items()},
                    **{f'{a}_mean': round(x, 3) for a, x in mean.items()},
                    **{f'{a}_median': round(x, 3) for a, x in med.items()},
                    rc2_vs_rc1_pct=round(100 * (mean['rc2'] - mean['rc1']) / mean['rc1'], 2),
                    rc2_vs_rc1_median_pct=round(100 * (med['rc2'] - med['rc1']) / med['rc1'], 2),
                    per_order_pct={pfx: round(100 * (st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'rc2') -
                                                     st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'rc1')) /
                                              st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'rc1'), 2)
                                   for pfx in PREFIXES},
                    rc2_min_gt_rc1_max=min(r[k] for r in by['rc2']) > max(r[k] for r in by['rc1']),
                    rc2_max_lt_rc1_min=max(r[k] for r in by['rc2']) < min(r[k] for r in by['rc1']))
    ids_rc1 = by['rc1'][0]['ids']
    out[f'c{c}'] = dict(
        metrics=m,
        ids_equal_within_rc1=all(r['ids'] == ids_rc1 for r in by['rc1']),
        ids_equal_within_rc2=all(r['ids'] == by['rc2'][0]['ids'] for r in by['rc2']),
        ids_equal_all=all(r['ids'] == ids_rc1 for r in rows),
        streams_diverging_rc2_vs_rc1=sum(a != b for req_a, req_b in zip(by['rc2'][0]['ids'], ids_rc1) for a, b in zip(req_a, req_b)),
        streams_total=sum(len(req) for req in ids_rc1),
        accept={a: [round(r['accept_pct'], 2) if r['accept_pct'] is not None else None for r in v] for a, v in by.items()},
        drafts={a: [f"{r['drafts_acc']:.0f}/{r['drafts_off']:.0f}" for r in v] for a, v in by.items()},
        stalls={a: [r['stalls_ge_500ms'] for r in v] for a, v in by.items()},
        h0_stalls={a: [r['h0_stalls'] for r in v] for a, v in by.items()},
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
    print(c, ' | '.join(f"{k}: rc1={m[k]['rc1_mean']:.2f} rc2={m[k]['rc2_mean']:.2f} ({m[k]['rc2_vs_rc1_pct']:+.2f}%, med {m[k]['rc2_vs_rc1_median_pct']:+.2f}%, orders {m[k]['per_order_pct']})"
                       for k in ('warm_agg_decode', 'warm_e2e', 'h0_agg_decode', 'h0_e2e')),
          'ids_all', o['ids_equal_all'], 'div', o['streams_diverging_rc2_vs_rc1'], '/', o['streams_total'],
          'acc', o['accept'], 'stalls', o['stalls'], 'minfree', o['min_free_mib'], 'root', o['min_root_free_b'], file=sys.stderr)
