"""Internal run A/B/A analysis (A = base 4e74c440 RC1, B = cand 4cec02b5). Equal collaborators: Lasse (Maxrio9) and
Niklas Lenz (Nipale-ai, @niklaslenz_ai). Usage: analyze196.py LOGDIR > aba196-analysis.json
Metrics per launch: warm = mean of 3 warm-steady phases; H0 = cold first request.
  agg_decode = (generated - streams) / (last token - first token); e2e = generated / (submit -> last token);
  stream_decode = sum of per-stream decode rates; tail = decode time after the last stream's first token.
"""
import csv, json, pathlib, statistics as st, sys

L = pathlib.Path(sys.argv[1])
ORDER = sys.argv[2] if len(sys.argv) > 2 else 'aba'
ARMS = ['base', 'cand', 'base'] if ORDER == 'aba' else ['cand', 'base', 'cand']
out = {}
for c in [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,4,8').split(',')]:
    rows = []
    for i, arm in enumerate(ARMS):
        tag = f'{ORDER}-c{c}-{arm}-{i}'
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
        w = d['warm']
        acc = sum(s['acc'] for s in d['serve']); off = sum(s['off'] for s in d['serve'])
        rows.append(dict(
            tag=tag, arm=arm, startup_s=round(d['startup_s'], 2),
            h0_agg_decode=d['h0']['agg_decode_tps'], h0_e2e=d['h0']['e2e_tps'], h0_tail_s=d['h0']['decode_tail_s'],
            warm_agg_decode=st.mean(x['agg_decode_tps'] for x in w), warm_stream_decode=st.mean(x['decode_tps'] for x in w),
            warm_e2e=st.mean(x['e2e_tps'] for x in w), warm_tail_s=st.mean(x['decode_tail_s'] for x in w),
            warm_ttft_max_s=st.mean(max(x['ttft_s']) for x in w),
            stalls_ge_500ms=d['h0']['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w),
            max_gap_s=max([d['h0']['max_tail_gap_s']] + [x['max_tail_gap_s'] for x in w]),
            accept_pct=100 * acc / off if off else None, dm_device=d['dm_device'], min_free_mib=min(frees) if frees else None,
            batch_rows=d['batch_rows'], ids=[d['h0']['output_ids']] + [x['output_ids'] for x in w],
            fallbacks=d['fallback_lines'],
        ))
    if len(rows) < 3:
        out[f'c{c}'] = dict(incomplete=True, n=len(rows)); continue
    a1, b, a2 = rows  # aba: base/cand/base; bab: cand/base/cand
    def cmpm(k):
        o = (a1[k] + a2[k]) / 2
        if ORDER == 'aba':
            base_v, cand_v = o, b[k]
        else:
            base_v, cand_v = b[k], o
        return dict(first=round(a1[k], 3), middle=round(b[k], 3), last=round(a2[k], 3),
                    base=round(base_v, 3), cand=round(cand_v, 3), A_mean=round(base_v, 3), B=round(cand_v, 3),
                    delta_pct=round(100 * (cand_v - base_v) / base_v, 2),
                    outside_A_bracket=not (min(a1[k], a2[k]) <= b[k] <= max(a1[k], a2[k])))
    out[f'c{c}'] = dict(
        metrics={k: cmpm(k) for k in ('h0_agg_decode', 'h0_e2e', 'h0_tail_s', 'warm_agg_decode', 'warm_stream_decode',
                                      'warm_e2e', 'warm_tail_s', 'warm_ttft_max_s', 'startup_s')},
        order=ORDER, ids_equal_B_vs_A1=b['ids'] == a1['ids'], ids_equal_B_vs_A2=b['ids'] == a2['ids'], ids_equal_A1_vs_A2=a1['ids'] == a2['ids'],
        launches=[{k: v for k, v in r.items() if k != 'ids'} for r in rows],
        min_free_mib=min(r['min_free_mib'] for r in rows), min_free_mib_cand=min(r['min_free_mib'] for r in rows if r['arm'] == 'cand'),
    )
json.dump(out, sys.stdout, indent=2)
print()
for c in out:
    o = out[c]
    if o.get('incomplete'):
        print(c, 'INCOMPLETE', file=sys.stderr); continue
    m = o['metrics']
    print(c, ' '.join(f"{k}={m[k]['A_mean']}->{m[k]['B']}({m[k]['delta_pct']:+.2f}%{'*' if m[k]['outside_A_bracket'] else ''})"
                       for k in ('warm_agg_decode', 'warm_e2e', 'h0_agg_decode', 'h0_e2e')),
          f"ids B=A1:{o['ids_equal_B_vs_A1']} B=A2:{o['ids_equal_B_vs_A2']} A1=A2:{o['ids_equal_A1_vs_A2']} minfree={o['min_free_mib']}/{o['min_free_mib_cand']}",
          file=sys.stderr)
