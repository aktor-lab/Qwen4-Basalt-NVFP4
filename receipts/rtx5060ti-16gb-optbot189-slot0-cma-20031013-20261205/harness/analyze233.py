"""Internal run two-order analysis (A = baseline 54714cdb, B = candidate 20031013), pooled over ABBA + BAAB.
Adds host-RAM telemetry per launch (MemAvailable min, engine VmHWM/VmLck/VmPin max, AnonHugePages, THP/compaction vmstat deltas).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Usage: analyze224.py LOGDIR [CONC] [PREFIXES=aba,bab] > bench224-analysis.json
Per launch: warm = mean of the 3 warm-steady requests; H0 = the cold first request of a fresh process.
  agg_decode = (generated - streams) / (last token - first token); e2e = generated / (submit -> last token);
  stream_decode = sum of per-stream decode rates.
"""
import csv, json, pathlib, statistics as st, sys

L = pathlib.Path(sys.argv[1])
ORDERS = {'abba': ['base', 'cand', 'cand', 'base'], 'baab': ['cand', 'base', 'base', 'cand']}
ORDERS['abba2'], ORDERS['baab2'] = ORDERS['abba'], ORDERS['baab']
PREFIXES = (sys.argv[3] if len(sys.argv) > 3 else 'abba,baab').split(',')
K = ('warm_agg_decode', 'warm_stream_decode', 'warm_e2e', 'warm_tail_s', 'warm_ttft_s', 'h0_agg_decode', 'h0_stream_decode',
     'h0_e2e', 'h0_tail_s', 'startup_s')
out = {}


def ram_stats(L, tag):
    s = {}
    for l in (L / f'{tag}.ram').read_text().splitlines():
        for f in l.split():
            if '=' in f:
                k, v = f.split('=', 1)
                k = k.rstrip(':')
                if v.isdigit():
                    s.setdefault(k, []).append(int(v))
    b = json.loads((L / f'{tag}.io.before').read_text()); e = json.loads((L / f'{tag}.io.after').read_text())
    vm = {k: e['vmstat'][k] - b['vmstat'].get(k, 0) for k in e.get('vmstat', {})
          if k in ('thp_fault_alloc', 'thp_fault_fallback', 'thp_fault_fallback_charge', 'compact_stall', 'compact_fail', 'compact_success',
                   'allocstall_normal', 'allocstall_movable', 'pgmajfault', 'pswpin', 'pswpout', 'oom_kill', 'thp_collapse_alloc')}
    mib = lambda k, f: (f(s[k]) // 1024) if s.get(k) else None
    return dict(min_memavail_mib=mib('MemAvailable', min), min_memfree_mib=mib('MemFree', min), max_anon_huge_mib=mib('AnonHugePages', max),
                eng_max_rss_mib=mib('VmRSS', max), eng_hwm_mib=mib('VmHWM', max), eng_max_lck_mib=mib('VmLck', max),
                eng_max_pin_mib=mib('VmPin', max), eng_max_rss_anon_mib=mib('RssAnon', max), eng_max_rss_file_mib=mib('RssFile', max),
                min_swapfree_mib=mib('SwapFree', min), vmstat_delta=vm,
                nvme_read_gib=round((e['nvme0n1']['read_sectors'] - b['nvme0n1']['read_sectors']) * 512 / 2**30, 2))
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
            ram = ram_stats(L, tag)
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
                fallbacks=d['fallback_lines'], ram_lines=d.get('ram_lines'), **ram,
            ))
    if len(rows) < 4 * len(PREFIXES):
        out[f'c{c}'] = dict(incomplete=True, n=len(rows))
        continue
    by = {a: [r for r in rows if r['arm'] == a] for a in ('base', 'cand')}
    m = {}
    for k in K:
        mean = {a: st.mean(r[k] for r in v) for a, v in by.items()}
        med = {a: st.median(r[k] for r in v) for a, v in by.items()}
        m[k] = dict({a: [round(r[k], 3) for r in v] for a, v in by.items()},
                    **{f'{a}_mean': round(x, 3) for a, x in mean.items()},
                    **{f'{a}_median': round(x, 3) for a, x in med.items()},
                    cand_vs_base_pct=round(100 * (mean['cand'] - mean['base']) / mean['base'], 2),
                    cand_vs_base_median_pct=round(100 * (med['cand'] - med['base']) / med['base'], 2),
                    per_order_pct={pfx: round(100 * (st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'cand') -
                                                     st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'base')) /
                                              st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'base'), 2)
                                   for pfx in PREFIXES},
                    cand_min_gt_base_max=min(r[k] for r in by['cand']) > max(r[k] for r in by['base']),
                    cand_max_lt_base_min=max(r[k] for r in by['cand']) < min(r[k] for r in by['base']))
    ids_base = by['base'][0]['ids']
    out[f'c{c}'] = dict(
        metrics=m,
        ids_equal_within_base=all(r['ids'] == ids_base for r in by['base']),
        ids_equal_within_cand=all(r['ids'] == by['cand'][0]['ids'] for r in by['cand']),
        ids_equal_all=all(r['ids'] == ids_base for r in rows),
        streams_diverging_cand_vs_base=sum(a != b for req_a, req_b in zip(by['cand'][0]['ids'], ids_base) for a, b in zip(req_a, req_b)),
        streams_total=sum(len(req) for req in ids_base),
        accept={a: [round(r['accept_pct'], 2) if r['accept_pct'] is not None else None for r in v] for a, v in by.items()},
        drafts={a: [f"{r['drafts_acc']:.0f}/{r['drafts_off']:.0f}" for r in v] for a, v in by.items()},
        stalls={a: [r['stalls_ge_500ms'] for r in v] for a, v in by.items()},
        h0_stalls={a: [r['h0_stalls'] for r in v] for a, v in by.items()},
        min_free_mib={a: min(r['min_free_mib'] for r in v) for a, v in by.items()},
        min_root_free_b=min(r['min_root_free_b'] for r in rows),
        ram={a: {k: [r[k] for r in v] for k in ('min_memavail_mib', 'min_memfree_mib', 'max_anon_huge_mib', 'eng_hwm_mib', 'eng_max_lck_mib',
                                                  'eng_max_pin_mib', 'eng_max_rss_anon_mib', 'min_swapfree_mib', 'nvme_read_gib')} for a, v in by.items()},
        vmstat={a: [r['vmstat_delta'] for r in v] for a, v in by.items()},
        launches=[{k: v for k, v in r.items() if k != 'ids'} for r in rows],
    )
json.dump(out, sys.stdout, indent=2)
print()
for c, o in out.items():
    if o.get('incomplete'):
        print(c, 'INCOMPLETE', o['n'], file=sys.stderr)
        continue
    m = o['metrics']
    print(c, ' | '.join(f"{k}: base={m[k]['base_mean']:.2f} cand={m[k]['cand_mean']:.2f} ({m[k]['cand_vs_base_pct']:+.2f}%, med {m[k]['cand_vs_base_median_pct']:+.2f}%, orders {m[k]['per_order_pct']})"
                       for k in ('warm_agg_decode', 'warm_e2e', 'h0_agg_decode', 'h0_e2e')),
          'ids_all', o['ids_equal_all'], 'div', o['streams_diverging_cand_vs_base'], '/', o['streams_total'],
          'acc', o['accept'], 'stalls', o['stalls'], 'minfree', o['min_free_mib'], 'root', o['min_root_free_b'], file=sys.stderr)
