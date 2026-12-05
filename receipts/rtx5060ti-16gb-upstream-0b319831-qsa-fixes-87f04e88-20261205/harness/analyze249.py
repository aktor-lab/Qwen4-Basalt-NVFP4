"""Internal run two-order analysis on RTX 5060 Ti box (16 GB): A = parent 20031013 (CAS 44a9f3cb, toolchain-matched), B = candidate 87f04e88
(CAS 33f5f8bf), R = 16 GB RC2 champion 6278d542 (CAS a47d58bb). Orders per (slots, c): o1 = A B R B A, o2 = R B A B R.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Usage: analyze249.py LOGDIR [SLOTS=128,256] [CONC=1,8] [ORDERS=o1,o2] > bench249-analysis.json
Per launch: warm = mean of the 3 warm-steady requests; H0 = the cold first request of a fresh process.
  agg_decode = (generated - streams) / (last token - first token); e2e = generated / (submit -> last token).
Separated regression = every candidate launch below every reference launch (no overlap) AND mean delta < -2%.
"""
import csv, json, pathlib, statistics as st, sys

L = pathlib.Path(sys.argv[1])
SLOTS = (sys.argv[2] if len(sys.argv) > 2 else '128,256').split(',')
CONC = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '1,8').split(',')]
PREFIXES = (sys.argv[4] if len(sys.argv) > 4 else 'o1,o2').split(',')
ORDERS = {'o1': ['base', 'cand', 'champ', 'cand', 'base'], 'o2': ['champ', 'cand', 'base', 'cand', 'champ']}
K = ('warm_agg_decode', 'warm_e2e', 'h0_agg_decode', 'h0_e2e', 'warm_ttft_s', 'startup_s')
HIGHER_BETTER = {'warm_agg_decode', 'warm_e2e', 'h0_agg_decode', 'h0_e2e'}


def nvme_gib(tag):
    try:
        b = json.loads((L / f'{tag}.io.before').read_text()); e = json.loads((L / f'{tag}.io.after').read_text())
        return round((e['nvme0n1']['read_sectors'] - b['nvme0n1']['read_sectors']) * 512 / 2**30, 2)
    except Exception:
        return None


def min_memavail(tag):
    vals = [int(f.split('=')[1]) // 1024 for l in (L / f'{tag}.ram').read_text().splitlines() for f in l.split()
            if f.startswith('MemAvailable:=')] if (L / f'{tag}.ram').exists() else []
    return min(vals) if vals else None


def pct(a, b):
    return round(100 * (a - b) / b, 2)


out = {}
for slots in SLOTS:
    for c in CONC:
        rows = []
        for pfx in PREFIXES:
            for i, arm in enumerate(ORDERS[pfx]):
                tag = f'S{slots}-{pfx}-c{c}-{arm}-{i}'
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
                rows.append(dict(
                    tag=tag, order=pfx, arm=arm, pos=i, startup_s=d['startup_s'],
                    h0_agg_decode=d['h0']['agg_decode_tps'], h0_e2e=d['h0']['e2e_tps'],
                    warm_agg_decode=st.mean(x['agg_decode_tps'] for x in w), warm_e2e=st.mean(x['e2e_tps'] for x in w),
                    warm_ttft_s=st.mean(max(x['ttft_s']) for x in w),
                    stalls_ge_500ms=d['h0']['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w),
                    max_gap_s=max([d['h0']['max_tail_gap_s']] + [x['max_tail_gap_s'] for x in w]),
                    accept_pct=round(100 * acc / off, 2) if off else None, drafts=f'{acc:.0f}/{off:.0f}',
                    dm_device=d['dm_device'], min_free_mib=min(frees) if frees else None,
                    min_root_free_b=min(roots) if roots else None, nvme_read_gib=nvme_gib(tag), min_memavail_mib=min_memavail(tag),
                    ids=[d['h0']['output_ids']] + [x['output_ids'] for x in w], fallbacks=d.get('fallback_lines'),
                ))
        need = sum(len(ORDERS[p]) for p in PREFIXES)
        key = f'S{slots}-c{c}'
        if len(rows) < need:
            out[key] = dict(incomplete=True, n=len(rows), need=need)
            continue
        by = {a: [r for r in rows if r['arm'] == a] for a in ('base', 'cand', 'champ')}
        m = {}
        for k in K:
            mean = {a: st.mean(r[k] for r in v) for a, v in by.items()}
            med = {a: st.median(r[k] for r in v) for a, v in by.items()}
            entry = dict({a: [round(r[k], 3) for r in v] for a, v in by.items()},
                         **{f'{a}_mean': round(x, 3) for a, x in mean.items()},
                         **{f'{a}_median': round(x, 3) for a, x in med.items()})
            for ref in ('base', 'champ'):
                lo_c, hi_c = min(r[k] for r in by['cand']), max(r[k] for r in by['cand'])
                lo_r, hi_r = min(r[k] for r in by[ref]), max(r[k] for r in by[ref])
                worse_sep = (hi_c < lo_r) if k in HIGHER_BETTER else (lo_c > hi_r)
                better_sep = (lo_c > hi_r) if k in HIGHER_BETTER else (hi_c < lo_r)
                d_mean = pct(mean['cand'], mean[ref])
                d_bad = -d_mean if k in HIGHER_BETTER else d_mean
                entry[f'cand_vs_{ref}_pct'] = d_mean
                entry[f'cand_vs_{ref}_median_pct'] = pct(med['cand'], med[ref])
                entry[f'cand_vs_{ref}_per_order_pct'] = {
                    pfx: pct(st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == 'cand'),
                             st.mean(r[k] for r in rows if r['order'] == pfx and r['arm'] == ref)) for pfx in PREFIXES}
                entry[f'cand_worse_separated_vs_{ref}'] = worse_sep
                entry[f'cand_better_separated_vs_{ref}'] = better_sep
                entry[f'separated_regression_gt2pct_vs_{ref}'] = bool(worse_sep and d_bad > 2.0)
            m[k] = entry
        ids0 = {a: v[0]['ids'] for a, v in by.items()}
        out[key] = dict(
            slots=int(slots), c=c, metrics=m,
            ids_equal_within={a: all(r['ids'] == ids0[a] for r in v) for a, v in by.items()},
            ids_cand_eq_base=all(r['ids'] == ids0['base'] for r in by['cand']),
            ids_cand_eq_champ=all(r['ids'] == ids0['champ'] for r in by['cand']),
            streams_diverging_cand_vs_base=sum(a != b for qa, qb in zip(ids0['cand'], ids0['base']) for a, b in zip(qa, qb)),
            streams_diverging_cand_vs_champ=sum(a != b for qa, qb in zip(ids0['cand'], ids0['champ']) for a, b in zip(qa, qb)),
            streams_total=sum(len(q) for q in ids0['base']),
            accept={a: [r['accept_pct'] for r in v] for a, v in by.items()},
            stalls={a: [r['stalls_ge_500ms'] for r in v] for a, v in by.items()},
            nvme_read_gib={a: [r['nvme_read_gib'] for r in v] for a, v in by.items()},
            min_free_mib={a: min(r['min_free_mib'] for r in v) for a, v in by.items()},
            min_memavail_mib={a: [r['min_memavail_mib'] for r in v] for a, v in by.items()},
            min_root_free_b=min(r['min_root_free_b'] for r in rows),
            launches=[{k: v for k, v in r.items() if k != 'ids'} for r in rows],
        )
json.dump(out, sys.stdout, indent=2)
print()
for key, o in out.items():
    if o.get('incomplete'):
        print(key, 'INCOMPLETE', o['n'], '/', o['need'], file=sys.stderr)
        continue
    m = o['metrics']
    print(key, ' | '.join(
        f"{k}: P={m[k]['base_mean']:.2f} C={m[k]['cand_mean']:.2f} R={m[k]['champ_mean']:.2f} "
        f"C/P {m[k]['cand_vs_base_pct']:+.2f}% (sepReg {m[k]['separated_regression_gt2pct_vs_base']}) "
        f"C/R {m[k]['cand_vs_champ_pct']:+.2f}% (sepReg {m[k]['separated_regression_gt2pct_vs_champ']})"
        for k in ('warm_agg_decode', 'h0_agg_decode', 'warm_e2e')),
        'ids C=P', o['ids_cand_eq_base'], 'C=R', o['ids_cand_eq_champ'], 'stalls', o['stalls'], 'minfree', o['min_free_mib'],
        file=sys.stderr)
