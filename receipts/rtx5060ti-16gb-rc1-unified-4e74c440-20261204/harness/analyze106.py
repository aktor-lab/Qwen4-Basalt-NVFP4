"""Internal run Tier-2/3 summary. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import csv, json, pathlib, statistics as st, sys

LOGS = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else 'logs')
mean = lambda xs: st.mean(xs) if xs else None


def launch(tag):
    d = json.loads((LOGS / f'{tag}.json').read_text())
    frees = []
    for row in csv.reader((LOGS / f'{tag}.gpu').read_text().splitlines()):
        try: frees.append(int(float(row[1])))
        except (ValueError, IndexError): pass
    serve = d['serve']
    acc = sum(s['acc'] for s in serve); off = sum(s['off'] for s in serve)
    gen = sum(s['gen'] for s in serve); gen_ms = sum(s['gen_ms'] for s in serve)
    r = dict(tag=tag, startup_s=d['startup_s'],
             cold_dec=d['h0']['agg_decode_tps'], cold_e2e=d['h0']['e2e_tps'], cold_ttft=max(d['h0']['ttft_s']), cold_complete=d['h0']['complete_s'],
             warm_dec=mean([w['agg_decode_tps'] for w in d['warm']]), warm_e2e=mean([w['e2e_tps'] for w in d['warm']]),
             warm_ttft=mean([max(w['ttft_s']) for w in d['warm']]), warm_stream_dec=mean([w['decode_tps'] for w in d['warm']]),
             pp_tps=mean([s['pp_tps'] for s in serve]), accept_pct=100 * acc / off if off else None,
             misses=d['decode_lookups'] - d['decode_hits'], lookups=d['decode_lookups'],
             dm_device=d['dm_device'], dm_off=d['dm_off'], batch_rows=d['batch_rows'], token_windows=d['token_windows'],
             min_free_vram_mib=min(frees) if frees else None, fallbacks=d['fallback_lines'],
             cold_tail_s=d['h0']['complete_s'] - max(d['h0']['ttft_s']), warm_tail_s=sum(w['complete_s'] - max(w['ttft_s']) for w in d['warm']),
             ids=[d['h0']['output_ids']] + [w['output_ids'] for w in d['warm']])
    passes = gen - acc  # one verify window per stream pass: kept = accepted + 1
    r.update(ms_per_window=gen_ms / passes, passes_s=passes / (gen_ms / 1000), kept_per_window=gen / passes)
    if d['streams'] > 1:
        w = d['batch_windows'][-1] if d['batch_windows'] else None
        k = d['batch_kept'][-1] if d['batch_kept'] else None
        if w:
            win_ms, between = float(w[2]), float(w[5])
            r.update(windows=int(w[0]), rows_per_window=float(w[1]), window_ms=win_ms, between_ms=between,
                     batch_ms_per_window=win_ms + between, batch_passes_s=1000 / (win_ms + between))
        if k:
            r.update(slots_per_window=float(k[0]), batch_kept_per_window=float(k[1]), drafts_offered_w=float(k[2]), drafts_accepted_w=float(k[3]))
        if d['batch_cpu']:
            r.update(cpu_experts_per_layer=float(d['batch_cpu'][-1][0]), vram_hits_per_layer=float(d['batch_cpu'][-1][2]))
    return r


KEYS = ['cold_tail_s', 'warm_tail_s', 'startup_s', 'cold_dec', 'cold_e2e', 'cold_ttft', 'warm_dec', 'warm_e2e', 'warm_ttft', 'pp_tps', 'accept_pct',
        'ms_per_window', 'passes_s', 'kept_per_window', 'rows_per_window', 'batch_ms_per_window', 'batch_kept_per_window', 'warm_stream_dec', 'misses', 'min_free_vram_mib', 'cpu_experts_per_layer']
out = {}
for bracket, (a_arm, b_arm) in (('cmp', ('base-D', 'rc-D')), ('cmprev', ('base-D', 'rc-D')), ('plan-df2', ('rc-H', 'rc-D')), ('plan-mtp', ('rc-H', 'rc-D'))):
    for c in (1, 4, 8):
        tags = [p.stem for p in sorted(LOGS.glob(f'{bracket}-c{c}-*.json'))]
        runs = [launch(t) for t in tags if (LOGS / f'{t}.json').read_text().strip()]
        if not runs:
            continue
        A = [r for r in runs if r['tag'].split('-c')[1].split('-', 1)[1][:-1] == a_arm]
        B = [r for r in runs if r['tag'].split('-c')[1].split('-', 1)[1][:-1] == b_arm]
        cell = dict(n=(len(A), len(B)), A_label=a_arm, B_label=b_arm, runs=[{k: v for k, v in r.items() if k != 'ids'} for r in runs])
        for k in KEYS:
            av = [r[k] for r in A if r.get(k) is not None]; bv = [r[k] for r in B if r.get(k) is not None]
            if not av or not bv:
                continue
            if k in ('misses', 'min_free_vram_mib'):
                cell[k] = [min(av), min(bv)] if k == 'min_free_vram_mib' else [mean(av), mean(bv)]
            else:
                cell[k] = [mean(av), mean(bv)]
            if k not in ('misses', 'min_free_vram_mib') and cell[k][0]:
                cell[k + '_delta_pct'] = 100 * (cell[k][1] / cell[k][0] - 1)
        cell['dm_device_B'] = all(r['dm_device'] for r in B)
        cell['dm_device_A'] = all(r['dm_device'] for r in A)
        cell['batch_rows'] = sorted({x for r in runs for x in r['batch_rows']})
        cell['token_windows'] = sorted({x for r in runs for x in r['token_windows']})
        cell['fallbacks'] = sorted({x for r in runs for x in r['fallbacks']})
        cell['cold_ids_equal_all'] = all(r['ids'][0] == runs[0]['ids'][0] for r in runs)
        cell['all_ids_equal_all'] = all(r['ids'] == runs[0]['ids'] for r in runs)
        cell['ids_equal_within_A'] = len(A) == 2 and A[0]['ids'] == A[1]['ids']
        cell['ids_equal_within_B'] = len(B) == 2 and B[0]['ids'] == B[1]['ids']
        out[f'{bracket}-c{c}'] = cell
        f = lambda k: ('%.2f→%.2f (%+.2f%%)' % (cell[k][0], cell[k][1], cell[k + '_delta_pct'])) if k + '_delta_pct' in cell else '-'
        print(f'{bracket}-c{c} n={cell["n"]} cold_tail {f("cold_tail_s")} warm_tail {f("warm_tail_s")} cold_dec {f("cold_dec")} warm_dec {f("warm_dec")} warm_e2e {f("warm_e2e")} '
              f'ms/w {f("ms_per_window")} acc {f("accept_pct")} kept {f("kept_per_window")} dmB={cell["dm_device_B"]} '
              f'rows={cell["batch_rows"]} tw={cell["token_windows"]} miss={cell.get("misses")} minfree={cell.get("min_free_vram_mib")} '
              f'idsA={cell["ids_equal_within_A"]} idsB={cell["ids_equal_within_B"]} all={cell["all_ids_equal_all"]}')
(LOGS / 'abba-summary.json').write_text(json.dumps(out, indent=1) + '\n')
