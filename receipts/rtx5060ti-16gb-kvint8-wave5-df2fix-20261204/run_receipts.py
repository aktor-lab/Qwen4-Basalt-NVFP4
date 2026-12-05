"""Cold single-user-turn-v1 400-token receipt runner for RTX 5060 Ti box (RTX 5060 Ti 16 GB).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import argparse
import csv
import gzip
import json
import pathlib
import statistics
import subprocess

ROOT = pathlib.Path('<work>/runs/basalt-16gb-wave6')
LOGS = ROOT / 'logs'
BIN = '/work/bins/fix-16gb-df2'
FIXTURES = ('code', 'technical-prose', 'structured')
EXTENDED_MAP = {
    'code': 'extended-code',
    'technical-prose': 'extended-prose',
    'structured': 'extended-structured',
}


def parse_gpu_csv(tag):
    gp = LOGS / f'{tag}.gpu'
    if not gp.exists():
        return {}
    frees, useds, utils, powers, sms = [], [], [], [], []
    for row in csv.reader(gp.read_text(errors='replace').splitlines()):
        if len(row) >= 6:
            try:
                frees.append(int(float(row[1].strip())))
                useds.append(int(float(row[2].strip())))
                utils.append(float(row[3].strip()))
                powers.append(float(row[4].strip()))
                sms.append(float(row[5].strip()))
            except ValueError:
                pass
    if not frees:
        return {}
    return {
        'min_free_mib': min(frees),
        'peak_used_mib': max(useds),
        'mean_util_gpu_pct': round(statistics.mean(utils), 1),
        'mean_power_w': round(statistics.mean(powers), 2),
        'mean_sm_mhz': round(statistics.mean(sms), 1),
    }


def parse_root_end(tag):
    rp = LOGS / f'{tag}.root.end'
    if not rp.exists():
        return None
    parts = rp.read_text(errors='replace').strip().split()
    return int(parts[-1]) if len(parts) >= 2 and parts[-1].isdigit() else None


def run_once(tag, ctx, new, spec, slots, fixture, streams, df2_w, expf):
    cmd = [
        './run-measure.sh', tag, str(ctx), str(new), str(spec), str(slots),
        '8', '0', 'on', fixture, BIN, str(streams), 'direct', str(df2_w), 'int8', expf,
    ]
    p = subprocess.run(cmd, cwd=ROOT)
    jp = LOGS / f'{tag}.json'
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    err_txt = (LOGS / f'{tag}.error').read_text(errors='replace') if (LOGS / f'{tag}.error').exists() else ''
    eng_txt = (LOGS / f'{tag}.engine').read_text(errors='replace') if (LOGS / f'{tag}.engine').exists() else ''
    crashed = any(w in (err_txt + eng_txt) for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped'))
    gpu = parse_gpu_csv(tag)
    root_avail = parse_root_end(tag)
    vb = (LOGS / f'{tag}.vault.before').read_bytes() if (LOGS / f'{tag}.vault.before').exists() else b''
    va = (LOGS / f'{tag}.vault.after').read_bytes() if (LOGS / f'{tag}.vault.after').exists() else b''
    vault_ok = bool(vb) and vb == va
    if d is None:
        d = {}
    d.update(gpu)
    d['tag'] = tag
    d['rc'] = p.returncode
    d['crashed'] = crashed
    d['vault_unchanged'] = vault_ok
    d['root_avail_bytes'] = root_avail
    min_free = d.get('min_free_mib')
    pre = bool(d.get('preempted'))
    tps = d.get('decode_tps')
    ok = (
        p.returncode == 0
        and tps is not None
        and not d.get('error')
        and not crashed
        and not pre
        and vault_ok
        and (min_free is not None and min_free >= 768)
        and (root_avail is not None and root_avail >= 16_000_000_000)
    )
    d['ok'] = ok
    print(
        f"{'OK' if ok else 'FAIL':4s} {tag:40s} slots={slots:<4d} "
        f"tps={tps if tps is not None else -1:6.2f} eng={d.get('engine_decode_tps') or -1:6.2f} "
        f"peak={d.get('peak_used_mib')} free={min_free} pre={pre} rc={p.returncode}",
        flush=True,
    )
    return d


def best_probe(results, min_free_floor=900):
    good = [r for r in results if r.get('ok') and (r.get('min_free_mib') or 0) >= min_free_floor]
    if not good:
        return None
    # Prefer highest non-preempted slot count, breaking close ties by faster decode_tps
    return max(good, key=lambda r: (r.get('decode_tps') or 0, r.get('expert_cache_slots') or 0))


def probe_phase():
    probes = {}
    specs = {
        '8k-c1-df2t16':   (8192,   8, 16, 1, 'df2_max_t=16,df2_solo_policy=0', [6300, 6400, 6500]),
        '8k-c4-df2t16':   (8192,   8, 16, 4, 'df2_max_t=16,df2_solo_policy=0', [5800, 6000, 6200]),
        '8k-c4-mtps8':    (8192,   8,  0, 4, 'none',                           [5600, 6000]),
        '32k-c1-df2t16':  (32768,  8, 16, 1, 'df2_max_t=16,df2_solo_policy=0', [6100, 6300]),
        '32k-c1-mtps8':   (32768,  8,  0, 1, 'none',                           [6400]),
        '32k-c4-df2t16':  (32768,  8, 16, 4, 'df2_max_t=16,df2_solo_policy=0', [5200, 5500]),
        '32k-c4-df2t8':   (32768,  8,  8, 4, 'df2_max_t=8,df2_solo_policy=0',  [5500, 5700]),
        '32k-c4-s0':      (32768,  0,  0, 4, 'none',                           [6200, 6400]),
        '128k-c1-df2t16': (131072, 8, 16, 1, 'df2_max_t=16,df2_solo_policy=0', [5500, 5800]),
        '128k-c1-df2t8':  (131072, 8,  8, 1, 'df2_max_t=8,df2_solo_policy=0',  [5900]),
        '128k-c1-mtps8':  (131072, 8,  0, 1, 'none',                           [5800]),
    }
    for cname, (ctx, spec, df2_w, streams, expf, slist) in specs.items():
        runs = []
        for sl in slist:
            tag = f'fast-probe-{cname}-e{sl}'
            d = run_once(tag, ctx, 64, spec, sl, 'code', streams, df2_w, expf)
            runs.append({k: d.get(k) for k in (
                'tag', 'expert_cache_slots', 'decode_tps', 'engine_decode_tps', 'ttft_s',
                'peak_used_mib', 'min_free_mib', 'free_vram_after_load_mib', 'preempted', 'ok', 'rc',
            )})
            if not d.get('ok'):
                break
        win = best_probe(runs, min_free_floor=900) or best_probe(runs, min_free_floor=768)
        probes[cname] = {
            'runs': runs,
            'best_slots': (win.get('expert_cache_slots') or slist[0]) if win else None,
            'best_tps': win.get('decode_tps') if win else None,
        }
        (LOGS / 'probe-slots.json').write_text(json.dumps(probes, indent=2) + '\n')
    return probes


def check_cold_aa(d1, d2):
    o1, o2 = d1.get('output_ids'), d2.get('output_ids')
    if not o1 or not o2:
        return False, None
    if isinstance(o1[0], list):
        diffs = [next((i for i, (a, b) in enumerate(zip(r1, r2)) if a != b), None) for r1, r2 in zip(o1, o2)]
        return diffs == [None] * len(o1), diffs
    diff = next((i for i, (a, b) in enumerate(zip(o1, o2)) if a != b), None)
    return diff is None, diff


def needs_extended(d, streams):
    out = d.get('output_ids')
    if not out:
        return True
    if streams > 1:
        return any(len(r) < 400 for r in out)
    return len(out) < 400


def run_cell(cell_name, ctx, spec, slots, streams, df2_w, expf, fixtures=FIXTURES):
    cell = {
        'cell': cell_name, 'ctx': ctx, 'spec': spec, 'slots': slots,
        'streams': streams, 'df2_width': df2_w, 'exp_flags': expf, 'runs': [],
    }
    used_fixtures = list(fixtures)
    for fx in used_fixtures:
        r1 = run_once(f'cold-{cell_name}-{fx}-r1', ctx, 400, spec, slots, fx, streams, df2_w, expf)
        r2 = run_once(f'cold-{cell_name}-{fx}-r2', ctx, 400, spec, slots, fx, streams, df2_w, expf)
        aa_ok, aa_diff = check_cold_aa(r1, r2)
        print(f"AA   {cell_name:24s} {fx:18s} aa_ok={aa_ok} diff={aa_diff}", flush=True)
        for idx, r in enumerate((r1, r2), 1):
            r['cell'] = cell_name
            r['launch'] = idx
            r['aa_match'] = aa_ok
            r['aa_first_diff'] = aa_diff
            cell['runs'].append(r)
        if needs_extended(r1, streams) or needs_extended(r2, streams):
            efx = EXTENDED_MAP.get(fx)
            if efx:
                e1 = run_once(f'cold-{cell_name}-{efx}-r1', ctx, 400, spec, slots, efx, streams, df2_w, expf)
                e2 = run_once(f'cold-{cell_name}-{efx}-r2', ctx, 400, spec, slots, efx, streams, df2_w, expf)
                eaa_ok, eaa_diff = check_cold_aa(e1, e2)
                print(f"AA   {cell_name:24s} {efx:18s} aa_ok={eaa_ok} diff={eaa_diff}", flush=True)
                for idx, r in enumerate((e1, e2), 1):
                    r['cell'] = cell_name
                    r['launch'] = idx
                    r['aa_match'] = eaa_ok
                    r['aa_first_diff'] = eaa_diff
                    cell['runs'].append(r)
    all_runs = cell['runs']
    full_runs = [r for r in all_runs if r.get('ok') and not needs_extended(r, streams)]
    use = full_runs if full_runs else [r for r in all_runs if r.get('ok')]
    tps_vals = [r['decode_tps'] for r in use if r.get('decode_tps') is not None]
    eng_vals = [r['engine_decode_tps'] for r in use if r.get('engine_decode_tps') is not None]
    ttft_vals = [
        (max(r['ttft_s']) if isinstance(r.get('ttft_s'), list) else r.get('ttft_s'))
        for r in use if r.get('ttft_s') is not None
    ]
    acc = sum(r.get('drafts_accepted') or 0 for r in use)
    off = sum(r.get('drafts_offered') or 0 for r in use)
    cell['summary'] = {
        'ok_runs': sum(1 for r in all_runs if r.get('ok')),
        'total_runs': len(all_runs),
        'aa_all_pass': all(r.get('aa_match') for r in all_runs),
        'mean_decode_tps': round(statistics.mean(tps_vals), 2) if tps_vals else None,
        'median_decode_tps': round(statistics.median(tps_vals), 2) if tps_vals else None,
        'min_decode_tps': round(min(tps_vals), 2) if tps_vals else None,
        'max_decode_tps': round(max(tps_vals), 2) if tps_vals else None,
        'mean_engine_decode_tps': round(statistics.mean(eng_vals), 2) if eng_vals else None,
        'mean_ttft_s': round(statistics.mean(ttft_vals), 3) if ttft_vals else None,
        'acceptance_pct': round(100.0 * acc / off, 2) if off else None,
        'min_free_mib': min((r.get('min_free_mib') for r in all_runs if r.get('min_free_mib') is not None), default=None),
        'peak_used_mib': max((r.get('peak_used_mib') for r in all_runs if r.get('peak_used_mib') is not None), default=None),
    }
    return cell


def load_or_init_summary():
    sp = LOGS / 'receipts-summary.json'
    if sp.exists():
        return json.loads(sp.read_text())
    return {'authors': ['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'], 'cells': {}}


def save_summary(data):
    compact = {'authors': data['authors'], 'cells': {}}
    for cname, cell in data['cells'].items():
        c_copy = dict(cell)
        c_copy['runs'] = [{k: v for k, v in r.items() if k != 'output_ids'} for r in cell['runs']]
        compact['cells'][cname] = c_copy
    (LOGS / 'receipts-summary.json').write_text(json.dumps(compact, indent=2) + '\n')


def package_artifacts():
    summary = load_or_init_summary()
    all_tags = []
    with gzip.open(LOGS / 'samples.jsonl.gz', 'wt') as gz:
        for jp in sorted(LOGS.glob('cold-*.json')):
            tag = jp.stem
            all_tags.append(tag)
            try:
                d = json.loads(jp.read_text())
            except Exception:
                continue
            d['tag'] = tag
            d.update(parse_gpu_csv(tag))
            d['root_avail_bytes'] = parse_root_end(tag)
            gz.write(json.dumps(d) + '\n')
    with gzip.open(LOGS / 'gpu0.csv.gz', 'wt') as gz:
        gz.write('tag,timestamp,memory_free_mib,memory_used_mib,utilization_gpu_pct,power_draw_w,clocks_sm_mhz\n')
        for gp in sorted(LOGS.glob('*.gpu')):
            tag = gp.stem
            if not tag.startswith(('cold-', 'fast-probe-', 'fast-fix-', 'fast-wscreen-', 'fast-8k-', 'fast-32k-', 'fast-128k-')):
                continue
            for line in gp.read_text(errors='replace').splitlines():
                if line.strip():
                    gz.write(f'{tag},{",".join(x.strip() for x in line.split(","))}\n')
    print(f'PACKAGED cold samples={len(all_tags)}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('probe8k', 'long', 'all', 'package'), default='all')
    args = ap.parse_args()

    probes_path = LOGS / 'probe-slots.json'
    data = load_or_init_summary()

    if args.phase in ('probe8k', 'all'):
        probes = probe_phase()
        c1_t16_slots = probes['8k-c1-df2t16']['best_slots'] or 6300
        c4_t16_slots = probes['8k-c4-df2t16']['best_slots'] or 5600
        c4_s8_slots = probes['8k-c4-mtps8']['best_slots'] or 5600
        cells_8k = [
            ('8k-c1-df2t8',  8192, 8, 6300,         1,  8, 'df2_max_t=8,df2_solo_policy=0'),
            ('8k-c1-df2t16', 8192, 8, c1_t16_slots, 1, 16, 'df2_max_t=16,df2_solo_policy=0'),
            ('8k-c1-s0',     8192, 0, 7000,         1,  0, 'none'),
            ('8k-c1-mtps8',  8192, 8, 6400,         1,  0, 'none'),
            ('8k-c4-df2t8',  8192, 8, 6200,         4,  8, 'df2_max_t=8,df2_solo_policy=0'),
            ('8k-c4-df2t16', 8192, 8, c4_t16_slots, 4, 16, 'df2_max_t=16,df2_solo_policy=0'),
            ('8k-c4-s0',     8192, 0, 6800,         4,  0, 'none'),
            ('8k-c4-mtps8',  8192, 8, c4_s8_slots,  4,  0, 'none'),
        ]
        for args_cell in cells_8k:
            data['cells'][args_cell[0]] = run_cell(*args_cell)
            save_summary(data)

    if args.phase in ('long', 'all'):
        probes = json.loads(probes_path.read_text()) if probes_path.exists() else {}
        # 32K c=1 DFlash2 width selection
        p32_16 = probes.get('32k-c1-df2t16', {})
        p32_16_tps = p32_16.get('best_tps') or 0
        # Compare vs step1_finish 32K c=1 t=8 (77.06 at e6400)
        win32_c1_w = 16 if (p32_16.get('best_slots') and p32_16_tps >= 77.0) else 8
        win32_c1_slots = p32_16['best_slots'] if win32_c1_w == 16 else 6400
        alt32_c1_w = 8 if win32_c1_w == 16 else 16
        alt32_c1_slots = 6400 if alt32_c1_w == 8 else p32_16.get('best_slots')

        # 32K c=4 DFlash2 & s=0 selection
        p32c4_16 = probes.get('32k-c4-df2t16', {})
        p32c4_8 = probes.get('32k-c4-df2t8', {})
        if (p32c4_16.get('best_tps') or 0) >= (p32c4_8.get('best_tps') or 0) and p32c4_16.get('best_slots'):
            win32_c4_w, win32_c4_slots = 16, p32c4_16['best_slots']
        else:
            win32_c4_w, win32_c4_slots = 8, (p32c4_8.get('best_slots') or 5700)
        s0_32c4_slots = probes.get('32k-c4-s0', {}).get('best_slots') or 6200

        # 128K c=1 DFlash2 & MTP selection
        p128_16 = probes.get('128k-c1-df2t16', {})
        p128_8 = probes.get('128k-c1-df2t8', {})
        if (p128_16.get('best_tps') or 0) >= (p128_8.get('best_tps') or 0) and p128_16.get('best_slots'):
            win128_w, win128_slots = 16, p128_16['best_slots']
        else:
            win128_w, win128_slots = 8, (p128_8.get('best_slots') or 5900)

        long_cells = [
            (f'32k-c1-df2t{win32_c1_w}',  32768,  8, win32_c1_slots, 1, win32_c1_w, f'df2_max_t={win32_c1_w},df2_solo_policy=0', FIXTURES),
            ('32k-c1-s0',                  32768,  0, 7000,           1, 0,          'none',                                    FIXTURES),
            (f'32k-c4-df2t{win32_c4_w}',  32768,  8, win32_c4_slots, 4, win32_c4_w, f'df2_max_t={win32_c4_w},df2_solo_policy=0', FIXTURES),
            ('32k-c4-s0',                  32768,  0, s0_32c4_slots,  4, 0,          'none',                                    FIXTURES),
            (f'128k-c1-df2t{win128_w}',   131072, 8, win128_slots,   1, win128_w,   f'df2_max_t={win128_w},df2_solo_policy=0',   FIXTURES),
            ('128k-c1-s0',                 131072, 0, 6400,           1, 0,          'none',                                    FIXTURES),
        ]
        if alt32_c1_slots:
            long_cells.insert(1, (f'32k-c1-df2t{alt32_c1_w}-chk', 32768, 8, alt32_c1_slots, 1, alt32_c1_w, f'df2_max_t={alt32_c1_w},df2_solo_policy=0', ('code',)))
        p32_s8 = probes.get('32k-c1-mtps8', {}).get('best_slots')
        if p32_s8:
            long_cells.append(('32k-c1-mtps8', 32768, 8, p32_s8, 1, 0, 'none', FIXTURES))
        p128_s8 = probes.get('128k-c1-mtps8', {}).get('best_slots')
        if p128_s8:
            long_cells.append(('128k-c1-mtps8', 131072, 8, p128_s8, 1, 0, 'none', FIXTURES))

        for cname, ctx, spec, slots, streams, df2_w, expf, fxs in long_cells:
            data['cells'][cname] = run_cell(cname, ctx, spec, slots, streams, df2_w, expf, fixtures=fxs)
            save_summary(data)

    if args.phase in ('long', 'all', 'package'):
        package_artifacts()


if __name__ == '__main__':
    main()
