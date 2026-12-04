"""16 GB RTX 5060 Ti DFlash2 (86e1b56d) qualification campaign. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json
import pathlib
import subprocess

logs = pathlib.Path('logs')
ref_engine = '/data/control/basalt'
df2_engine = '/work/bin/86e1b56dcbc1'


def run_m(tag, ctx, new, spec, slots, fixture='prose', engine=df2_engine, c=1, ple_io='direct', df2_width=8, workers=8, swaps=0, profile='on'):
    p = logs / (tag + '.json')
    if not (logs / (tag + '.root.end')).exists():
        subprocess.run(
            ['bash', 'df2-run.sh', *map(str, [tag, ctx, new, spec, slots, workers, swaps, profile, fixture, engine, c, ple_io, df2_width])],
            check=False,
        )
    assert (logs / (tag + '.vault.before')).read_bytes() == (logs / (tag + '.vault.after')).read_bytes()
    assert min(map(int, (logs / (tag + '.root')).read_text().split())) >= 16000000000
    if not p.exists() or not p.stat().st_size:
        return None
    gpu = [l.split(',') for l in (logs / (tag + '.gpu')).read_text().splitlines() if l.strip()]
    if not gpu or min(int(r[1]) for r in gpu) < 768:
        return None
    d = json.loads(p.read_text())
    print(tag, f"{d['decode_tps']:.2f}", flush=True)
    return d


def run_id(tag, engine, slots, spec, ple_io='direct', df2_width=0, mode='solo', workers=8, swaps=0, det=0):
    p = logs / (tag + '.json')
    if not (logs / (tag + '.root.end')).exists():
        subprocess.run(
            ['bash', 'df2-gate-run.sh', *map(str, [tag, engine, slots, spec, ple_io, df2_width, mode, workers, swaps, det])],
            check=False,
        )
    assert (logs / (tag + '.vault.before')).read_bytes() == (logs / (tag + '.vault.after')).read_bytes()
    assert min(map(int, (logs / (tag + '.root')).read_text().split())) >= 16000000000
    if not p.exists() or not p.stat().st_size:
        return []
    return json.loads(p.read_text())['output_ids']


def compare(a, b, target_len=128):
    if not a or not b:
        return {'verdict': 'incomplete'}
    lengths = [list(map(len, x)) for x in (a, b)]
    n = len(a)
    first = [next((i for i, (l, r) in enumerate(zip(x, y)) if l != r), min(len(x), len(y)) if len(x) != len(y) else None) for x, y in zip(a, b)]
    return dict(
        pass_all=lengths == [[target_len] * n] * 2 and first == [None] * n,
        total_tokens=target_len * n,
        lengths=lengths,
        first_difference=first,
    )


def complete400(path):
    if not path.exists() or not path.stat().st_size:
        return False
    d = json.loads(path.read_text())
    ids = d['output_ids']
    streams = ids if isinstance(ids[0], list) else [ids]
    return all(len(x) == 400 for x in streams)


def main():
    # Stage 1a: check --ple-io ram vs direct safely inside 15 GiB container
    ram_probe = run_m('screen-ram-8192-c1-t8-e5600', 8192, 64, 8, 5600, ple_io='ram', df2_width=8)
    dir_probe = run_m('screen-dir-8192-c1-t8-e5600', 8192, 64, 8, 5600, ple_io='direct', df2_width=8)
    ple_best = 'ram' if (ram_probe and dir_probe and ram_probe['decode_tps'] > dir_probe['decode_tps'] * 1.03) else 'direct'

    # Stage 1b: Sweep direct expert-cache ladders for df2_width in (8, 16)
    ladders = {
        (8192, 1): [5000, 5600, 6000, 6300],
        (8192, 4): [4200, 4800, 5200, 5600],
        (32768, 1): [4800, 5400, 5800, 6100],
        (32768, 4): [4000, 4600, 5000, 5400],
    }
    fallbacks = {
        (8192, 1): [4200, 3200],
        (8192, 4): [3400, 2400],
        (32768, 1): [4000, 3000],
        (32768, 4): [3200, 2200],
    }

    by_width = {}
    selected = {}
    for (ctx, c), ladder in ladders.items():
        best_cell = None
        for width in (8, 16):
            good = []
            for slots in ladder:
                d = run_m(f'screen-{ctx}-c{c}-t{width}-e{slots}', ctx, 64, 8, slots, c=c, ple_io='direct', df2_width=width)
                if d:
                    good.append((d['decode_tps'], slots))
                else:
                    break
            if not good:
                for slots in fallbacks[(ctx, c)]:
                    d = run_m(f'fallback-{ctx}-c{c}-t{width}-e{slots}', ctx, 64, 8, slots, c=c, ple_io='direct', df2_width=width)
                    if d:
                        good.append((d['decode_tps'], slots))
                        break
            if good:
                rate, best_slots = max(good)
                by_width[f'{ctx}_c{c}_t{width}'] = dict(slots=best_slots, decode_tps=rate)
                if best_cell is None or rate > best_cell['decode_tps']:
                    best_cell = dict(width=width, slots=best_slots, decode_tps=rate)
        if best_cell:
            selected[f'{ctx}_c{c}'] = best_cell
        pathlib.Path('selected-df2.json').write_text(json.dumps(dict(ple_best=ple_best, ram_5600_tps=ram_probe['decode_tps'] if ram_probe else None, dir_5600_tps=dir_probe['decode_tps'] if dir_probe else None, by_width=by_width, selected=selected), indent=2) + '\n')

    # If --ple-io ram worked at 5600, run clean 8K c1 comparison(s) with ple-io ram
    if ram_probe:
        ram_fixtures = [('code', 'extended-code'), ('technical-prose', 'extended-prose'), ('structured', 'extended-structured')] if ple_best == 'ram' else [('code', 'extended-code')]
        for f, ext in ram_fixtures:
            t1 = f'clean-ram-8192-c1-t8-e5600-{f}-r1'
            run_m(t1, 8192, 400, 8, 5600, fixture=f, c=1, ple_io='ram', df2_width=8)
            if not complete400(logs / (t1 + '.json')):
                run_m(f'clean-ram-8192-c1-t8-e5600-{ext}-r1', 8192, 400, 8, 5600, fixture=ext, c=1, ple_io='ram', df2_width=8)

    # Stage 2: 30s fast-fail gates at 8K (32 tokens)
    fast_report = {}
    c1_slots = selected.get('8192_c1', {}).get('slots', 5600)
    c4_slots = selected.get('8192_c4', {}).get('slots', 4800)
    fast_arms = [
        ('c1-e128-s0', 1, 128, 0, 0),
        ('c1-e128-df2-t8', 1, 128, 8, 8),
        ('c1-e128-df2-t16', 1, 128, 8, 16),
        (f'c1-e{c1_slots}-s0', 1, c1_slots, 0, 0),
        (f'c1-e{c1_slots}-df2-t8', 1, c1_slots, 8, 8),
        (f'c1-e{c1_slots}-df2-t16', 1, c1_slots, 8, 16),
        (f'c4-e{c4_slots}-s0', 4, c4_slots, 0, 0),
        (f'c4-e{c4_slots}-df2-t8', 4, c4_slots, 8, 8),
        (f'c4-e{c4_slots}-df2-t16', 4, c4_slots, 8, 16),
    ]
    for label, c, slots, spec, width in fast_arms:
        ctrl_spec = spec if width == 0 else 8
        ctrl_d = run_m(f'fast-ctrl-{label}', 8192, 32, ctrl_spec, slots, engine=ref_engine, c=c, ple_io='direct', df2_width=0)
        cand_d = run_m(f'fast-df2-{label}', 8192, 32, spec, slots, engine=df2_engine, c=c, ple_io='direct', df2_width=width)
        plain_d = run_m(f'fast-df2plain-c{c}-e{slots}', 8192, 32, 0, slots, engine=df2_engine, c=c, ple_io='direct', df2_width=0) if width > 0 else cand_d
        c_rate = ctrl_d['decode_tps'] if ctrl_d else None
        k_rate = cand_d['decode_tps'] if cand_d else None
        p_rate = plain_d['decode_tps'] if plain_d else None
        fast_report[label] = dict(
            control_9e738488_tps=c_rate,
            candidate_86e1b56d_tps=k_rate,
            same_binary_plain_tps=p_rate,
            speedup_vs_ctrl=(k_rate / c_rate) if (c_rate and k_rate) else None,
            speedup_vs_plain=(k_rate / p_rate) if (p_rate and k_rate) else None,
            pass_98pct_ctrl=bool(c_rate and k_rate and k_rate >= 0.98 * c_rate),
        )
        pathlib.Path('df2-fast-gates.json').write_text(json.dumps(fast_report, indent=2) + '\n')

    # Stage 3: Greedy identity parity (solo 384-ID at e128 and c1_slots, plus batch 512-ID at c4_slots)
    parity = {}
    for slots in sorted({128, c1_slots}):
        rp_a = run_id(f'id-ref-plain-a-e{slots}', ref_engine, slots, 0, 'direct', 0, 'solo')
        rp_b = run_id(f'id-ref-plain-b-e{slots}', ref_engine, slots, 0, 'direct', 0, 'solo')
        dfp = run_id(f'id-df2-plain-e{slots}', df2_engine, slots, 0, 'direct', 0, 'solo')
        parity[f'ref-plain-aa-e{slots}'] = compare(rp_a, rp_b, 128)
        parity[f'df2-plain-vs-ref-e{slots}'] = compare(rp_a, dfp, 128)
        for w in (8, 16):
            a = run_id(f'id-df2-t{w}-a-e{slots}', df2_engine, slots, 8, 'direct', w, 'solo')
            b = run_id(f'id-df2-t{w}-b-e{slots}', df2_engine, slots, 8, 'direct', w, 'solo')
            parity[f'df2-t{w}-aa-e{slots}'] = compare(a, b, 128)
            parity[f'df2-t{w}-vs-ref-plain-e{slots}'] = compare(rp_a, a, 128)
            parity[f'df2-t{w}-vs-df2-plain-e{slots}'] = compare(dfp, a, 128)
        pathlib.Path('df2-gates.json').write_text(json.dumps(parity, indent=2) + '\n')

    brp_a = run_id(f'id-batch-ref-plain-a-e{c4_slots}', ref_engine, c4_slots, 0, 'direct', 0, 'batch')
    brp_b = run_id(f'id-batch-ref-plain-b-e{c4_slots}', ref_engine, c4_slots, 0, 'direct', 0, 'batch')
    bdfp = run_id(f'id-batch-df2-plain-e{c4_slots}', df2_engine, c4_slots, 0, 'direct', 0, 'batch')
    parity[f'batch-ref-plain-aa-e{c4_slots}'] = compare(brp_a, brp_b, 128)
    parity[f'batch-df2-plain-vs-ref-e{c4_slots}'] = compare(brp_a, bdfp, 128)
    for w in (8, 16):
        ba = run_id(f'id-batch-df2-t{w}-a-e{c4_slots}', df2_engine, c4_slots, 8, 'direct', w, 'batch')
        bb = run_id(f'id-batch-df2-t{w}-b-e{c4_slots}', df2_engine, c4_slots, 8, 'direct', w, 'batch')
        parity[f'batch-df2-t{w}-aa-e{c4_slots}'] = compare(ba, bb, 128)
        parity[f'batch-df2-t{w}-vs-ref-plain-e{c4_slots}'] = compare(brp_a, ba, 128)
        parity[f'batch-df2-t{w}-vs-df2-plain-e{c4_slots}'] = compare(bdfp, ba, 128)
    pathlib.Path('df2-gates.json').write_text(json.dumps(parity, indent=2) + '\n')

    # Stage 4: Full cold 400-token single-user-turn-v1 speed receipts at 8K and 32K
    for (ctx, c) in [(8192, 1), (8192, 4), (32768, 1), (32768, 4)]:
        cell = selected.get(f'{ctx}_c{c}')
        if not cell:
            continue
        w = cell['width']
        slots = cell['slots']
        for f, ext in [('code', 'extended-code'), ('technical-prose', 'extended-prose'), ('structured', 'extended-structured')]:
            full = True
            for rep in (1, 2):
                tag = f'cold-{ctx}-c{c}-t{w}-e{slots}-{f}-r{rep}'
                run_m(tag, ctx, 400, 8, slots, fixture=f, c=c, ple_io='direct', df2_width=w)
                full = full and complete400(logs / (tag + '.json'))
            if not full:
                for rep in (1, 2):
                    run_m(f'cold-{ctx}-c{c}-t{w}-e{slots}-{ext}-r{rep}', ctx, 400, 8, slots, fixture=ext, c=c, ple_io='direct', df2_width=w)
        other_w = 16 if w == 8 else 8
        other = by_width.get(f'{ctx}_c{c}_t{other_w}')
        if other:
            oslots = other['slots']
            otag = f'cold-{ctx}-c{c}-t{other_w}-e{oslots}-code-r1'
            run_m(otag, ctx, 400, 8, oslots, fixture='code', c=c, ple_io='direct', df2_width=other_w)
            if not complete400(logs / (otag + '.json')):
                run_m(f'cold-{ctx}-c{c}-t{other_w}-e{oslots}-extended-code-r1', ctx, 400, 8, oslots, fixture='extended-code', c=c, ple_io='direct', df2_width=other_w)

    # 128K c=1 DFlash2 capacity + cold 400-token repeats
    long_w = selected.get('32768_c1', {}).get('width', 8)
    for slots in (5200, 4600, 4000, 3200):
        tag1 = f'long-131072-t{long_w}-e{slots}-code-r1'
        d1 = run_m(tag1, 131072, 400, 8, slots, fixture='code', c=1, ple_io='direct', df2_width=long_w)
        if d1:
            tag2 = f'long-131072-t{long_w}-e{slots}-code-r2'
            run_m(tag2, 131072, 400, 8, slots, fixture='code', c=1, ple_io='direct', df2_width=long_w)
            if not (complete400(logs / (tag1 + '.json')) and complete400(logs / (tag2 + '.json'))):
                for rep in (1, 2):
                    run_m(f'long-131072-t{long_w}-e{slots}-extended-code-r{rep}', 131072, 400, 8, slots, fixture='extended-code', c=1, ple_io='direct', df2_width=long_w)
            break


if __name__ == '__main__':
    main()
