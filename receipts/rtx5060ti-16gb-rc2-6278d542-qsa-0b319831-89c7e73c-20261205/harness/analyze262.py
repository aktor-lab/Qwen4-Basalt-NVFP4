"""Analyze internal run ABBA bracket on RTX 5060 Ti box and emit JSON + Markdown ABBA table."""
import csv, json, pathlib, statistics, sys

ROOT = pathlib.Path('<work>/qwen4-bench/run')
LOGS = ROOT / 'logs'
SLOTS = [128, 256]
CONC = [1, 4, 8]
ABBA = ['base', 'cand', 'cand', 'base']


def load_launch(tag):
    d = json.loads((LOGS / f'{tag}.json').read_text())
    gp = LOGS / f'{tag}.gpu'
    frees = []
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            try:
                frees.append(int(float(row[1])))
            except (ValueError, IndexError):
                pass
    nvme_gib = None
    ib, ia = LOGS / f'{tag}.io.before', LOGS / f'{tag}.io.after'
    if ib.exists() and ia.exists():
        b = json.loads(ib.read_text()).get('nvme0n1', {})
        a = json.loads(ia.read_text()).get('nvme0n1', {})
        if 'read_sectors' in a and 'read_sectors' in b:
            nvme_gib = (a['read_sectors'] - b['read_sectors']) * 512 / (1024**3)
    w = d['warm']
    h0 = d['h0']
    acc = sum(s['acc'] for s in d['serve'])
    off = sum(s['off'] for s in d['serve'])
    return {
        'tag': tag,
        'arm': d['arm'],
        'warm_agg_decode': statistics.mean(x['agg_decode_tps'] for x in w),
        'h0_agg_decode': h0['agg_decode_tps'],
        'warm_e2e': statistics.mean(x['e2e_tps'] for x in w),
        'stalls': h0['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w),
        'minfree_mib': min(frees) if frees else None,
        'nvme_gib': nvme_gib,
        'acc': acc,
        'off': off,
        'acc_pct': (100.0 * acc / off) if off else 0.0,
        'ids_h0': h0['output_ids'],
        'ids_warm': [x['output_ids'] for x in w],
        'decode_hits': d['decode_hits'],
        'decode_lookups': d['decode_lookups'],
    }


def pct(b, a):
    return 100.0 * (b - a) / a if a else 0.0


def main():
    cells = {}
    md_lines = [
        "# Internal run ABBA Table — RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`)",
        "",
        "- **Arm A (Baseline)**: Unified RC2 `6278d54247f6` (CAS `58785f8d`, CUDA 13.4.92 + `g++-15`)",
        "- **Arm B (Candidate)**: `neon/rc2-6278d542-qsa-0b319831` `89c7e73cfc27` (CAS `7f2b1242`, CUDA 13.4.92 + `g++-15`)",
        "- **Order**: ABBA (`base, cand, cand, base`) per `(slots, c)`",
        "- **Recipe**: `--kv int8 --kv-resident 0 --expert-cache 128|256 --ple-io direct --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --spec 8 --dflash2 --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0`, 2K calibrated ctx + 128 new @ `--max-context 8192`",
        "",
        "| Slots | c | Metric | A1 | B1 | B2 | A2 | A mean | B mean | Delta | Separated >2% reg | IDs match | Stalls (A/B) | Min free VRAM (MiB) |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    any_reg_gt_2 = False
    any_sep_reg_gt_2 = False
    for slots in SLOTS:
        for c in CONC:
            key = f'S{slots}-c{c}'
            runs = [load_launch(f'S{slots}-abba-c{c}-{arm}-{i}') for i, arm in enumerate(ABBA)]
            a_runs = [r for r in runs if r['arm'] == 'base']
            b_runs = [r for r in runs if r['arm'] == 'cand']
            ids_equal = all(
                r['ids_h0'] == a_runs[0]['ids_h0'] and r['ids_warm'] == a_runs[0]['ids_warm']
                for r in runs
            )
            cell = {'slots': slots, 'c': c, 'ids_equal': ids_equal, 'metrics': {}}
            for metric in ('warm_agg_decode', 'h0_agg_decode', 'warm_e2e'):
                av = [r[metric] for r in a_runs]
                bv = [r[metric] for r in b_runs]
                am, bm = statistics.mean(av), statistics.mean(bv)
                d_pct = pct(bm, am)
                sep_reg = max(bv) < min(av) and d_pct < -2.0
                if metric == 'warm_agg_decode':
                    if d_pct < -2.0:
                        any_reg_gt_2 = True
                    if sep_reg:
                        any_sep_reg_gt_2 = True
                cell['metrics'][metric] = {
                    'a_vals': av, 'b_vals': bv, 'a_mean': am, 'b_mean': bm,
                    'delta_pct': d_pct, 'separated_reg_gt_2pct': sep_reg,
                }
                stalls_str = f"{[r['stalls'] for r in a_runs]}/{[r['stalls'] for r in b_runs]}"
                mf = min(r['minfree_mib'] for r in runs if r['minfree_mib'] is not None)
                md_lines.append(
                    f"| S{slots} | {c} | {metric} | {av[0]:.2f} | {bv[0]:.2f} | {bv[1]:.2f} | {av[1]:.2f} "
                    f"| {am:.2f} | {bm:.2f} | {d_pct:+.2f}% | {'YES' if sep_reg else 'no'} "
                    f"| {'exact' if ids_equal else 'DIFF'} | {stalls_str} | {mf} |"
                )
            cell['stalls'] = {'base': [r['stalls'] for r in a_runs], 'cand': [r['stalls'] for r in b_runs]}
            cell['nvme_gib'] = {'base': [round(r['nvme_gib'], 2) if r['nvme_gib'] is not None else None for r in a_runs],
                                'cand': [round(r['nvme_gib'], 2) if r['nvme_gib'] is not None else None for r in b_runs]}
            cell['minfree_mib'] = {'base': min(r['minfree_mib'] for r in a_runs), 'cand': min(r['minfree_mib'] for r in b_runs)}
            cell['acc_pct'] = {'base': round(statistics.mean(r['acc_pct'] for r in a_runs), 2),
                               'cand': round(statistics.mean(r['acc_pct'] for r in b_runs), 2)}
            cells[key] = cell
            w = cell['metrics']['warm_agg_decode']
            h = cell['metrics']['h0_agg_decode']
            print(f"{key}: warm_dec {w['a_mean']:.2f}->{w['b_mean']:.2f} ({w['delta_pct']:+.2f}%, sepReg={w['separated_reg_gt_2pct']}) | "
                  f"h0_dec {h['a_mean']:.2f}->{h['b_mean']:.2f} ({h['delta_pct']:+.2f}%) | ids={ids_equal} | stalls={cell['stalls']}")

    out = {
        'item': 262,
        'baseline': '6278d54247f615a6103b7b917b87d6d173cfa13d',
        'candidate': '89c7e73cfc2722d800c53ccd7794b64933ae0e9d',
        'any_warm_reg_gt_2pct': any_reg_gt_2,
        'any_warm_sep_reg_gt_2pct': any_sep_reg_gt_2,
        'cells': cells,
    }
    (LOGS / 'bench262-analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    (LOGS / 'abba_table.md').write_text('\n'.join(md_lines) + '\n')


if __name__ == '__main__':
    main()
