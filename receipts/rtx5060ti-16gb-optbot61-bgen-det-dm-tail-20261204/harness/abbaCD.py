"""Internal run optbot53 Arms C (MTP) and D (DFlash2 t=16): cold ABBA host (A) vs device (B) MoE planner on RTX 5060 Ti box, 128 slots.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
usage: abbaCD.py CTX NEW [drafters] [concurrencies] [workloads]
"""
import json, pathlib, statistics, subprocess, sys, csv

ROOT = pathlib.Path('<work>/runs/basalt-16gb-optbot61')
LOGS = ROOT / 'logs'
ENGINE = '/cas/2e96af17a7af1efdc5549f0eb91113dbdc2f22e9ae50f526ab0f91fa9d2d4b59/basalt'
CTX, NEW = sys.argv[1], sys.argv[2]
DRAFTERS = (sys.argv[3] if len(sys.argv) > 3 else 'mtp,df2').split(',')
CONC = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '1,4,8').split(',')]
WLS = (sys.argv[5] if len(sys.argv) > 5 else 'chat,thinking,code').split(',')


def run(tag, drafter, c, wl, plan):
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-identity.sh', 'measureCD.py', tag, CTX, NEW, '8', drafter, '128', wl, ENGINE, str(c), plan], cwd=ROOT).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else {}
    txt = ''.join((LOGS / f'{tag}.{e}').read_text(errors='replace') for e in ('error', 'engine') if (LOGS / f'{tag}.{e}').exists())
    frees, pwrs, pl = [], [], None
    gp = LOGS / f'{tag}.gpu'
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            try:
                frees.append(int(float(row[1]))); pwrs.append(float(row[4])); pl = row[6].strip()
            except (ValueError, IndexError):
                pass
    out = d.pop('output_ids', None)
    d.pop('args', None)
    d.update(tag=tag, drafter=drafter, c=c, workload=wl, plan=plan, rc=rc, min_free_mib=min(frees) if frees else None, mean_power_w=(statistics.mean(pwrs) if pwrs else None), max_power_w=(max(pwrs) if pwrs else None), power_limit_w=pl,
             crashed=any(w in txt for w in ('SIGSEGV', 'basalt crash', 'Aborted', 'core dumped', 'illegal memory', 'out of memory')),
             err_tail=[l[:300] for l in txt.splitlines()[-4:]] if rc else [])
    d['ok'] = rc == 0 and d.get('decode_tps') is not None and not d['crashed'] and not d.get('preempted')
    print(f"{'OK' if d['ok'] else 'FAIL':4s} {tag:40s} tps={d.get('decode_tps') or -1:8.2f} eng={d.get('engine_decode_tps') or -1:8.2f} "
          f"acc={d.get('drafts_accepted')}/{d.get('drafts_offered')} dm={d.get('dm_tail')} win={d.get('batch_windows_captured')} free={d['min_free_mib']} rc={rc}", flush=True)
    with open(LOGS / 'abba-ids.jsonl', 'a') as f:
        f.write(json.dumps(dict(tag=tag, output_ids=out)) + '\n')
    d['_ids'] = out
    return d


def main():
    cells = {}
    for drafter in DRAFTERS:
        for c in CONC:
            for wl in WLS:
                name = f'{drafter}-c{c}-{wl}'
                rs = [run(f'cold-{name}-{p}{i}', drafter, c, wl, p) for i, p in enumerate('HDDH')]
                H = [r for r in rs if r['plan'] == 'H' and r['ok']]
                D = [r for r in rs if r['plan'] == 'D' and r['ok']]
                ids_equal = all(r['_ids'] == rs[0]['_ids'] for r in rs) if all(r['ok'] for r in rs) else None
                cell = dict(runs=[{k: v for k, v in r.items() if k != '_ids'} for r in rs], ids_equal_all4=ids_equal)
                if len(H) == 2 and len(D) == 2:
                    h = statistics.mean(r['decode_tps'] for r in H); dv = statistics.mean(r['decode_tps'] for r in D)
                    he = statistics.mean(r['engine_decode_tps'] for r in H); de = statistics.mean(r['engine_decode_tps'] for r in D)
                    cell.update(host_tps=h, device_tps=dv, delta_pct=100 * (dv / h - 1), host_eng_tps=he, device_eng_tps=de,
                                delta_eng_pct=100 * (de / he - 1),
                                host_spread_pct=100 * abs(H[0]['decode_tps'] - H[1]['decode_tps']) / h,
                                device_spread_pct=100 * abs(D[0]['decode_tps'] - D[1]['decode_tps']) / dv)
                    print(f"CELL {name:22s} host={h:8.2f} device={dv:8.2f} delta={cell['delta_pct']:+6.2f}% spreadH={cell['host_spread_pct']:.2f}% spreadD={cell['device_spread_pct']:.2f}% ids_equal={ids_equal}", flush=True)
                cells[name] = cell
                (LOGS / f'abba-{CTX}-summary.json').write_text(json.dumps(dict(
                    authors=['Lasse (Maxrio9)', 'Niklas Lenz (Nipale-ai, @niklaslenz_ai)'], engine=ENGINE, ctx=int(CTX), new=int(NEW),
                    slots=128, cells=cells), indent=2) + '\n')
    print('ABBA_DONE', flush=True)


if __name__ == '__main__':
    main()
