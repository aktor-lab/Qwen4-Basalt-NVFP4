"""Item #106 Tier-2/3 cold ABBA driver on RTX 5060 Ti box (S128, production scheduling). Fails closed.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
Brackets:
  cmp  : base(7e145fe3)/rc/rc/base, DFlash2 df2_max_t=16, device tail (host_moe_plan=0), c=1,4,8
  plan-mtp, plan-df2: rc host/device/device/host (host_moe_plan=1/0 only), c=1,4,8
"""
import csv, json, pathlib, statistics, subprocess, sys

ROOT = pathlib.Path('<work>/runs/item106-rc1-unified-4e74c440')
LOGS = ROOT / 'logs'
BRACKETS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['cmp', 'plan-df2', 'plan-mtp']
CONC = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '1,4,8').split(',')]


def launch(tag, arm, mode, c, plan):
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-identity.sh', 'measure106.py', tag, arm, mode, str(c), plan], cwd=ROOT).returncode
    try:
        d = json.loads(jp.read_text())
    except Exception:
        d = {}
    frees = []
    gp = LOGS / f'{tag}.gpu'
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            try:
                frees.append(int(float(row[1])))
            except (ValueError, IndexError):
                pass
    ok = rc == 0 and 'h0' in d
    line = f"{'OK' if ok else 'FAIL':4s} {tag:28s} rc={rc}"
    if ok:
        w = d['warm']
        line += (f" cold_dec={d['h0']['agg_decode_tps']:.2f} warm_dec={statistics.mean(x['agg_decode_tps'] for x in w):.2f}"
                 f" warm_e2e={statistics.mean(x['e2e_tps'] for x in w):.2f} dm={d['dm_device']} rows={d['batch_rows']} tw={d['token_windows']}"
                 f" miss={d['decode_lookups'] - d['decode_hits']}/{d['decode_lookups']} minfree={min(frees) if frees else None}")
    print(line, flush=True)
    return dict(tag=tag, ok=ok, rc=rc, min_free_mib=min(frees) if frees else None, data=d)


def main():
    for b in BRACKETS:
        for c in CONC:
            if b == 'cmp':
                order = [('base', 'D'), ('rc', 'D'), ('rc', 'D'), ('base', 'D')]
                mode = 'df2'
            elif b == 'cmprev':  # reversed-order confirmation bracket
                order = [('rc', 'D'), ('base', 'D'), ('base', 'D'), ('rc', 'D')]
                mode = 'df2'
            else:
                mode = b.split('-')[1]
                order = [('rc', 'H'), ('rc', 'D'), ('rc', 'D'), ('rc', 'H')]
            for i, (arm, plan) in enumerate(order):
                r = launch(f'{b}-c{c}-{arm}-{plan}{i}', arm, mode, c, plan)
                if not r['ok']:
                    print('BRACKET FAILURE, stopping', r['tag'], flush=True)
                    sys.exit(1)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
