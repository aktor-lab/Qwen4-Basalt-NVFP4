"""Item #155 Two-Order Cold+Warm ABBA driver on RTX 5060 Ti box (S128, production scheduling). Fails closed.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).

Brackets:
  cmp     : rc(4e74c440)/fix(1f760013)/fix/rc, DFlash2 df2_max_t=16, device tail (host_moe_plan=0)
  cmprev  : fix(1f760013)/rc(4e74c440)/rc/fix, reversed-order confirmation
  cmpbase : base(7e145fe3)/fix(1f760013)/fix/base, direct same-session check vs 7e145fe3
"""
import csv, json, pathlib, statistics, subprocess, sys

ROOT = pathlib.Path('<work>/runs/item155-df2-cold-fix')
LOGS = ROOT / 'logs'
BRACKETS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['cmp', 'cmprev']
CONC = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else '4,8').split(',')]


def io_delta(tag):
    b_p, a_p = LOGS / f'{tag}.io.before', LOGS / f'{tag}.io.after'
    if not (b_p.exists() and a_p.exists()):
        return None
    b, a = json.loads(b_p.read_text()), json.loads(a_p.read_text())
    return dict(
        d_prefetch_misses=a['arc'].get('prefetch_data_misses', 0) - b['arc'].get('prefetch_data_misses', 0),
        d_demand_misses=a['arc'].get('demand_data_misses', 0) - b['arc'].get('demand_data_misses', 0),
        d_nvme_reads=a['nvme0n1'].get('reads', 0) - b['nvme0n1'].get('reads', 0),
        d_nvme_read_mb=round((a['nvme0n1'].get('read_sectors', 0) - b['nvme0n1'].get('read_sectors', 0)) * 512 / 1e6, 1),
    )


def launch(tag, arm, mode, c, plan):
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-b9436f.sh', 'measure155.py', tag, arm, mode, str(c), plan], cwd=ROOT).returncode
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
    ok = rc == 0 and 'h0' in d and d.get('dm_device') is True
    io = io_delta(tag)
    line = f"{'OK' if ok else 'FAIL':4s} {tag:28s} rc={rc}"
    if ok:
        w = d['warm']
        h0 = d['h0']
        w_tail = statistics.mean(x['decode_tail_s'] for x in w)
        stalls = h0['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w)
        line += (
            f" h0_tail={h0['decode_tail_s']:.2f}s h0_dec={h0['agg_decode_tps']:.1f}"
            f" warm_tail={w_tail:.2f}s warm_dec={statistics.mean(x['agg_decode_tps'] for x in w):.1f}"
            f" warm_e2e={statistics.mean(x['e2e_tps'] for x in w):.1f}"
            f" stalls={stalls} dm={d['dm_device']} minfree={min(frees) if frees else None}"
        )
        if io:
            line += f" d_pm={io['d_prefetch_misses']} d_mb={io['d_nvme_read_mb']}"
    print(line, flush=True)
    return dict(tag=tag, ok=ok, rc=rc, min_free_mib=min(frees) if frees else None, io=io, data=d)


def main():
    for b in BRACKETS:
        for c in CONC:
            if b == 'cmp':
                order = [('rc', 'D'), ('fix', 'D'), ('fix', 'D'), ('rc', 'D')]
            elif b == 'cmprev':
                order = [('fix', 'D'), ('rc', 'D'), ('rc', 'D'), ('fix', 'D')]
            elif b == 'cmpbase':
                order = [('base', 'D'), ('fix', 'D'), ('fix', 'D'), ('base', 'D')]
            else:
                raise ValueError(b)
            for i, (arm, plan) in enumerate(order):
                r = launch(f'{b}-c{c}-{arm}-{plan}{i}', arm, 'df2', c, plan)
                if not r['ok']:
                    print('BRACKET FAILURE, stopping', r['tag'], flush=True)
                    sys.exit(1)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
