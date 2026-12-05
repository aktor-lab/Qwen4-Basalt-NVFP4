"""Item #262 ABBA bracket on RTX 5060 Ti box (S128/S256, c=1/4/8, DFlash2 t=16, device tail, production scheduling,
2K calibrated ctx + 128 new at --max-context 8192).
A = RC2 6278d542 (CAS 58785f8d, toolchain-matched), B = 89c7e73c (CAS 7f2b1242, RC2 + 0b319831 QSA + session-cache fixes).
Order per (slots, c): A B B A (base, cand, cand, base).
Every launch is a fresh process serving a cold H0 request and 3 warm-steady requests (measure262.py). Fails closed.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: [CONC=1,4,8] [SLOTS=128,256]
"""
import csv, json, os, pathlib, statistics, subprocess, sys, time

ROOT = pathlib.Path('<work>/qwen4-bench/item262')
LOGS = ROOT / 'logs'
CONC = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '1,4,8').split(',')]
SLOTS = (sys.argv[2] if len(sys.argv) > 2 else '128,256').split(',')
ABBA = ['base', 'cand', 'cand', 'base']


def memavail_gib():
    return int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) / 2**20


def ram_guard(tag, need=12.0, limit=2400):
    t0 = time.time()
    while memavail_gib() < need:
        if time.time() - t0 > limit:
            print(f'RAM GUARD TIMEOUT before {tag}: {memavail_gib():.1f} GiB', flush=True)
            sys.exit(3)
        time.sleep(20)
    print(f'RAM GUARD {tag}: {memavail_gib():.1f} GiB avail after {time.time()-t0:.0f} s', flush=True)


def ram_min(tag):
    vals = []
    p = LOGS / f'{tag}.ram'
    if p.exists():
        for l in p.read_text().splitlines():
            for f in l.split():
                if f.startswith('MemAvailable:='):
                    vals.append(int(f.split('=')[1]) // 1024)
    return min(vals) if vals else None


def launch(tag, arm, c, slots):
    ram_guard(tag)
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-59056c.sh', 'measure262.py', tag, arm, 'df2', str(c), 'D'], cwd=ROOT,
                            env=dict(os.environ, SLOTS=slots),
                            stdout=open(LOGS / f'{tag}.wrapper', 'w'), stderr=subprocess.STDOUT).returncode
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
    line = f"{'OK' if ok else 'FAIL':4s} {tag:22s} rc={rc}"
    if ok:
        w, h0 = d['warm'], d['h0']
        acc = sum(s['acc'] for s in d['serve'])
        off = sum(s['off'] for s in d['serve'])
        line += (f" h0_dec={h0['agg_decode_tps']:.2f} h0_e2e={h0['e2e_tps']:.2f}"
                 f" warm_dec={statistics.mean(x['agg_decode_tps'] for x in w):.2f}"
                 f" warm_e2e={statistics.mean(x['e2e_tps'] for x in w):.2f}"
                 f" acc={acc:.0f}/{off:.0f}"
                 f" stalls={h0['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w)}"
                 f" minfree={min(frees) if frees else None}"
                 f" min_memavail_mib={ram_min(tag)}")
    print(line, flush=True)
    return ok


def main():
    for slots in SLOTS:
        for c in CONC:
            for i, arm in enumerate(ABBA):
                if not launch(f'S{slots}-abba-c{c}-{arm}-{i}', arm, c, slots):
                    print('BRACKET FAILURE, stopping', flush=True)
                    sys.exit(1)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
