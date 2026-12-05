"""Item #196 matched A/B/A iterate bracket on RTX 5060 Ti box (S128, DFlash2 t=16, device tail, production scheduling).
A = base 4e74c440 RC1, B = cand 4cec02b5. c = 1, 4, 8. Fails closed. Equal collaborators: Lasse (Maxrio9) and
Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import csv, json, pathlib, statistics, subprocess, sys

ROOT = pathlib.Path('<work>/qwen4-bench/item196')
LOGS = ROOT / 'logs'
CONC = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '1,4,8').split(',')]
ORDER = sys.argv[2] if len(sys.argv) > 2 else 'aba'  # 'aba' = base/cand/base, 'bab' = cand/base/cand (reverse confirmation)


def launch(tag, arm, c):
    jp = LOGS / f'{tag}.json'
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(['./run-c5f5b9.sh', 'measure196.py', tag, arm, 'df2', str(c), 'D'], cwd=ROOT,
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
    line = f"{'OK' if ok else 'FAIL':4s} {tag:16s} rc={rc}"
    if ok:
        w, h0 = d['warm'], d['h0']
        line += (f" h0_dec={h0['agg_decode_tps']:.2f} h0_e2e={h0['e2e_tps']:.2f}"
                 f" warm_dec={statistics.mean(x['agg_decode_tps'] for x in w):.2f}"
                 f" warm_e2e={statistics.mean(x['e2e_tps'] for x in w):.2f}"
                 f" stalls={h0['stalls_ge_500ms'] + sum(x['stalls_ge_500ms'] for x in w)} minfree={min(frees) if frees else None}")
    print(line, flush=True)
    return ok


def main():
    for c in CONC:
        arms = ['base', 'cand', 'base'] if ORDER == 'aba' else ['cand', 'base', 'cand']
        for i, arm in enumerate(arms):
            if not launch(f'{ORDER}-c{c}-{arm}-{i}', arm, c):
                print('BRACKET FAILURE, stopping', flush=True)
                sys.exit(1)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
