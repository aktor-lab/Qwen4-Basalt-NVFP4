"""Internal run orchestrator on RTX 5060 Ti box (host side). Resumable: a launch whose logs/<tag>.json already parses is skipped.
Order: (1) --deterministic-parity gate DF2 vs --spec 0 (solo x4 + bgen4 + bgen8 at max-running 8, slots 5600);
(2) per c in 1,4,8: profile A1 -> B1 -> B2 -> A2 (A = shipped 2a49b086, B = ac2ea854), DF2 explicit RadixArk drafter;
(3) --spec 0 user-config (det=0) bench, profile A, same prompts, c=1/4/8 -> greedy parity vs DF2 A arms incl. bgen8;
(4) informational: bundled BF16 block drafter (no --dflash2), profile A, c=1/4/8.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path("<work>/qwen4-bench/run")
LOGS = ROOT / "logs"
SLOTS = {1: "6300", 4: "6200", 8: "5600"}
REPS, NEW = "3", "256"


def memavail_gib():
    return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20


def launch(tag, *argv, tmo=2400):
    jp = LOGS / f"{tag}.json"
    try:
        d = json.loads(jp.read_text())
        if not d.get("error") and not d.get("crash"):
            print(f"SKIP {tag} (done)", flush=True)
            return True
    except Exception:
        pass
    t0 = time.time()
    while memavail_gib() < 12.0:
        if time.time() - t0 > 1800:
            print(f"RAM GUARD TIMEOUT {tag}", flush=True)
            sys.exit(3)
        time.sleep(20)
    t1 = time.time()
    rc = subprocess.run(["./run337.sh", tag, *argv], cwd=ROOT, env=dict(os.environ, TMO=str(tmo)),
                        stdout=open(LOGS / f"{tag}.wrapper", "w"), stderr=subprocess.STDOUT).returncode
    try:
        d = json.loads(jp.read_text())
    except Exception:
        d = {}
    rows = d.get("rows", [])
    summ = " ".join(f"{r['workload'][:4]}{r['rep']}={r['decode_tps']:.1f}" for r in rows)
    ok = rc == 0 and rows and not d.get("error")
    print(f"{'OK' if ok else 'FAIL'} {tag} rc={rc} {time.time()-t1:.0f}s ready={d.get('ready_s')} acc={d.get('drafts_accepted')}/{d.get('drafts_offered')} "
          f"err={d.get('error')} {summ}", flush=True)
    return ok


def main():
    LOGS.mkdir(exist_ok=True)
    subprocess.run("nvidia-smi -i 0 -q -d CLOCK,POWER,PERFORMANCE > logs/clocks-start.txt; "
                   "nvidia-smi -i 0 --query-gpu=name,driver_version,power.limit,power.default_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,pstate --format=csv > logs/clocks-start.csv",
                   shell=True, cwd=ROOT)
    fails = 0
    # (1) deterministic-parity gate
    for mode in ("df2", "spec0"):
        fails += not launch(f"gate-det1-{mode}", "gate", "A", mode, "8", SLOTS[8], "1", "1", NEW)
    # (2) profile ABBA
    for c in (1, 4, 8):
        for i, arm in enumerate("ABBA"):
            fails += not launch(f"abba-c{c}-{arm}{i}", "bench", arm, "df2", str(c), SLOTS[c], "0", REPS, NEW)
    # (3) spec0 user-config parity reference
    for c in (1, 4, 8):
        fails += not launch(f"spec0-c{c}-A", "bench", "A", "spec0", str(c), SLOTS[c], "0", REPS, NEW, tmo=3600)
    # (4) bundled drafter informational row
    for c in (1, 4, 8):
        fails += not launch(f"bundled-c{c}-A", "bench", "A", "bundled", str(c), SLOTS[c], "0", REPS, NEW)
    subprocess.run("nvidia-smi -i 0 -q -d CLOCK,POWER,PERFORMANCE > logs/clocks-end.txt", shell=True, cwd=ROOT)
    print(f"ALL337_DONE fails={fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
