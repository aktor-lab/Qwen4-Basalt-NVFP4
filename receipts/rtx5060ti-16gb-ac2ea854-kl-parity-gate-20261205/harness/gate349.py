"""Internal run part (b): exact greedy parity inside profile ac2ea854 (B) on RTX 5060 Ti box, host-side orchestrator.
--deterministic-parity, DF2 (explicit RadixArk drafter) vs --spec 0, internal run gate prompts (exact 8,192-token
fixtures + rotated padding, 256 greedy tokens): max-running 1 (solo x4, slots 6300), 4 (solo x4 + bgen4, slots 6200),
8 (solo x4 + bgen4 + bgen8, slots 5600; identical to the internal run gate). Resumable via run349.sh / measure349.py.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json, os, pathlib, subprocess, sys, time

ROOT = pathlib.Path("<work>/qwen4-bench/run")
LOGS = ROOT / "logs"
SLOTS = {1: "6300", 4: "6200", 8: "5600"}
NEW = "256"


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
            print(f"RAM GUARD TIMEOUT {tag}", flush=True); sys.exit(3)
        time.sleep(20)
    t1 = time.time()
    rc = subprocess.run(["./run349.sh", tag, *argv], cwd=ROOT, env=dict(os.environ, TMO=str(tmo)),
                        stdout=open(LOGS / f"{tag}.wrapper", "w"), stderr=subprocess.STDOUT).returncode
    try:
        d = json.loads(jp.read_text())
    except Exception:
        d = {}
    rows = d.get("rows", [])
    ok = rc == 0 and rows and not d.get("error")
    print(f"{'OK' if ok else 'FAIL'} {tag} rc={rc} {time.time()-t1:.0f}s acc={d.get('drafts_accepted')}/{d.get('drafts_offered')} err={d.get('error')}", flush=True)
    return ok


def main():
    LOGS.mkdir(exist_ok=True)
    subprocess.run("nvidia-smi -i 0 -q -d CLOCK,POWER,PERFORMANCE > logs/clocks-start.txt; "
                   "nvidia-smi -i 0 --query-gpu=name,driver_version,power.limit,power.default_limit,enforced.power.limit,clocks.max.sm,clocks.max.mem,pstate,clocks_event_reasons.applications_clocks_setting --format=csv > logs/clocks-start.csv",
                   shell=True, cwd=ROOT)
    fails = 0
    for c in (1, 4, 8):
        for mode in ("df2", "spec0"):
            fails += not launch(f"gate-B-c{c}-{mode}", "gate", "B", mode, str(c), SLOTS[c], "1", "1", NEW)
    subprocess.run("nvidia-smi -i 0 -q -d CLOCK,POWER,PERFORMANCE > logs/clocks-gate-end.txt", shell=True, cwd=ROOT)
    print(f"GATE349_DONE fails={fails}", flush=True)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
