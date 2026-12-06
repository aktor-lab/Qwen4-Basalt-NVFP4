#!/usr/bin/env python3
"""Internal run release-gate extras on the new head 96d5198d (same scope as GB10 internal run): one cold server launched the README
way (tools/start.sh --tier <tier> default dflash2 mode: the pack's bundled DFlash2 via the auto rule) with --context 132096
--max-running 8, plus `-- --python <venv> --answer-room 0 --alias qwen4`, under memguard.sh 2.5/4s/1.0; then
tools/longctx_soak.py retrieval (16K/64K/~127K x 2 docs x 3 needles at depths 0.1/0.5/0.9) and soak (c=8, 32K-token unique
docs, 400 tok, 900 s). Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import argparse, json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path

from cfg359 import PACK, PROFILE, PY, ROOT, TIER, bins

ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="H"); ap.add_argument("--port", type=int, default=18359)
ap.add_argument("--duration-s", type=int, default=900); ap.add_argument("--tests", default="retrieval,soak")
a = ap.parse_args()
out = ROOT / "longsoak" / a.arm
out.mkdir(parents=True, exist_ok=True)
H = ROOT / "harness"
cmd = ["bash", str(H / "start.sh"), "--tier", TIER, "--basalt-bin", bins()[a.arm], "--model", PACK, "--profile", PROFILE,
       "--context", "132096", "--max-running", "8", "--port", str(a.port), "--",
       "--python", PY, "--answer-room", "0", "--alias", "qwen4"]
dry = subprocess.run(cmd[:-7] + ["--dry-run"] + cmd[-7:], capture_output=True, text=True, check=True)
(out / "launch.txt").write_text(" ".join(cmd) + "\n" + dry.stdout + dry.stderr)
srv_log = open(out / "server.log", "w")
import glob
LOG_SIZES = {f: os.path.getsize(f) for f in glob.glob(os.path.expanduser("~/.cache/basalt/*/engine.log"))}
proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True)
gpid = out / "guard.pid"
subprocess.run(["bash", str(H / "memguard.sh"), "start", f"pid:{proc.pid}", "2.5", str(out / "guard.log"), str(gpid), "4", "1.0"],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
nvs = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used",
                        "--format=csv,nounits", "-lms", "2000"], stdout=open(out / "nvsmi.csv", "w"))
stop, minavail = [False], [10 ** 12]


def sampler():
    while not stop[0]:
        try:
            minavail[0] = min(minavail[0], int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]))
        except Exception:
            pass
        time.sleep(1.0)


threading.Thread(target=sampler, daemon=True).start()
res = {"arm": a.arm, "binary": bins()[a.arm]}
try:
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if time.time() - t0 > 900:
            raise RuntimeError("server not ready after 900s")
        time.sleep(0.5)
    res["ready_s"] = round(time.time() - t0, 1)
    base = f"http://127.0.0.1:{a.port}/v1"
    for test, extra in [t for t in (("retrieval", []), ("soak", ["--duration-s", str(a.duration_s)])) if t[0] in a.tests.split(",")]:
        r = subprocess.run([sys.executable, str(H / "longctx_soak.py"), test, "--base-url", base, "--model", "qwen4",
                            "--out", str(out / f"{test}.json"), *extra], stdout=open(out / f"{test}.log", "w"), stderr=subprocess.STDOUT)
        res[f"{test}_rc"] = r.returncode
        print(test, "rc", r.returncode, flush=True)
except Exception as e:
    res["error"] = str(e)
finally:
    stop[0] = True
    nvs.terminate()
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
    subprocess.run(["bash", str(H / "memguard.sh"), "stop", str(gpid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    srv_log.close()
    m = re.search(r"engine log: (\S+)", (out / "server.log").read_text(errors="replace"))
    if m and os.path.exists(m.group(1)):
        # the server appends to a shared per-model engine.log: keep only this run's part
        with open(m.group(1), "rb") as f:
            f.seek(LOG_SIZES.get(m.group(1), 0)); (out / "engine.log").write_bytes(f.read())
eng = (out / "engine.log").read_text(errors="replace") if (out / "engine.log").exists() else ""
res["auto_df2_default_line"] = "on the NVFP4 engine (default" in eng
res["drafter_lines"] = [ln.strip()[:200] for ln in eng.splitlines() if "drafter" in ln.lower()][:6]
res["min_memavail_mib"] = round(minavail[0] / 1024, 1)
res["memguard_trips"] = sum(1 for ln in (out / "guard.log").read_text(errors="replace").splitlines() if "kill" in ln.lower()) if (out / "guard.log").exists() else None
(out / "arm_summary.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
sys.exit(0 if all(res.get(f"{t}_rc") == 0 for t in a.tests.split(",")) else 1)
