#!/usr/bin/env python3
"""Internal run release-gate extras, one cold arm on DGX Spark #6 (GB10 sm_121a, stock clocks): fresh serve.server on the bundled-DF2 pack
85d2c8607e with NO --spec/--drafter flag (the 801d80df one-card auto-DF2 default path, dflash2-nvfp4), --max-context 132096,
--max-running 8, --prompt-cache 0, --answer-room 0, under memguard.sh 2.5/4s/1.0; then tools/longctx_soak.py retrieval
(16K/64K/~127K x 2 docs x 3 needles at depths 0.1/0.5/0.9) and soak (c=8, 32K-token unique docs, 400 tok, 900 s).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import argparse, json, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path

I = Path.home() / "qwen4-work/run"
I253 = Path.home() / "qwen4-work/run"
PACK = str(I253 / "packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(I / "src/data/profiles/qwen4exp-40x256.prof")
MEMGUARD = str(Path.home() / ".local/bin/memguard.sh")
TOOL = str(I / "q/tools/longctx_soak.py")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", required=True); ap.add_argument("--binary", required=True); ap.add_argument("--src", required=True)
ap.add_argument("--port", type=int, default=18325); ap.add_argument("--duration-s", type=int, default=900)
ap.add_argument("--tests", default="retrieval,soak")
a = ap.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, "-m", "serve.server", "--host", "127.0.0.1", "--model", PACK, "--alias", "qwen4", "--engine-bin", a.binary,
       "--port", str(a.port), "--vram-elastic", "--answer-room", "0", "--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
       "--max-context", "132096", "--max-running", "8", "--expert-cache", "10240", "--expert-profile", PROFILE,
       "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0", "--exp", EXP]
(out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")
srv_log = open(out / "server.log", "w")
proc = subprocess.Popen(cmd, cwd=a.src, stdout=srv_log, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONPATH=a.src),
                        start_new_session=True)
gpid = out / "guard.pid"
subprocess.run(["bash", MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(out / "guard.log"), str(gpid), "4", "1.0"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
nvs = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu,memory.used",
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
res = {"binary": a.binary}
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
        r = subprocess.run([sys.executable, TOOL, test, "--base-url", base, "--out", str(out / f"{test}.json"), *extra],
                           stdout=open(out / f"{test}.log", "w"), stderr=subprocess.STDOUT)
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
    subprocess.run(["bash", MEMGUARD, "stop", str(gpid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    srv_log.close()
    m = re.search(r"engine log: (\S+)", (out / "server.log").read_text(errors="replace"))
    if m and os.path.exists(m.group(1)):
        shutil.copy(m.group(1), out / "engine.log")
eng = (out / "engine.log").read_text(errors="replace") if (out / "engine.log").exists() else ""
res["drafter_lines"] = [ln.strip() for ln in eng.splitlines() if "drafter" in ln.lower()][:6]
res["min_memavail_mib"] = round(minavail[0] / 1024, 1)
res["memguard_trips"] = sum(1 for ln in (out / "guard.log").read_text(errors="replace").splitlines() if "kill" in ln.lower()) if (out / "guard.log").exists() else None
(out / "arm_summary.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res))
sys.exit(0 if all(res.get(f"{t}_rc") == 0 for t in a.tests.split(",")) else 1)
