#!/usr/bin/env python3
"""Internal run one cold ABBA arm: fresh basalt server (serve.server) + bench/speed_receipt.py. Adapted from internal run (DGX Spark #1)."""
import argparse, json, os, pathlib, re, shutil, signal, subprocess, sys, threading, time, urllib.request

I = pathlib.Path.home() / "run"
PYTHON = str(I / "venv/bin/python")
MODEL = str(pathlib.Path.home() / "models/Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(I / "src/data/profiles/qwen4exp-40x256.prof")
SPEED_RECEIPT = str(I / "bench/speed_receipt.py")

def wait_ready(port, proc, timeout=900):
    url = f"http://127.0.0.1:{port}/v1/models"; t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")

def main():
    argv = sys.argv[1:]; extra = []
    if "--" in argv:
        k = argv.index("--"); argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser()
    for f in ("--out-dir", "--engine-bin", "--serve-dir", "--engine-label", "--drafter-label"):
        ap.add_argument(f, required=True)
    ap.add_argument("--port", type=int, default=18170)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--concurrency", default="1,4,8,16,32")
    ap.add_argument("--contexts", default="8192")
    ap.add_argument("--max-context", default="8848")
    ap.add_argument("--max-running", default="32")
    ap.add_argument("--max-tokens", default="200")
    ap.add_argument("--workloads", default="code,structured")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, "-m", "serve.server", "--host", "127.0.0.1", "--model", MODEL, "--alias", "qwen4",
           "--engine-bin", a.engine_bin, "--port", str(a.port), "--max-running", a.max_running,
           "--max-context", a.max_context, "--expert-cache", "10240", "--expert-profile", PROFILE,
           "--vram-elastic", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
           "--prompt-cache", "0", "--answer-room", "0", *extra]
    (out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")
    srv_log = open(out / "server.log", "w")
    env = dict(os.environ); env["PYTHONPATH"] = a.serve_dir
    proc = subprocess.Popen(cmd, cwd=a.serve_dir, stdout=srv_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    stop = [False]
    def sampler():
        peak = 0; minavail = 10**12
        while not stop[0]:
            try:
                sid = os.getsid(proc.pid); rss = 0
                for pd in os.listdir("/proc"):
                    if not pd.isdigit(): continue
                    try:
                        if os.getsid(int(pd)) != sid: continue
                        for line in open(f"/proc/{pd}/status"):
                            if line.startswith("VmRSS:"): rss += int(line.split()[1])
                    except (OSError, ValueError):
                        continue
                peak = max(peak, rss)
                minavail = min(minavail, int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]))
                (out / "peak_rss_kib").write_text(f"{peak}\n"); (out / "min_memavail_kib").write_text(f"{minavail}\n")
            except Exception:
                pass
            time.sleep(1.0)
    threading.Thread(target=sampler, daemon=True).start()
    rc = 97
    try:
        wait_ready(a.port, proc)
        rc = subprocess.run([PYTHON, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1",
            "--model", "qwen4", "--engine", a.engine_label, "--quant", "nvfp4", "--card", "DGX Spark #4",
            "--drafter", a.drafter_label, "--profile", "iterate", "--contexts", a.contexts, "--concurrency", a.concurrency,
            "--workloads", a.workloads, "--reps", str(a.reps), "--max-tokens", a.max_tokens,
            "--temperature", "0.0", "--calibrate-prompts", "--cal-cache", str(I / "abba/cal-cache.json"),
            "--out", str(out / "receipt.json")],
            check=False, stdout=open(out / "bench.log", "w"), stderr=subprocess.STDOUT).returncode
    except Exception as e:
        (out / "error.txt").write_text(str(e) + "\n")
    finally:
        stop[0] = True
        try: os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
        srv_log.close()
        m = re.search(r"engine log: (\S+)", (out / "server.log").read_text(errors="replace"))
        if m and os.path.exists(m.group(1)):
            shutil.copy(m.group(1), out / "engine.log")
    sys.exit(rc)

if __name__ == "__main__":
    main()
