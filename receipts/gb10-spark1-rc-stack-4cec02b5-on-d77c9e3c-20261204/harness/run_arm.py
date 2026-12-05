"""Item #187 one cold ABBA arm on spark1: fresh basalt serve.server, then two speed_receipt.py sweeps on the same server:
  (1) --profile qualify (8K calibrated, c=1,4,8, code/prose/structured, 3 reps, 400 tok)
  (2) high-C cell c=16,32 (8K calibrated, code/structured, 2 reps, 200 tok; Item #153 settings). Prefill not benchmarked."""
import argparse, json, os, pathlib, re, shutil, signal, subprocess, sys, threading, time, urllib.request
H = pathlib.Path(__file__).resolve().parent
R = H.parent
PYTHON = "/home/lasse/.venvs/sgbench/bin/python"
MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/home/lasse/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof"
SPEED_RECEIPT = str(H / "speed_receipt.py")

def wait_ready(port, proc, timeout=900):
    url = f"http://127.0.0.1:{port}/v1/models"; t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200: return
        except Exception: pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")

def main():
    argv = sys.argv[1:]; extra = []
    if "--" in argv:
        k = argv.index("--"); argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser()
    for f in ("--out-dir", "--engine-bin", "--serve-dir", "--engine-label", "--drafter-label"):
        ap.add_argument(f, required=True)
    ap.add_argument("--port", type=int, default=18187)
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, "-m", "serve.server", "--host", "127.0.0.1", "--model", MODEL, "--alias", "qwen4",
           "--engine-bin", a.engine_bin, "--port", str(a.port), "--max-running", "32",
           "--max-context", "8848", "--expert-cache", "10240", "--expert-profile", PROFILE,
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
                    except (OSError, ValueError): continue
                peak = max(peak, rss)
                minavail = min(minavail, int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]))
                (out / "peak_rss_kib").write_text(f"{peak}\n"); (out / "min_memavail_kib").write_text(f"{minavail}\n")
            except Exception: pass
            time.sleep(1.0)
    threading.Thread(target=sampler, daemon=True).start()
    rc = 97
    common = [PYTHON, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1", "--model", "qwen4",
              "--engine", a.engine_label, "--quant", "nvfp4", "--card", "spark1", "--drafter", a.drafter_label,
              "--temperature", "0.0", "--calibrate-prompts", "--cal-cache", str(R / "cal-cache.json"), "--nonce-seed", "item187-abba"]
    try:
        wait_ready(a.port, proc)
        rc1 = subprocess.run(common + ["--profile", "qualify", "--out", str(out / "receipt_qualify.json")],
                             stdout=open(out / "bench_qualify.log", "w"), stderr=subprocess.STDOUT).returncode
        rc2 = subprocess.run(common + ["--profile", "qualify", "--contexts", "8192", "--concurrency", "16,32",
                                       "--workloads", "code,structured", "--reps", "2", "--max-tokens", "200",
                                       "--out", str(out / "receipt_hic.json")],
                             stdout=open(out / "bench_hic.log", "w"), stderr=subprocess.STDOUT).returncode
        rc = rc1 or rc2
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
        if m and os.path.exists(m.group(1)): shutil.copy(m.group(1), out / "engine.log")
    sys.exit(rc)

if __name__ == "__main__":
    main()
