import argparse, json, os, pathlib, re, signal, subprocess, sys, time, urllib.request

PYTHON = "/home/lasse/.venvs/sgbench/bin/python"
MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/home/lasse/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof"
SPEED_RECEIPT = str(pathlib.Path(__file__).resolve().parent / "speed_receipt.py")

def wait_ready(port, proc, timeout=900):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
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
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k+1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--engine-bin", required=True)
    ap.add_argument("--serve-dir", required=True)
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--drafter-label", required=True)
    ap.add_argument("--port", type=int, default=18171)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--contexts", default="8192")
    ap.add_argument("--max-context", default="8848")
    ap.add_argument("--max-running", default="8")
    a = ap.parse_args(argv)
    out_dir = pathlib.Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, "-m", "serve.server", "--host", "127.0.0.1", "--model", MODEL, "--alias", "qwen4",
           "--engine-bin", a.engine_bin, "--port", str(a.port), "--max-running", a.max_running,
           "--max-context", a.max_context, "--expert-cache", "10240", "--expert-profile", PROFILE,
           "--vram-elastic", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
           "--prompt-cache", "0", "--answer-room", "0", *extra]
    (out_dir / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")
    srv_log = open(out_dir / "server.log", "w")
    env = dict(os.environ)
    env["PYTHONPATH"] = a.serve_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen(cmd, cwd=a.serve_dir, stdout=srv_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    stop = [False]
    def sampler():
        peak = 0
        while not stop[0]:
            try:
                rss = 0
                sid = os.getsid(proc.pid)
                for pd in os.listdir("/proc"):
                    if not pd.isdigit(): continue
                    try:
                        if os.getsid(int(pd)) != sid: continue
                        for line in open(f"/proc/{pd}/status"):
                            if line.startswith("VmRSS:"):
                                rss += int(line.split()[1])
                    except (OSError, ValueError):
                        continue
                peak = max(peak, rss)
                (out_dir / "peak_rss_kib").write_text(f"{peak}\n")
            except Exception:
                pass
            time.sleep(1.0)
    import threading
    th = threading.Thread(target=sampler, daemon=True); th.start()
    rc = 97
    try:
        wait_ready(a.port, proc)
        rc = subprocess.run([PYTHON, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1",
            "--model", "qwen4", "--engine", a.engine_label, "--quant", "nvfp4", "--card", "spark1",
            "--drafter", a.drafter_label, "--contexts", a.contexts, "--concurrency", a.concurrency,
            "--workloads", "code,prose,structured", "--reps", str(a.reps), "--max-tokens", "400",
            "--temperature", "0.0", "--calibrate-prompts", "--out", str(out_dir / "receipt.json")],
            check=False, stdout=open(out_dir / "bench.log", "w"), stderr=subprocess.STDOUT).returncode
    finally:
        stop[0] = True
        try: os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
        srv_log.close()
        # keep this arm's engine log (per-window step timing, accepted drafts)
        m = re.search(r"engine log: (\S+)", (out_dir / "server.log").read_text(errors="replace"))
        if m and os.path.exists(m.group(1)):
            import shutil; shutil.copy(m.group(1), out_dir / "engine.log")
    sys.exit(rc)

if __name__ == "__main__":
    main()
