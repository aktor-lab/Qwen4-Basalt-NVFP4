"""Item #228 one arm on spark1 GB10 (CAS 8925618a = RC 817913cb): fresh basalt serve.server, then named speed_receipt.py sweeps
on the same server. Sweeps:
  db    DecodeBench-matched: short prompts (no padding, ~60 tok), code+prose, c=1,2,4,8, 3 reps, 400 tok, T=0
  db248 screen: short prompts, code+prose, c=2,4,8, 2 reps, 400 tok, T=0
  q8k   standard 8K cells: --profile qualify (8K calibrated, code/prose/structured, 3 reps, 400 tok) at c=1,2,4,8
  i8k   8K iterate cells at c=2,4,8 (code/structured, 2 reps, 200 tok)
Prefill not benchmarked (owner directive)."""
import argparse, json, os, pathlib, re, shutil, signal, subprocess, sys, threading, time, urllib.request
H = pathlib.Path(__file__).resolve().parent
R = H.parent
PYTHON = "/home/lasse/.venvs/sgbench/bin/python"
MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/home/lasse/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof"
SPEED_RECEIPT = str(H / "speed_receipt.py")
SHORT = ["--contexts", "128", "--no-calibrate-prompts", "--no-verify-prompt-tokens", "--workloads", "code,prose", "--max-tokens", "400"]
SWEEPS = {
    "db": SHORT + ["--concurrency", "1,2,4,8", "--reps", "3"],
    "db248": SHORT + ["--concurrency", "2,4,8", "--reps", "2"],
    "q8k": ["--profile", "qualify", "--concurrency", "1,2,4,8", "--calibrate-prompts", "--cal-cache", str(R / "cal-cache.json")],
    "i8k": ["--profile", "iterate", "--concurrency", "2,4,8", "--calibrate-prompts", "--cal-cache", str(R / "cal-cache.json")],
}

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
    for f in ("--out-dir", "--engine-bin", "--serve-dir", "--engine-label", "--drafter-label", "--sweeps"):
        ap.add_argument(f, required=True)
    ap.add_argument("--port", type=int, default=18228)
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
              "--temperature", "0.0", "--nonce-seed", "item228"]
    try:
        wait_ready(a.port, proc)
        rc = 0
        for sw in a.sweeps.split(","):
            r = subprocess.run(common + SWEEPS[sw] + ["--out", str(out / f"receipt_{sw}.json")],
                               stdout=open(out / f"bench_{sw}.log", "w"), stderr=subprocess.STDOUT).returncode
            rc = rc or r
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
