#!/usr/bin/env python3
"""Internal run Arm C: one warm server + calibrated 8K speed receipt, server process group under memguard."""
import argparse, json, os, pathlib, signal, subprocess, sys, time, urllib.request
H = pathlib.Path.home(); W = H / "qwen4-work"; I = W / "run"
PYTHON = str(I / "venv/bin/python")
MODEL = str(W / "models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(H / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SPEED_RECEIPT = str(I / "speed_receipt.py")
MEMGUARD = str(I / "memguard.sh")

def wait_ready(port, proc, timeout=420):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None: raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200: return
        except Exception: pass
        time.sleep(1.0)
    raise RuntimeError("server not ready")

def main():
    argv = sys.argv[1:]; extra = []
    if "--" in argv: k = argv.index("--"); argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True); ap.add_argument("--tree", required=True)
    ap.add_argument("--engine-label", required=True); ap.add_argument("--port", type=int, default=18190)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--concurrency", default="1,4,8")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    tree = pathlib.Path(a.tree)
    cmd = [PYTHON, "-m", "serve.server", "--host", "127.0.0.1", "--model", MODEL, "--alias", "qwen4",
           "--engine-bin", str(tree / "bin/basalt"), "--port", str(a.port), "--max-running", "8", "--max-context", "8848",
           "--expert-cache", "10240", "--expert-profile", str(tree / "data/profiles/qwen4exp-40x256.prof"),
           "--vram-elastic", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0", "--answer-room", "0",
           "--spec", "8", "--dflash2", DRAFTER, *extra]
    (out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")
    log = open(out / "server.log", "w")
    env = dict(os.environ); env["PYTHONPATH"] = str(tree)
    proc = subprocess.Popen(cmd, cwd=str(tree), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    pf = str(out / "memguard.pid")
    subprocess.run([MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(out / "memguard.log"), pf, "4", "1.0"], check=True)
    try:
        wait_ready(a.port, proc)
        rc = subprocess.run([PYTHON, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1", "--model", "qwen4",
            "--engine", a.engine_label, "--quant", "nvfp4", "--card", "DGX Spark #2", "--drafter", "dflash2",
            "--contexts", "8192", "--concurrency", a.concurrency, "--workloads", "code,prose,structured",
            "--reps", str(a.reps), "--max-tokens", "400", "--temperature", "0", "--calibrate-prompts",
            "--out", str(out / "receipt.json")], check=False).returncode
        sys.exit(rc)
    finally:
        try: os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError: pass
        try: proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
        subprocess.run([MEMGUARD, "stop", pf]); log.close()

if __name__ == "__main__": main()
