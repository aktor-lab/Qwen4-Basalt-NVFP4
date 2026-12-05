"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Same-toolchain cold ABBA for Item #164: 4e74c440 and d77c9e3c both built on RTX 5090 box (CUDA 13.3 / GCC 14.2). Prefill not measured."""
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import threading

ROOT = Path.cwd()
WORK = ROOT.parent
MODELS = Path.home() / "models"
SERVE_SRC = WORK / "item4-screen/src-rebase1263"
SERVER_PYTHON = Path.home() / "runs/basalt5090/py/bin/python"
MODEL = "RadixArk--Qwen4-35B-A3B-NVFP4"
PORT = "24983"
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
BASE = "4e74c440"
CANDIDATE = "d77c9e3c"
ARMS = (("L1", BASE), ("C1", CANDIDATE), ("C2", CANDIDATE), ("L2", BASE))


def measure(arm, build, mode, context, widths):
    out = ROOT / "speed_st" / f"{arm}-{mode}-{context}"
    out.mkdir(parents=True, exist_ok=True)
    binary = ROOT / "bins" / (f"basalt-localbase-{build}" if build == BASE else f"basalt-cand-{build}")
    spec = ["--spec", "0"] if mode == "plain" else ["--spec", "8", "--dflash2", str(MODELS / "RadixArk--Qwen4-35B-A3B-Dflash2")]
    cmd = [str(SERVER_PYTHON), "-m", "serve.server", "--alias", MODEL, "--host", "127.0.0.1", "--port", PORT,
           "--gpu", "0", "--answer-room", "0", "--engine-bin", str(binary), "--model", str(MODELS / "Qwen4-35B-A3B-NVFP4.basalt"),
           "--max-context", str(context + 512), "--max-running", str(max(widths)), "--expert-profile", str(WORK / "qwen4exp-40x256.prof"),
           "--expert-cache", "10240", "--resident-experts", "--ple-io", "direct", "--kv", "int8", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
           "--suffix-draft", "0", "--pool-workers", "4", "--prefill-cpu-share", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024",
           "--checkpoint-pool-mib", "0", "--prompt-cache", "0", "--exp", "df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65", *spec]
    (out / "command.txt").write_text(shlex.join(cmd) + "\n")
    ready = threading.Event()
    log_path = None
    log_offset = 0

    def log_server():
        nonlocal log_path, log_offset
        with (out / "server.log").open("w", buffering=1) as log:
            for line in server.stdout:
                log.write(line)
                if "engine log: " in line:
                    log_path = Path(line.split("engine log: ", 1)[1].strip())
                    log_offset = log_path.stat().st_size if log_path.is_file() else 0
                if re.search(r"weights\s+loaded, ctx=", line):
                    ready.set()
            ready.set()

    busy = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError(f"GPU already has active compute processes: {busy}")
    print(f"Starting {arm} {mode} context={context}, widths={widths}", flush=True)
    env = dict(os.environ, PYTHONPATH=str(SERVE_SRC), XDG_CACHE_HOME=str(out / "cache"), PYTHONUNBUFFERED="1")
    with (out / "board.csv").open("w") as board:
        monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "200"], stdout=board)
        server = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        thread = threading.Thread(target=log_server)
        thread.start()
        try:
            if not ready.wait(timeout=180) or server.poll() is not None or log_path is None:
                raise RuntimeError(f"Server did not load, see {out.name}/server.log")
            bench = [sys.executable, "-u", str(ROOT / "harness/speed_receipt.py"), "--base-url", BASE_URL, "--model", MODEL,
                     "--engine", f"basalt-{build}", "--quant", "nvfp4", "--card", "rtx5090", "--profile", "iterate",
                     "--drafter", "none" if mode == "plain" else "dflash2", "--temperature", "0", "--contexts", str(context),
                     "--concurrency", ",".join(map(str, widths)), "--no-cal-cache", "--prompt-token-tolerance-pct", "1",
                     "--nonce-seed", "item164-slot0-drain-st-v1", "--out", str(out / "receipt.json")]
            (out / "bench-command.txt").write_text(shlex.join(bench) + "\n")
            subprocess.run(bench, check=True, timeout=1100)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()
            thread.join(timeout=10)
            monitor.terminate()
            monitor.wait(timeout=10)
            if log_path is not None and log_path.exists():
                with log_path.open("rb") as engine:
                    engine.seek(log_offset)
                    (out / "engine.log").write_bytes(engine.read())
    log = (out / "engine.log").read_text()
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", log)]
    cpu = [float(n) for n in re.findall(r"([0-9.]+) CPU experts", log)]
    if not cache:
        raise RuntimeError(f"Missing expert residency evidence in {out.name}")
    residency = {"min_expert_cache_slots": min(cache), "max_expert_cache_slots": max(cache),
                 "max_cpu_experts_per_layer": max(cpu, default=None)}
    (out / "residency.json").write_text(json.dumps(residency, indent=2) + "\n")
    print(f"Finished {out.name}: {residency}", flush=True)
    return min(cache) < 10240 or any(cpu)


def terminate(_signum, _frame):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, terminate)
assert json.loads((ROOT / "parity/summary.json").read_text())["passed"] is True
with (WORK / "wave3/gpu.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    plan = [("df2", 8192, [1]), ("plain", 8192, [1, 8, 16, 32])]
    for mode, context, widths in plan:
        for arm, build in ARMS:
            if (ROOT / "speed_st" / f"{arm}-{mode}-{context}" / "residency.json").exists():
                print(f"skip {arm}-{mode}-{context}", flush=True)
                continue
            measure(arm, build, mode, context, widths)
