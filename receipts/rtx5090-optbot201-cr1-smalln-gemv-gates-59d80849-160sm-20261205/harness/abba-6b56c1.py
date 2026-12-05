#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #292 (card 003-optbot201-cr1-smalln-gemv-gates-160sm-screen) on RTX 5090 box (RTX 5090 32 GB, 170 SMs, sm_120a).
Single-binary per-lever cold ABBA (CR-1 59d80849 CAS), fresh server per leg, order A->B1->B2->B12->B12->B2->B1->A per mode
(Item #247 order), 8K int8, decode + concurrency only (c=1,4,8), workloads prose,code,conv,structured, --spec 8 DFlash2 and --spec 0.
Adapted from the Item #282 driver. Zero builds on RTX 5090 box. No sudo, stock clocks, power limit read-only.
"""
import argparse
import fcntl
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import threading
from pathlib import Path


ROOT = Path(os.environ.get("ITEM292_ROOT", "<work>/qwen4-work/item292-cr1-160sm-59d80849"))
WORK = ROOT.parent
MODELS = Path.home() / "models"
SERVE_SRC = ROOT / "src-cand"
SERVER_PYTHON = Path.home() / "runs/basalt5090/py/bin/python"
MODEL = "RadixArk--Qwen4-35B-A3B-NVFP4"
PORT = "24992"
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
CAL_CACHE = ROOT / "speed/cal_cache.json"
BINS = json.loads((ROOT / "bins.json").read_text())
BINARY = Path(BINS["cand"])
COMMIT = "59d808499a9445b494770f6e61606cb74bc1219e"
BASE_EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
LEVERS = {
    "A": "dense_tc_one_splitk=0,gates_wide_grid=0",
    "B1": "dense_tc_one_splitk=1,gates_wide_grid=0",
    "B2": "dense_tc_one_splitk=0,gates_wide_grid=1",
    "B12": "dense_tc_one_splitk=1,gates_wide_grid=1",
}
ORDER = ["A", "B1", "B2", "B12", "B12", "B2", "B1", "A"]
MAX_RUNNING = 8
MAX_CONTEXT = 8704
PANELS = {"spec8": 8, "spec0": 0}
CONC = "1,4,8"
WORKLOADS = "prose,code,conv,structured"


def parse_server_telemetry(server_log_text: str, min_tg: int = 100):
    done_lines = []
    pat = re.compile(
        r"\[server\]\s+s\d+\s+done\s+pp=(\d+)/\d+c\s+([0-9.]+)s(?:\s+([0-9.]+)t/s)?\s+"
        r"tg=(\d+)\s+([0-9.]+)t/s(?:\s+acc=(\d+)%\s+dl=([0-9.]+))?\s+ttft=([0-9.]+)s"
    )
    for line in server_log_text.splitlines():
        m = pat.search(line)
        if not m:
            continue
        tg = int(m.group(4))
        if tg < min_tg:
            continue
        tps = float(m.group(5))
        acc = int(m.group(6)) if m.group(6) is not None else None
        dl = float(m.group(7)) if m.group(7) is not None else None
        ms_per_win = (1000.0 * dl / tps) if (dl is not None and tps > 0) else (1000.0 / tps if tps > 0 else None)
        done_lines.append({
            "pp": int(m.group(1)),
            "tg": tg,
            "tps": tps,
            "acc_pct": acc,
            "dl": dl,
            "ms_per_win": round(ms_per_win, 4) if ms_per_win is not None else None,
            "ttft_s": float(m.group(8)),
        })
    return done_lines


def parse_board_csv(board_path: Path):
    vrams, sm_clks, powers, temps = [], [], [], []
    act_clks, act_powers = [], []
    if not board_path.exists():
        return {}
    for line in board_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            v, clk, pwr, tmp = float(parts[1]), float(parts[2]), float(parts[5]), float(parts[7])
            vrams.append(v)
            sm_clks.append(clk)
            powers.append(pwr)
            temps.append(tmp)
            if pwr >= 150.0:
                act_clks.append(clk)
                act_powers.append(pwr)
        except ValueError:
            pass
    if not vrams:
        return {}
    return {
        "peak_vram_mib": round(max(vrams), 1),
        "steady_vram_mib": round(statistics.median(vrams[-25:]), 1),
        "median_sm_mhz": round(statistics.median(sm_clks), 1),
        "active_median_sm_mhz": round(statistics.median(act_clks), 1) if act_clks else None,
        "active_median_power_w": round(statistics.median(act_powers), 1) if act_powers else None,
        "peak_power_w": round(max(powers), 1),
        "max_temp_c": round(max(temps), 1),
    }


def run_leg(panel, leg, arm_name, spec, concurrency, *, reps=2, max_tokens=200, timeout_s=3600):
    out = ROOT / "speed" / panel / leg
    if (out / "leg_done.json").exists():
        print(f"[skip] {panel}/{leg} already completed", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    exp_str = BASE_EXP + "," + LEVERS[arm_name]
    binary = BINARY
    cmd = [
        str(SERVER_PYTHON), "-m", "serve.server",
        "--alias", MODEL, "--host", "127.0.0.1", "--port", PORT, "--gpu", "0",
        "--answer-room", "0", "--engine-bin", str(binary),
        "--model", str(MODELS / "Qwen4-35B-A3B-NVFP4.basalt"),
        "--max-context", str(MAX_CONTEXT), "--max-running", str(MAX_RUNNING),
        "--expert-profile", str(WORK / "qwen4exp-40x256.prof"),
        "--expert-cache", "10240", "--resident-experts",
        "--ple-io", "direct", "--kv", "int8",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024",
        "--checkpoint-pool-mib", "0", "--prompt-cache", "0",
        "--exp", exp_str,
        "--spec", str(spec),
    ] + (["--dflash2", str(MODELS / "RadixArk--Qwen4-35B-A3B-Dflash2")] if spec else [])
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

    busy = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip()
    if busy:
        raise RuntimeError(f"GPU already has active compute processes: {busy}")
    print(f"=== Starting {panel}/{leg} (bin={binary.parent.name[:8]} spec={spec} exp={exp_str}, c={concurrency}) ===", flush=True)
    env = dict(os.environ, PYTHONPATH=str(SERVE_SRC), XDG_CACHE_HOME=str(out / "cache"), PYTHONUNBUFFERED="1")
    with (out / "board.csv").open("w") as board:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=board,
        )
        server = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        thread = threading.Thread(target=log_server)
        thread.start()
        try:
            if not ready.wait(timeout=300) or server.poll() is not None or log_path is None:
                raise RuntimeError(f"Server did not load for {panel}/{leg}; see {out}/server.log")
            bench = [
                sys.executable, "-u", str(ROOT / "harness/speed_receipt.py"),
                "--base-url", BASE_URL, "--model", MODEL,
                "--engine", f"basalt-{COMMIT[:8]}-cr1-{arm_name}-{panel}",
                "--quant", "nvfp4", "--card", "rtx5090",
                "--profile", "iterate",
                "--drafter", "dflash2" if spec else "none",
                "--temperature", "0", "--contexts", "8192",
                "--concurrency", concurrency,
                "--workloads", WORKLOADS,
                "--reps", str(reps),
                "--max-tokens", str(max_tokens),
                "--calibrate-prompts", "--cal-cache", str(CAL_CACHE),
                "--prompt-token-tolerance-pct", "1",
                "--nonce-seed", f"item292-{panel}-v1",
                "--out", str(out / "receipt.json"),
            ]
            (out / "bench-command.txt").write_text(shlex.join(bench) + "\n")
            subprocess.run(bench, check=True, timeout=timeout_s)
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

    eng_text = (out / "engine.log").read_text() if (out / "engine.log").exists() else ""
    srv_text = (out / "server.log").read_text() if (out / "server.log").exists() else ""
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", eng_text)]
    cpu = [float(n) for n in re.findall(r"([0-9.]+) CPU experts", eng_text)]
    residency = {
        "min_expert_cache_slots": min(cache) if cache else None,
        "max_expert_cache_slots": max(cache) if cache else None,
        "max_cpu_experts_per_layer": max(cpu, default=0.0),
        "full_10240": (min(cache) == 10240) if cache else False,
        "bwait_mentions": srv_text.count("BWAIT") + eng_text.count("BWAIT"),
    }
    meta = {
        "panel": panel, "leg": leg, "arm": arm_name,
        "binary_sha256": binary.parent.name, "commit": COMMIT,
        "spec": spec, "concurrency": concurrency, "max_running": MAX_RUNNING, "max_context": MAX_CONTEXT,
        "exp": exp_str, "residency": residency,
        "board": parse_board_csv(out / "board.csv"),
        "telemetry_rows": parse_server_telemetry(srv_text, min_tg=max(10, max_tokens - 5)),
    }
    (out / "leg_done.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== Finished {panel}/{leg}: residency={residency} board={meta['board']} rows={len(meta['telemetry_rows'])} ===", flush=True)


def terminate(_signum, _frame):
    raise SystemExit(143)


def main():
    signal.signal(signal.SIGTERM, terminate)
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default=",".join(PANELS))
    args = ap.parse_args()
    gp = ROOT / "parity/gate_pass.json"
    if not gp.exists() or json.loads(gp.read_text()).get("status") != "PASS":
        raise RuntimeError(f"Exact parity gate has not passed ({gp})")
    with (WORK / "wave3/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for panel in args.panels.split(","):
            for i, arm in enumerate(ORDER, 1):
                run_leg(panel, f"{i}_{arm}", arm, PANELS[panel], CONC)


if __name__ == "__main__":
    main()
