#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #221 (Optbot #203) pack-vs-pack cold bracketed ABBA on RTX 5090 box (RTX 5090 32 GB, sm_120a).
Untouched RC1 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc, CAS sha256 72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a
(serve layer from basalt-lab 8ebdcf00 = 4e74c440 + converter-only changes). Arms differ ONLY in the pack:
  P  current RTX 5090 box pack  ~/models/Qwen4-35B-A3B-NVFP4.basalt (RadixArk NVFP4 experts, Q6_K dense)
  E  Pack A    Enntity GPTQ NVFP4 experts (lossless type-40 repack) + GPTQ-MXFP8 dense -> Q6_K
  Q  Pack A-Q8 Enntity GPTQ NVFP4 experts + GPTQ-MXFP8 dense -> Q8_0 (--dense-q8-0)
Order per panel: P1 -> E1 -> Q1 -> Q2 -> E2 -> P2 (fresh server per leg). Prefill skipped (owner policy).
Panels: plain-8k (--spec 0, c=1,8) and df2-8k (--spec 8 + RadixArk DFlash2 dir, c=1,8); df2-8k-Eemb: Pack A with its
embedded (--into) DFlash2 section via --drafter dflash2-nvfp4, c=1,8, one leg (functional check of the attach).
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


ROOT = Path("<work>/qwen4-work/item221-enntity-8ebdcf00")
WORK = ROOT.parent
MODELS = Path.home() / "models"
SERVE_SRC = ROOT / "src"
SERVER_PYTHON = Path.home() / "runs/basalt5090/py/bin/python"
MODEL = "RadixArk--Qwen4-35B-A3B-NVFP4"
PORT = "24998"
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
CAL_CACHE = ROOT / "speed/cal_cache.json"
BIN = ROOT / "bins/basalt-4e74c440"
BASE_EXP = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
PACKS = {
    "P": MODELS / "Qwen4-35B-A3B-NVFP4.basalt",
    "E": ROOT / "packs/Qwen4-35B-A3B-Enntity-GPTQ-NVFP4-Q6K.basalt",
    "Q": ROOT / "packs/Qwen4-35B-A3B-Enntity-GPTQ-NVFP4-Q8D.basalt",
}
ARMS = {k: ("direct", BASE_EXP) for k in PACKS}
ORDER = ["P1", "E1", "Q1", "Q2", "E2", "P2"]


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


def run_leg(
    leg_name: str,
    arm: str,
    spec: int,
    max_running: int,
    max_context: int,
    *,
    profile: str,
    contexts: str,
    workloads: str,
    concurrency: str,
    reps: int,
    max_tokens: int,
    nonce_seed: str,
    timeout_s: int = 1200,
    embedded_drafter: bool = False,
):
    out = ROOT / "speed" / leg_name
    if (out / "leg_done.json").exists():
        print(f"[skip] {leg_name} already completed", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    ple, exp_str = ARMS[arm]
    cmd = [
        str(SERVER_PYTHON), "-m", "serve.server",
        "--alias", MODEL, "--host", "127.0.0.1", "--port", PORT, "--gpu", "0",
        "--answer-room", "0", "--engine-bin", str(BIN),
        "--model", str(PACKS[arm]),
        "--max-context", str(max_context), "--max-running", str(max_running),
        "--expert-profile", str(WORK / "qwen4exp-40x256.prof"),
        "--expert-cache", "10240", "--resident-experts",
        "--ple-io", ple, "--kv", "int8",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024",
        "--checkpoint-pool-mib", "0", "--prompt-cache", "0",
        "--exp", exp_str,
        "--spec", str(spec),
    ] + ((["--drafter", "dflash2-nvfp4"] if embedded_drafter else ["--dflash2", str(MODELS / "RadixArk--Qwen4-35B-A3B-Dflash2")]) if spec else [])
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
    mem_before = subprocess.check_output(["free", "-m"], text=True)
    print(f"=== Starting {leg_name} (arm={arm} ple-io={ple} spec={spec} exp={exp_str}, ctx={contexts}, c={concurrency}, mr={max_running}) ===", flush=True)
    env = dict(os.environ, PYTHONPATH=str(SERVE_SRC), XDG_CACHE_HOME=str(out / "cache"), PYTHONUNBUFFERED="1")
    with (out / "board.csv").open("w") as board:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=board,
        )
        server = subprocess.Popen(cmd, env=env, cwd=str(SERVE_SRC), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        thread = threading.Thread(target=log_server)
        thread.start()
        try:
            if not ready.wait(timeout=180) or server.poll() is not None or log_path is None:
                raise RuntimeError(f"Server did not load for {leg_name}; see {out}/server.log")
            bench = [
                sys.executable, "-u", str(ROOT / "harness/speed_receipt.py"),
                "--base-url", BASE_URL, "--model", MODEL,
                "--engine", f"basalt-4e74c440-pack{arm}" + ("-embdf2" if embedded_drafter else ""), "--quant", "nvfp4", "--card", "rtx5090",
                "--profile", profile,
                "--drafter", "dflash2" if spec else "none",
                "--temperature", "0", "--contexts", contexts,
                "--concurrency", concurrency,
                "--workloads", workloads,
                "--reps", str(reps),
                "--max-tokens", str(max_tokens),
                "--calibrate-prompts", "--cal-cache", str(CAL_CACHE),
                "--prompt-token-tolerance-pct", "1",
                "--nonce-seed", nonce_seed,
                "--out", str(out / "receipt.json"),
            ]
            (out / "bench-command.txt").write_text(shlex.join(bench) + "\n")
            mem_loaded = subprocess.check_output(["free", "-m"], text=True)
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
    doorbell_lines = [l for l in eng_text.splitlines() if "doorbell" in l.lower()]
    ple_lines = [l.strip() for l in eng_text.splitlines() if re.search(r"\bPLE\b|PleReader|ple-io|ple_io", l)]
    ple_staged = any("staged in anonymous RAM" in l for l in ple_lines)
    ple_fallback = any("falling back to file mapping" in l for l in ple_lines)
    if ple == "ram" and (not ple_staged or ple_fallback):
        raise RuntimeError(f"{leg_name}: expected PLE RAM staging, got {ple_lines}")
    if ple == "direct" and ple_staged:
        raise RuntimeError(f"{leg_name}: --ple-io direct unexpectedly staged PLE in RAM")
    (out / "ple_log.txt").write_text("\n".join(ple_lines) + "\n")
    (out / "free_m.txt").write_text("# before server start\n" + mem_before + "# after weights loaded\n" + mem_loaded)
    residency = {
        "min_expert_cache_slots": min(cache) if cache else None,
        "max_expert_cache_slots": max(cache) if cache else None,
        "max_cpu_experts_per_layer": max(cpu, default=0.0),
        "full_10240": (min(cache) == 10240) if cache else False,
        "doorbell_mentions": len(doorbell_lines),
        "ple_io": ple,
        "ple_ram_staged": ple_staged,
        "ple_file_mapping_fallback": ple_fallback,
        "ple_lock_incomplete": any("lock incomplete" in l for l in ple_lines),
        "ple_log": ple_lines[:20],
    }
    (out / "residency.json").write_text(json.dumps(residency, indent=2) + "\n")
    done_rows = parse_server_telemetry(srv_text, min_tg=max(10, max_tokens - 5))
    board_stats = parse_board_csv(out / "board.csv")
    meta = {
        "leg": leg_name,
        "commit": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        "converter_commit": "8ebdcf00d5b65cd3d94cbce68d035988e439d404",
        "arm": arm,
        "pack": str(PACKS[arm]),
        "embedded_drafter": embedded_drafter,
        "ple_io": ple,
        "spec": spec,
        "max_running": max_running,
        "max_context": max_context,
        "contexts": contexts,
        "exp": exp_str,
        "residency": residency,
        "board": board_stats,
        "telemetry_rows": done_rows,
    }
    (out / "leg_done.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== Finished {leg_name}: residency={residency} board={board_stats} rows={len(done_rows)} ===", flush=True)


def terminate(_signum, _frame):
    raise SystemExit(143)


PANELS = {
    "plain-8k": dict(spec=0, concurrency="1,8", nonce_seed="item221-plain-8k-v1", timeout_s=1500, order=ORDER),
    "df2-8k": dict(spec=8, concurrency="1,8", nonce_seed="item221-df2-8k-v1", timeout_s=1500, order=ORDER),
    "df2-8k-Eemb": dict(spec=8, concurrency="1,8", nonce_seed="item221-df2-8k-v1", timeout_s=1500, order=["E1"], embedded=True),
}


def main():
    signal.signal(signal.SIGTERM, terminate)
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="plain-8k,df2-8k,df2-8k-Eemb")
    args = ap.parse_args()

    for k, p in PACKS.items():
        if not p.exists():
            raise RuntimeError(f"pack {k} missing: {p}")

    with (WORK / "wave3/gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for panel in args.panels.split(","):
            cfg = PANELS[panel]
            for leg in cfg["order"]:
                run_leg(
                    f"{panel}-{leg}", leg[0], cfg["spec"], 32, 8704,
                    profile="iterate", contexts="8192", workloads="code,structured",
                    concurrency=cfg["concurrency"], reps=2, max_tokens=200,
                    nonce_seed=cfg["nonce_seed"], timeout_s=cfg["timeout_s"],
                    embedded_drafter=cfg.get("embedded", False),
                )


if __name__ == "__main__":
    main()
