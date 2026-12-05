#!/usr/bin/env python3
"""Item #154 cold ABBA arm runner on DGX Spark #2 (sm_121a) under memguard.sh.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
PYTHON = str(HOME / "qwen4-work/item19/venv/bin/python")
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SERVE_DIR = HOME / "qwen4-work/wt-item154-d77c9e3c"
PROFILE = str(SERVE_DIR / "data/profiles/qwen4exp-40x256.prof")
SPEED_RECEIPT = str(HOME / "qwen4/bench/speed_receipt.py")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_STR = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 600) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")


def capture_sys_stats(prefix: Path) -> None:
    mem_lines = [l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith(("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"))]
    vm_lines = [l for l in Path("/proc/vmstat").read_text().splitlines() if l.startswith("pswp")]
    prefix.with_suffix(".meminfo").write_text("\n".join(mem_lines) + "\n")
    prefix.with_suffix(".vmstat").write_text("\n".join(vm_lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--engine-bin", type=Path, required=True)
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--cal-cache", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18194)
    ap.add_argument("--nonce-seed", default="item154-sm121")
    a = ap.parse_args()

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "engine.sha256").write_text(f"{sha256_file(a.engine_bin)}  {a.engine_bin}\n")
    capture_sys_stats(out / "before")

    cmd = [
        PYTHON, "-m", "serve.server",
        "--host", "127.0.0.1",
        "--model", MODEL,
        "--alias", "qwen4",
        "--engine-bin", str(a.engine_bin),
        "--port", str(a.port),
        "--max-running", "8",
        "--max-context", "8848",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--vram-elastic",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--answer-room", "0",
        "--kv", "int8",
        "--ple-io", "mapped",
        "--suffix-draft", "0",
        "--spec", "8",
        "--dflash2", DRAFTER,
        "--exp", EXP_STR,
    ]
    (out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")

    srv_log = (out / "server.log").open("w", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SERVE_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.Popen(cmd, cwd=str(SERVE_DIR), stdout=srv_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    pf = out / "memguard.pid"
    subprocess.run([MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(out / "memguard.log"), str(pf), "4", "1.0"], check=True)

    stop = [False]
    stats = {"peak_rss_kib": 0, "min_memavail_kib": 10**12}

    def sampler() -> None:
        while not stop[0]:
            try:
                rss = 0
                sid = os.getsid(proc.pid)
                for pd in os.listdir("/proc"):
                    if not pd.isdigit():
                        continue
                    try:
                        if os.getsid(int(pd)) != sid:
                            continue
                        for line in open(f"/proc/{pd}/status"):
                            if line.startswith("VmRSS:"):
                                rss += int(line.split()[1])
                                break
                    except (OSError, ValueError):
                        continue
                stats["peak_rss_kib"] = max(stats["peak_rss_kib"], rss)
                for line in open("/proc/meminfo"):
                    if line.startswith("MemAvailable:"):
                        stats["min_memavail_kib"] = min(stats["min_memavail_kib"], int(line.split()[1]))
                        break
            except Exception:
                pass
            time.sleep(1.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    rc = 97
    t0 = time.monotonic()
    try:
        wait_ready(a.port, proc)
        bench_cmd = [
            PYTHON, SPEED_RECEIPT,
            "--base-url", f"http://127.0.0.1:{a.port}/v1",
            "--model", "qwen4",
            "--engine", a.engine_label,
            "--quant", "nvfp4",
            "--card", "DGX Spark #2",
            "--drafter", "dflash2",
            "--profile", "iterate",
            "--calibrate-prompts",
            "--cal-cache", str(a.cal_cache),
            "--nonce-seed", a.nonce_seed,
            "--temperature", "0.0",
            "--hw-bw-gbs", "273",
            "--out", str(out / "receipt.json"),
        ]
        with (out / "bench.log").open("w", encoding="utf-8") as bf:
            rc = subprocess.run(bench_cmd, check=False, stdout=bf, stderr=subprocess.STDOUT).returncode
    finally:
        stop[0] = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        subprocess.run([MEMGUARD, "stop", str(pf)], check=False)
        srv_log.close()
        capture_sys_stats(out / "after")
        stats["elapsed_s"] = round(time.monotonic() - t0, 2)
        stats["rc"] = rc
        (out / "mem_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        srv_txt = (out / "server.log").read_text(errors="replace")
        m = re.search(r"engine log: (\S+)", srv_txt)
        if m and os.path.exists(m.group(1)):
            shutil.copy(m.group(1), out / "engine.log")

    print(f"ARM {out.name} ({a.engine_label}) rc={rc} elapsed={stats['elapsed_s']}s peak_rss={stats['peak_rss_kib']/1048576:.2f}GiB min_avail={stats['min_memavail_kib']/1048576:.2f}GiB", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
