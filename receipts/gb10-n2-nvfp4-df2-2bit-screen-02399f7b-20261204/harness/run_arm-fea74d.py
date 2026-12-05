#!/usr/bin/env python3
"""Item #171 cold ABBA arm runner on DGX Spark #2 (sm_121a) under memguard.sh.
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
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
PYTHON = str(HOME / "qwen4-work/item19/venv/bin/python")
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SERVE_DIR = HOME / "qwen4-work/wt-item171-02399f7b"
PROFILE = str(SERVE_DIR / "data/profiles/qwen4exp-40x256.prof")
SPEED_RECEIPT = str(HOME / "qwen4/bench/speed_receipt.py")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_PREFIX = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"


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


def parse_engine_telemetry(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    m_head = re.search(r"drafter: DFlash 2 (.*?) \+ scratch ready \(total ([0-9.]+) MiB\)", txt)
    # Match serve lines for timed 8K requests (prompt >= 7500, generated >= 150)
    serve_rows = []
    for m in re.finditer(
        r"prompt (\d+) tokens = \d+ reused \+ \d+ read in (\d+) ms \(([0-9.]+) tok/s\), (\d+) generated in (\d+) ms \(([0-9.]+) tok/s\), drafts accepted (\d+) of (\d+)",
        txt,
    ):
        ptok, pms, ptps, gtok, gms, gtps, acc, off = (
            int(m.group(1)), int(m.group(2)), float(m.group(3)),
            int(m.group(4)), int(m.group(5)), float(m.group(6)),
            int(m.group(7)), int(m.group(8)),
        )
        if ptok >= 7500 and gtok >= 150:
            # Each speculative window emits (1 bonus + k_accepted) tokens, so windows = gtok - acc (approx, exact when no EOS/truncation)
            windows = max(1, gtok - acc)
            serve_rows.append({
                "prompt_tokens": ptok,
                "gen_tokens": gtok,
                "gen_ms": gms,
                "gen_tps": gtps,
                "drafts_accepted": acc,
                "drafts_offered": off,
                "est_windows": windows,
                "tok_per_window": round(gtok / windows, 4),
                "accept_rate": round(acc / off, 4) if off > 0 else 0.0,
            })
    # Separate c=1 (high offered drafts: ~200+ for 200 gen tok, single-stream) vs c=8 (low/zero offered due to df2_busy_slots=8)
    c1_rows = [r for r in serve_rows if r["drafts_offered"] >= 200]
    c8_rows = [r for r in serve_rows if r["drafts_offered"] < 200]
    def agg_rows(rows: list[dict]) -> dict | None:
        if not rows:
            return None
        gt = sum(r["gen_tokens"] for r in rows)
        ac = sum(r["drafts_accepted"] for r in rows)
        of = sum(r["drafts_offered"] for r in rows)
        wi = sum(r["est_windows"] for r in rows)
        ms = sum(r["gen_ms"] for r in rows)
        return {
            "count": len(rows),
            "total_gen_tokens": gt,
            "total_drafts_accepted": ac,
            "total_drafts_offered": of,
            "accept_rate": round(ac / of, 4) if of > 0 else 0.0,
            "mean_tok_per_window": round(gt / wi, 4) if wi > 0 else 0.0,
            "mean_accepted_per_window": round(ac / wi, 4) if wi > 0 else 0.0,
            "mean_ms_per_window": round(ms / wi, 3) if wi > 0 else 0.0,
        }
    return {
        "drafter_head_mode": m_head.group(1) if m_head else None,
        "drafter_total_mib": float(m_head.group(2)) if m_head else None,
        "timed_requests_matched": len(serve_rows),
        "c1_accept": agg_rows(c1_rows),
        "c8_accept": agg_rows(c8_rows),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--engine-bin", type=Path, required=True)
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--screen", type=int, choices=[0, 1], required=True)
    ap.add_argument("--cal-cache", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18195)
    ap.add_argument("--nonce-seed", default="item171-sm121")
    a = ap.parse_args()

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "engine.sha256").write_text(f"{sha256_file(a.engine_bin)}  {a.engine_bin}\n")
    capture_sys_stats(out / "before")

    exp_str = f"{EXP_PREFIX},df2_nvfp4_head_screen={a.screen}"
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
        "--exp", exp_str,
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
        srv_txt = (out / "server.log").read_text(errors="replace")
        m = re.search(r"engine log: (\S+)", srv_txt)
        if m and os.path.exists(m.group(1)):
            shutil.copy(m.group(1), out / "engine.log")
            stats["engine_telemetry"] = parse_engine_telemetry(out / "engine.log")
        (out / "mem_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    telem = stats.get("engine_telemetry") or {}
    c1a = telem.get("c1_accept") or {}
    print(
        f"ARM {out.name} ({a.engine_label}, screen={a.screen}) rc={rc} elapsed={stats['elapsed_s']}s "
        f"drafter_mib={telem.get('drafter_total_mib')} peak_rss={stats['peak_rss_kib']/1048576:.2f}GiB "
        f"min_avail={stats['min_memavail_kib']/1048576:.2f}GiB c1_tok_per_win={c1a.get('mean_tok_per_window')} "
        f"c1_ms_per_win={c1a.get('mean_ms_per_window')}",
        flush=True,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
