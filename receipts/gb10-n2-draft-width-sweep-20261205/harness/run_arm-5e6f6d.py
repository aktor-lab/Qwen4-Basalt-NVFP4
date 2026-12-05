#!/usr/bin/env python3
"""Item #286 draft-width arm runner on DGX Spark #2 (GB10 121 GiB, sm_121a), Unified RC2 6278d542 (CAS f9ed871f), zero code.

One fresh cold basalt serve.server per arm (wt-item251-6278d542 serve tree) under memguard.sh 2.5 GiB / 4 s / 1.0 GiB,
GB10 release contract: --max-running 8, --kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --vram-elastic,
--exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8. Per workload (prose, code, conv) and concurrency (1, 4)
one bench/speed_receipt.py --profile iterate call (qwen4@30a188b; 8K calibrated, 2 reps, 200 tok, cal-cache;
decode only, prefill skipped per Owner Directive). The engine-log byte slice of each call gives
dl = generated / verify passes (passes = generated - accepted) and verify step ms = decode ms / passes (median per request).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
PYTHON = str(HOME / "qwen4-work/item19/venv/bin/python")
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SRC = HOME / "qwen4-work/wt-item251-6278d542"
SPEED_RECEIPT = str(HERE / "speed_receipt.py")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
MODES = {
    "spec0": (["--spec", "0"], "none"),
    "df2_s8": (["--spec", "8", "--dflash2", DRAFTER], "dflash2"),
    "df2_s4": (["--spec", "4", "--dflash2", DRAFTER], "dflash2"),
    "df2_s3": (["--spec", "3", "--dflash2", DRAFTER], "dflash2"),
    "df2_s2": (["--spec", "2", "--dflash2", DRAFTER], "dflash2"),
    "mtp_s8": (["--spec", "8", "--drafter", "mtp"], "mtp"),
}
LINE = re.compile(r"prompt (\d+) tokens .*? (\d+) generated in (\d+) ms .*?drafts accepted (\d+) of (\d+)")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 900) -> float:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 2)
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")


def engine_log_path(srv_log: Path, timeout: float = 60) -> Path | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        m = re.search(r"engine log:\s+(\S+)", srv_log.read_text(errors="replace"))
        if m and Path(m.group(1)).exists():
            return Path(m.group(1))
        time.sleep(0.5)
    return None


def read_from(path: Path | None, pos: int) -> str:
    if not path or not path.exists():
        return ""
    with path.open("rb") as fh:
        fh.seek(pos)
        return fh.read().decode(errors="replace")


def spec_stats(text: str, min_prompt: int = 7000, min_gen: int = 50) -> dict:
    rows = []
    for m in LINE.finditer(text):
        p, g, ms, acc, off = map(int, m.groups())
        if p < min_prompt or g < min_gen:  # skip calibration probes / sanity
            continue
        passes = max(g - acc, 1)
        rows.append({"gen": g, "decode_ms": ms, "acc": acc, "off": off, "passes": passes})
    if not rows:
        return {"requests": 0}
    gen = sum(r["gen"] for r in rows)
    passes = sum(r["passes"] for r in rows)
    off = sum(r["off"] for r in rows)
    return {
        "requests": len(rows),
        "dl": round(gen / passes, 4),
        "median_dl": round(statistics.median(r["gen"] / r["passes"] for r in rows), 4),
        "accept_rate": round(sum(r["acc"] for r in rows) / off, 4) if off else None,
        "verify_step_ms": round(statistics.median(r["decode_ms"] / r["passes"] for r in rows), 3),
        "ms_per_token": round(statistics.median(r["decode_ms"] / r["gen"] for r in rows), 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--engine-bin", type=Path, required=True)
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--cal-cache", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18286)
    ap.add_argument("--nonce-seed", default="item286-draft-width-sm121")
    ap.add_argument("--workloads", default="prose,code,conv")
    ap.add_argument("--concurrency", default="1,4")
    a = ap.parse_args()

    out = a.out_dir
    if (out / "done").exists():
        print(f"ARM {out.name} cached", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "engine.sha256").write_text(f"{sha256_file(a.engine_bin)}  {a.engine_bin}\n")
    mflags, drafter = MODES[a.mode]
    cmd = [
        PYTHON, "-m", "serve.server", "--host", "127.0.0.1", "--port", str(a.port),
        "--model", MODEL, "--alias", "qwen4", "--engine-bin", str(a.engine_bin),
        "--max-running", "8", "--max-context", "8848",
        "--expert-cache", "10240", "--expert-profile", str(SRC / "data/profiles/qwen4exp-40x256.prof"),
        "--vram-elastic", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--answer-room", "0", "--kv", "int8", "--ple-io", "mapped", "--suffix-draft", "0",
        *mflags, "--exp", EXP,
    ]
    git_head = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "launch.json").write_text(json.dumps({"mode": a.mode, "cmd": cmd, "serve_git_head": git_head}, indent=2) + "\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    srv_log = out / "server.log"
    srv = subprocess.Popen(cmd, cwd=str(SRC), stdout=srv_log.open("w"), stderr=subprocess.STDOUT, env=env,
                           start_new_session=True)
    mg_pid = out / "memguard.pid"
    subprocess.run([MEMGUARD, "start", f"pid:{srv.pid}", "2.5", str(out / "memguard.log"), str(mg_pid), "4", "1.0"], check=True)

    stop = [False]
    tele = ["ts,rss_kib,memavail_kib,gpu_util,gpu_temp,power_w"]

    def sampler() -> None:
        peak, minavail = 0, 10**12
        while not stop[0]:
            try:
                sid = os.getsid(srv.pid)
                rss = 0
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
                avail = int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1])
                peak, minavail = max(peak, rss), min(minavail, avail)
                (out / "peak_rss_kib").write_text(f"{peak}\n")
                (out / "min_memavail_kib").write_text(f"{minavail}\n")
                sm = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,power.draw",
                                     "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=False)
                parts = [p.strip() for p in sm.stdout.strip().splitlines()[0].split(",")] if sm.stdout.strip() else ["", "", ""]
                tele.append(f"{time.time():.1f},{rss},{avail},{','.join(parts[:3])}")
            except Exception:
                pass
            time.sleep(2.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    rc = 97
    t0 = time.monotonic()
    stats: dict = {"mode": a.mode, "flags": mflags, "exp": EXP, "cells": {}}
    elog = None
    pos0 = 0
    try:
        stats["ready_s"] = wait_ready(a.port, srv)
        elog = engine_log_path(srv_log)
        pos0 = elog.stat().st_size if elog else 0
        # The engine log is appended across runs: only the tail since this server started counts.
        boot = srv_log.read_text(errors="replace") + read_from(elog, 0)[-200000:]
        dl_lines = re.findall(r"drafter: .*|mtp: .*", boot)
        stats["drafter_lines_tail"] = [x.strip()[:200] for x in dl_lines[-3:]]
        print(f"[{a.mode}] ready in {stats['ready_s']}s", flush=True)
        rc = 0
        for wl in a.workloads.split(","):
            for c in a.concurrency.split(","):
                tag = f"{wl}_c{c}"
                pos = elog.stat().st_size if elog else 0
                args = [PYTHON, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1", "--model", "qwen4",
                        "--engine", f"basalt-6278d542-{a.mode}", "--quant", "nvfp4", "--card", "DGX Spark #2", "--drafter", drafter,
                        "--profile", "iterate", "--workloads", wl, "--concurrency", c, "--temperature", "0",
                        "--calibrate-prompts", "--cal-cache", str(a.cal_cache), "--nonce-seed", a.nonce_seed,
                        "--out", str(out / f"receipt_{tag}.json")]
                with (out / f"bench_{tag}.log").open("w") as bf:
                    r = subprocess.run(args, stdout=bf, stderr=subprocess.STDOUT).returncode
                rc = rc or r
                time.sleep(0.5)  # let the engine flush its per-request lines
                cell = spec_stats(read_from(elog, pos))
                try:
                    rec = json.loads((out / f"receipt_{tag}.json").read_text())
                    rcell = rec["cells"][0]
                    cell.update({k: rcell.get(k) for k in ("median_stream_tok_s", "median_agg_decode_tok_s",
                                                         "median_agg_tok_s", "median_prompt_tokens", "valid")})
                except Exception as e:  # noqa: BLE001
                    cell["receipt_error"] = repr(e)
                    rc = rc or 3
                stats["cells"][tag] = cell
                print(f"  {a.mode} {tag}: {json.dumps(cell)}", flush=True)
        if rc == 0:
            (out / "done").write_text("ok\n")
    except Exception as exc:  # noqa: BLE001
        (out / "error.txt").write_text(f"{exc}\n")
        print(f"[{a.mode}] ERROR: {exc}", flush=True)
    finally:
        stop[0] = True
        th.join(timeout=5)
        (out / "telemetry.csv").write_text("\n".join(tele) + "\n")
        (out / "arm_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        try:
            os.killpg(srv.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(srv.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            srv.wait()
        subprocess.run([MEMGUARD, "stop", str(mg_pid)], check=False)
        (out / "engine_slice.log").write_text(read_from(elog, pos0))
        mg = out / "memguard.log"
        if mg.exists() and "kill" in mg.read_text(errors="replace").lower():
            print(f"[{a.mode}] MEMGUARD KILL recorded", flush=True)
    print(f"ARM {out.name} ({a.mode}) rc={rc} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
