#!/usr/bin/env python3
"""Item #288 one cold ABBA arm on DGX Spark #4 (GB10 sm_121a): fresh basalt serve.server + bench/speed_receipt.py --profile iterate.

Single binary: Unified RC2 Maxrio9/basalt-lab@6278d542 (CAS 717907b3), zero code edits, zero compiles.
Arms differ ONLY in --ple-io:
  A  = direct  (pread: 4 KiB SSD reads, table out of engine memory)
  B1 = mapped  (Q8_0 table in mapped host memory, GPU gathers directly; GB10 unified memory)
  B2 = ram     (mmap with the whole table locked in RAM at start)
Workloads: prose,code,conv,structured (per-workload gating; never collapse into struct-heavy composite).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

I = pathlib.Path.home() / "item288"
SRC = I / "src"
PYTHON = str(pathlib.Path.home() / "item153/venv/bin/python")
MODEL = str(pathlib.Path.home() / "models/Qwen4-35B-A3B-NVFP4.basalt")
DF2 = str(pathlib.Path.home() / "models/RadixArk--Qwen4-35B-A3B-Dflash2")
PROFILE = str(SRC / "data/profiles/qwen4exp-40x256.prof")
SPEED_RECEIPT = str(I / "qwen4/bench/speed_receipt.py")
EXP_RC2 = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_vmstat() -> dict[str, int]:
    out = {}
    try:
        for line in open("/proc/vmstat"):
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("pswpout", "pswpin", "thp_fault_alloc", "compact_stall"):
                out[parts[0]] = int(parts[1])
    except OSError:
        pass
    return out


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 900) -> float:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return round(time.time() - t0, 3)
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"server not ready after {timeout}s")


DONE_RE = re.compile(
    r"\[server\]\s+\S+\s+done\s+pp=(\d+)/(\d+)c\s+.*?tg=(\d+)\s+([0-9.]+)t/s"
    r"(?:\s+acc=(\d+)%)?(?:\s+dl=([0-9.]+))?.*?ttft=([0-9.]+)s"
)


def parse_telemetry(server_log: pathlib.Path, engine_log: pathlib.Path, workloads: list[str], concs: list[int], reps: int):
    srv_txt = server_log.read_text(errors="replace") if server_log.exists() else ""
    eng_txt = engine_log.read_text(errors="replace") if engine_log.exists() else ""

    q80p_ignored = "q80p_2048=1 ignored" in eng_txt
    bwait_count = len(re.findall(r"\bBWAIT\b", eng_txt))

    vram_free_lines = re.findall(r"CUDA0:[^\n]*", eng_txt)
    cuda0_free_mib = None
    for line in reversed(vram_free_lines):
        mf = re.search(r"([0-9.]+)\s*MiB free", line)
        if mf:
            cuda0_free_mib = float(mf.group(1))
            break
    if cuda0_free_mib is None:
        all_free = re.findall(r"([0-9.]+)\s*MiB free", eng_txt)
        if all_free:
            cuda0_free_mib = float(all_free[-1])

    cache_slots = [int(x) for x in re.findall(r"expert cache:\s*(\d+)\s*slots", eng_txt)]

    rows = []
    for m in DONE_RE.finditer(srv_txt):
        pp = int(m.group(1))
        cached = int(m.group(2))
        tg = int(m.group(3))
        tps = float(m.group(4))
        acc = int(m.group(5)) if m.group(5) is not None else None
        dl = float(m.group(6)) if m.group(6) is not None else None
        ttft = float(m.group(7))
        if pp < 1000:
            continue
        eff_dl = dl if (dl and dl > 0) else 1.0
        step_rate_hz = round(tps / eff_dl, 4) if tps > 0 else None
        ms_per_win = round(1000.0 * eff_dl / tps, 4) if tps > 0 else None
        rows.append({
            "pp": pp,
            "cached": cached,
            "tg": tg,
            "engine_tps": tps,
            "acc_pct": acc,
            "dl": dl,
            "step_rate_hz": step_rate_hz,
            "ms_per_win": ms_per_win,
            "ttft_s": ttft,
        })

    # speed_receipt.py loops: for ctx in contexts: for wl in workloads: for c in concs: for rep in reps
    expected = sum(c * reps for _ in workloads for c in concs)
    by_cell = {}
    idx = 0
    if len(rows) == expected:
        for wl in workloads:
            for c in concs:
                n = c * reps
                grp = rows[idx:idx + n]
                idx += n
                accs = [r["acc_pct"] for r in grp if r["acc_pct"] is not None]
                dls = [r["dl"] for r in grp if r["dl"] is not None]
                srs = [r["step_rate_hz"] for r in grp if r["step_rate_hz"] is not None]
                msw = [r["ms_per_win"] for r in grp if r["ms_per_win"] is not None]
                tps_l = [r["engine_tps"] for r in grp]
                by_cell[f"{wl}_c{c}"] = {
                    "n_streams": len(grp),
                    "median_engine_tps": round(statistics.median(tps_l), 3),
                    "mean_acc_pct": round(statistics.mean(accs), 2) if accs else None,
                    "mean_dl": round(statistics.mean(dls), 3) if dls else None,
                    "median_step_rate_hz": round(statistics.median(srs), 4) if srs else None,
                    "median_ms_per_win": round(statistics.median(msw), 4) if msw else None,
                }

    return {
        "q80p_ignored": q80p_ignored,
        "bwait_count": bwait_count,
        "cuda0_free_mib": cuda0_free_mib,
        "expert_cache_slots": cache_slots,
        "parsed_timed_rows": len(rows),
        "expected_timed_rows": expected,
        "by_cell": by_cell,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ple-io", dest="ple_io", choices=["direct", "mapped", "ram"], required=True)
    p.add_argument("--mode", choices=["df2", "plain"], required=True)
    p.add_argument("--leg-name", required=True)
    p.add_argument("--port", type=int, default=8089)
    p.add_argument("--contexts", default="8192")
    p.add_argument("--concurrency", default="1,4,8")
    p.add_argument("--workloads", default="prose,code,conv,structured")
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--max-tokens", default="200")
    p.add_argument("--max-running", default="8")
    p.add_argument("--nonce-seed", default="item288-rc2-ple-io-8k-v1")
    p.add_argument("--preseed-only", action="store_true")
    a = p.parse_args()

    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bin_path = (I / "bin" / "base" / "basalt").resolve()
    bin_sha = sha256_file(bin_path)
    commit = "6278d542"
    engine_label = f"basalt-{commit}-ple-{a.ple_io}"

    mode_flags = ["--spec", "8", "--dflash2", DF2] if a.mode == "df2" else ["--spec", "0"]
    cmd = [
        PYTHON, "-m", "serve.server",
        "--host", "127.0.0.1",
        "--model", MODEL,
        "--alias", "qwen4",
        "--engine-bin", str(bin_path),
        "--port", str(a.port),
        "--max-running", str(a.max_running),
        "--max-context", "8848",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--vram-elastic",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--answer-room", "0",
        "--kv", "int8",
        "--ple-io", a.ple_io,
        "--suffix-draft", "0",
        "--exp", EXP_RC2,
    ] + mode_flags
    (out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")
    vm_before = read_vmstat()
    srv_log = open(out / "server.log", "w")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    proc = subprocess.Popen(
        cmd, cwd=str(SRC), stdout=srv_log, stderr=subprocess.STDOUT,
        env=env, start_new_session=True,
    )
    stop = [False]

    def sampler() -> None:
        peak = 0
        minavail = 10**12
        while not stop[0]:
            try:
                sid = os.getsid(proc.pid)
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
                    except (OSError, ValueError):
                        continue
                peak = max(peak, rss)
                minavail = min(
                    minavail,
                    int(next(x for x in open("/proc/meminfo") if x.startswith("MemAvailable")).split()[1]),
                )
                (out / "peak_rss_kib").write_text(f"{peak}\n")
                (out / "min_memavail_kib").write_text(f"{minavail}\n")
            except Exception:
                pass
            time.sleep(1.0)

    threading.Thread(target=sampler, daemon=True).start()
    rc = 97
    ready_s = None
    try:
        ready_s = wait_ready(a.port, proc)
        (out / "ready_s").write_text(f"{ready_s}\n")
        if a.preseed_only:
            bench_cmd = [
                PYTHON, SPEED_RECEIPT,
                "--base-url", f"http://127.0.0.1:{a.port}/v1",
                "--model", "qwen4",
                "--engine", engine_label,
                "--quant", "nvfp4",
                "--card", "DGX Spark #4",
                "--drafter", "none",
                "--contexts", a.contexts,
                "--concurrency", "1",
                "--workloads", a.workloads,
                "--reps", "1",
                "--max-tokens", "1",
                "--temperature", "0.0",
                "--calibrate-prompts",
                "--cal-cache", str(I / "cal-cache.json"),
                "--nonce-seed", a.nonce_seed,
                "--out", str(out / "preseed_receipt.json"),
            ]
        else:
            bench_cmd = [
                PYTHON, SPEED_RECEIPT,
                "--base-url", f"http://127.0.0.1:{a.port}/v1",
                "--model", "qwen4",
                "--engine", engine_label,
                "--quant", "nvfp4",
                "--card", "DGX Spark #4",
                "--drafter", "dflash2" if a.mode == "df2" else "none",
                "--profile", "iterate",
                "--contexts", a.contexts,
                "--concurrency", a.concurrency,
                "--workloads", a.workloads,
                "--reps", str(a.reps),
                "--max-tokens", a.max_tokens,
                "--temperature", "0.0",
                "--calibrate-prompts",
                "--cal-cache", str(I / "cal-cache.json"),
                "--nonce-seed", a.nonce_seed,
                "--out", str(out / "receipt.json"),
            ]
        (out / "bench_cmd.json").write_text(json.dumps(bench_cmd, indent=2) + "\n")
        rc = subprocess.run(
            bench_cmd,
            check=False,
            stdout=open(out / "bench.log", "w"),
            stderr=subprocess.STDOUT,
        ).returncode
    except Exception as e:
        (out / "error.txt").write_text(str(e) + "\n")
    finally:
        stop[0] = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        srv_log.close()
        m = re.search(r"engine log: (\S+)", (out / "server.log").read_text(errors="replace"))
        if m and os.path.exists(m.group(1)):
            shutil.copy(m.group(1), out / "engine.log")

    vm_after = read_vmstat()
    vm_delta = {k: vm_after.get(k, 0) - vm_before.get(k, 0) for k in vm_before}
    workloads = [w.strip() for w in a.workloads.split(",") if w.strip()]
    concs = [int(c) for c in a.concurrency.split(",") if c.strip()]
    telem = parse_telemetry(out / "server.log", out / "engine.log", workloads, concs, a.reps) if not a.preseed_only else {}
    peak_rss_kib = int((out / "peak_rss_kib").read_text().strip()) if (out / "peak_rss_kib").exists() else None
    min_avail_kib = int((out / "min_memavail_kib").read_text().strip()) if (out / "min_memavail_kib").exists() else None
    leg_summary = {
        "leg": a.leg_name,
        "ple_io": a.ple_io,
        "commit": commit,
        "binary_sha256": bin_sha,
        "mode": a.mode,
        "concurrency": a.concurrency,
        "workloads": a.workloads,
        "max_running": int(a.max_running),
        "exp": EXP_RC2,
        "rc": rc,
        "ready_s": ready_s,
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2) if peak_rss_kib else None,
        "min_memavail_mib": round(min_avail_kib / 1024.0, 2) if min_avail_kib else None,
        "vmstat_delta": vm_delta,
        "telemetry": telem,
    }
    (out / "leg_summary.json").write_text(json.dumps(leg_summary, indent=2) + "\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
