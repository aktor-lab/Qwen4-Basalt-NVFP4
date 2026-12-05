#!/usr/bin/env python3
"""Internal run one cold Tier-3 qualify arm on DGX Spark #6 (GB10 sm_121a, stock clocks): fresh serve.server + speed_receipt.py --profile qualify,
prose/code/conv/structured reported separately, 400 tok, 3 reps, 8K ctx. --mode df2 = --spec 8 --dflash2 <RadixArk BF16> --max-running 8, c=1,4,8;
--mode plain = --spec 0 --max-running 32, c=1,4,8,16,32. A = public cea5baa9, B = RC3 GB10 stack 829a9755 rebased on cea5baa9. Adapted from internal run run_arm289.py.
CallitaCrushes/blackwell-builder-lab (MIT) credited for q80p_center_seed + batch_vhead_screen.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai).
"""
from __future__ import annotations

import argparse, hashlib, json, os, re, shutil, signal, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

I253 = Path.home() / "qwen4-work/run"
I289 = Path.home() / "qwen4-work/run"
DF2DIR = str(Path.home() / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
PACK = str(I253 / "packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(I289 / "src/data/profiles/qwen4exp-40x256.prof")
MEMGUARD = str(Path.home() / ".local/bin/memguard.sh")
SPEED_RECEIPT = str(I289 / "q/bench/speed_receipt.py")
WORKLOADS = ["prose", "code", "conv", "structured"]
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
COMMON = ["--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
          "--max-context", "8848", "--expert-cache", "10240", "--expert-profile", PROFILE,
          "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0", "--exp", EXP]
DONE_RE = re.compile(r"\[server\]\s+\S+\s+done\s+pp=(\d+)/(\d+)c\s+.*?tg=(\d+)\s+([0-9.]+)t/s"
                     r"(?:\s+acc=(\d+)%)?(?:\s+dl=([0-9.]+))?.*?ttft=([0-9.]+)s")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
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
        time.sleep(0.5)
    raise RuntimeError(f"server not ready after {timeout}s")


def telemetry(srv_log: Path, eng_log: Path, workloads, concs, reps):
    srv = srv_log.read_text(errors="replace") if srv_log.exists() else ""
    eng = eng_log.read_text(errors="replace") if eng_log.exists() else ""
    rows = []
    for m in DONE_RE.finditer(srv):
        pp, tg, tps = int(m.group(1)), int(m.group(3)), float(m.group(4))
        if pp < 1000:
            continue
        rows.append({"pp": pp, "tg": tg, "engine_tps": tps, "acc_pct": int(m.group(5)) if m.group(5) else None,
                     "dl": float(m.group(6)) if m.group(6) else None, "ttft_s": float(m.group(7))})
    by_cell, idx = {}, 0
    expected = sum(c * reps for _ in workloads for c in concs)
    if len(rows) == expected:
        for wl in workloads:
            for c in concs:
                grp = rows[idx:idx + c * reps]; idx += c * reps
                mean = lambda k: round(statistics.mean([r[k] for r in grp if r[k] is not None]), 3) \
                    if any(r[k] is not None for r in grp) else None
                by_cell[f"{wl}_c{c}"] = {"count": len(grp), "mean_engine_tps": mean("engine_tps"),
                                         "mean_acc_pct": mean("acc_pct"), "mean_dl": mean("dl"), "mean_ttft_s": mean("ttft_s")}
    return {"drafter_lines": [ln.strip() for ln in eng.splitlines() if "drafter" in ln.lower()][:6],
            "timed_rows_parsed": len(rows), "timed_rows_expected": expected, "by_cell": by_cell}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--side", choices=["A", "B"], required=True)
    ap.add_argument("--leg-name", required=True)
    ap.add_argument("--mode", choices=["df2", "plain"], required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--src", required=True, help="serve tree matching the binary commit")
    ap.add_argument("--port", type=int, default=18324)
    ap.add_argument("--nonce-seed", default="rc3-on-cea5baa9-qualify-8k-v1")
    a = ap.parse_args()
    SRC = Path(a.src)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    binp = Path(a.binary).resolve()
    if a.mode == "df2":
        extra, conc, drafter = ["--max-running", "8", "--spec", "8", "--dflash2", DF2DIR], "1,4,8", "dflash2"
    else:
        extra, conc, drafter = ["--max-running", "32", "--spec", "0"], "1,4,8,16,32", "none"
    cmd = [sys.executable, "-m", "serve.server", "--host", "127.0.0.1", "--model", PACK, "--alias", "qwen4",
           "--engine-bin", str(binp), "--port", str(a.port), "--vram-elastic", "--answer-room", "0", *COMMON, *extra]
    (out / "launch.json").write_text(json.dumps(cmd, indent=2) + "\n")
    env = dict(os.environ, PYTHONPATH=str(SRC))
    srv_log = open(out / "server.log", "w")
    proc = subprocess.Popen(cmd, cwd=str(SRC), stdout=srv_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    gpid = out / "guard.pid"
    subprocess.run(["bash", MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(out / "guard.log"), str(gpid), "4", "1.0"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    stop = [False]
    minavail = [10 ** 12]

    def sampler():
        while not stop[0]:
            try:
                minavail[0] = min(minavail[0], int(next(x for x in open("/proc/meminfo")
                                                        if x.startswith("MemAvailable")).split()[1]))
            except Exception:
                pass
            time.sleep(1.0)

    threading.Thread(target=sampler, daemon=True).start()
    nvs = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                            "--format=csv,nounits", "-lms", "1000"], stdout=open(out / "nvsmi.csv", "w"))
    rc, ready_s = 97, None
    try:
        ready_s = wait_ready(a.port, proc)
        bench = [sys.executable, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1", "--model", "qwen4",
                 "--engine", f"basalt-{a.commit}-{a.mode}", "--quant", "nvfp4", "--card", "DGX Spark #2",
                 "--drafter", drafter, "--profile", "qualify", "--contexts", "8192", "--concurrency", conc,
                 "--reps", str(a.reps), "--max-tokens", str(a.max_tokens), "--clocks", "stock",
                 "--workloads", ",".join(WORKLOADS),
                 "--temperature", "0.0", "--calibrate-prompts", "--cal-cache", str(I289 / "cal-cache.json"),
                 "--nonce-seed", a.nonce_seed, "--out", str(out / "receipt.json")]
        (out / "bench_cmd.json").write_text(json.dumps(bench, indent=2) + "\n")
        rc = subprocess.run(bench, stdout=open(out / "bench.log", "w"), stderr=subprocess.STDOUT).returncode
    except Exception as e:
        (out / "error.txt").write_text(str(e) + "\n")
    finally:
        stop[0] = True
        nvs.terminate()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL); proc.wait()
        subprocess.run(["bash", MEMGUARD, "stop", str(gpid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        srv_log.close()
        m = re.search(r"engine log: (\S+)", (out / "server.log").read_text(errors="replace"))
        if m and os.path.exists(m.group(1)):
            shutil.copy(m.group(1), out / "engine.log")
    concs = [int(c) for c in conc.split(",")]
    summ = {"leg": a.leg_name, "serve_src": str(SRC), "side": a.side, "commit": a.commit, "mode": a.mode, "launch_extra": extra,
            "binary_sha256": sha256_file(binp), "rc": rc, "ready_s": ready_s,
            "min_memavail_mib": round(minavail[0] / 1024, 1),
            "telemetry": telemetry(out / "server.log", out / "engine.log", WORKLOADS, concs, a.reps)}
    (out / "leg_summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    sys.exit(rc)


if __name__ == "__main__":
    main()
