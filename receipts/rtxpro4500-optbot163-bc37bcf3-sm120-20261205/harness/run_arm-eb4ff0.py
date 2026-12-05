#!/usr/bin/env python3
"""Item #258 Optbot #163 bc37bcf3 vs 4e74c440 two-binary arm runner (forked from Item #247/201) on RTX PRO 4500 box (RTX PRO 4500 32 GB, sm_120a).

One fresh server per arm, launched from the arm's own source tree (so serve/ Python changes are exercised),
sweeps: short = DecodeBench-matched (--contexts 128, no calibration, code+prose, c=1,2,4,8, 3 reps, 400 tok);
i8k = --profile iterate 8K calibrated (code+structured, c=1,2,4,8, 2 reps, 200 tok). Decode only, prefill skipped.
--spec 8 DFlash2 or --spec 0, per-arm --exp lever overrides (no session probe).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

QB = Path("./qwen4-basalt/qwen4-basalt")
SERVE_PY = "./qwen4-basalt/local-ai-experiments/models/raon-20261126-venv/bin/python"
LAUNCH_CAPTURE = str(QB / "item103-rc1-4e74c440/launch_capture.py")
SPEED_RECEIPT = str(QB / "item206-rc1-slot0-cma/harness/speed_receipt.py")
MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(QB / "qwen4exp-40x256.prof")
DF2_DIR = str(QB / "dflash2")
ALIAS = "RadixArk--Qwen4-35B-A3B-NVFP4"
EXP_STR = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_gpu_idle(timeout_s: int = 90) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 still busy")


def wait_ready(port: int, proc: subprocess.Popen, log: Path, timeout: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}: {log.read_text(errors='replace')[-1500:]}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server not ready after {timeout}s")


def chat(port: int, content: str, max_tokens: int, headers: dict) -> dict:
    body = json.dumps({"model": ALIAS, "temperature": 0, "max_tokens": max_tokens,
                       "messages": [{"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", **headers})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as resp:
        d = json.loads(resp.read())
    d["_wall_s"] = time.monotonic() - t0
    return d


def session_probe(port: int, nonce: str) -> dict:
    """8 concurrent sessions, each pinned (x-session-conversations: 1), 2 rounds; aggregate completion tok/s."""
    base = (QB / "basalt-src/data/bench/prose.ids").exists()  # fixture presence only; prompts are text
    rounds = []
    for rnd in range(2):
        prompts = [f"[{nonce}-s{i}-r{rnd}] Write a detailed technical explanation of how a hash map handles collisions, "
                   f"with an example in Python and a discussion of load factors. Session {i}." for i in range(8)]
        hdrs = [{"x-session-id": f"{nonce}-sess-{i}", "x-session-conversations": "1"} for i in range(8)]
        t0 = time.monotonic()
        with cf.ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda a: chat(port, a[0], 200, a[1]), zip(prompts, hdrs)))
        wall = time.monotonic() - t0
        toks = sum(int(r.get("usage", {}).get("completion_tokens", 0)) for r in res)
        rounds.append({"round": rnd, "wall_s": round(wall, 3), "completion_tokens": toks,
                       "agg_tok_s": round(toks / wall, 3),
                       "per_req_wall_s": [round(r["_wall_s"], 3) for r in res]})
    return {"fixture_ok": base, "rounds": rounds,
            "mean_agg_tok_s": round(sum(r["agg_tok_s"] for r in rounds) / len(rounds), 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--engine-bin", type=Path, required=True)
    ap.add_argument("--serve-dir", type=Path, required=True)
    ap.add_argument("--engine-label", required=True)
    ap.add_argument("--cal-cache", type=Path, required=True)
    ap.add_argument("--port", type=int, default=25258)
    ap.add_argument("--nonce-seed", default="item258-optbot163-sm120")
    ap.add_argument("--arm-exp", default="")
    ap.add_argument("--spec", choices=["0", "8"], required=True)
    ap.add_argument("--sweeps", default="short,i8k")
    a = ap.parse_args()

    out = a.out_dir
    if (out / "done").exists():
        print(f"ARM {out.name} cached", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    (out / "engine.sha256").write_text(f"{sha256_file(a.engine_bin)}  {a.engine_bin}\n")
    git_head = subprocess.run(["git", "-C", str(a.serve_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    cmd = [
        SERVE_PY, LAUNCH_CAPTURE, str(a.serve_dir), str(a.engine_bin), str(out / "wire.log"),
        "--alias", ALIAS, "--host", "127.0.0.1", "--port", str(a.port), "--gpu", "0",
        "--answer-room", "0",
        "--model", MODEL, "--max-context", "8704",
        "--expert-profile", PROFILE, "--expert-cache", "10240", "--resident-experts",
        "--ple-io", "direct", "--kv", "int8",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--checkpoint-pool-mib", "0",
        "--max-running", "8", "--prompt-cache", "0", "--deterministic-parity",
        *(["--spec", "8", "--dflash2", DF2_DIR] if a.spec == "8" else ["--spec", "0"]),
        "--exp", f"{EXP_STR},{a.arm_exp}" if a.arm_exp else EXP_STR,
    ]
    (out / "launch.json").write_text(json.dumps({"cmd": cmd, "serve_git_head": git_head}, indent=2) + "\n")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{QB}/overlay/lib64"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["XDG_CACHE_HOME"] = str(out / "cache")
    env["CUDA_CACHE_PATH"] = f"{QB}/cache/cuda"
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    import sys; sys.path.insert(0, "./qwen4-basalt/qwen4-basalt/item258"); import gpu_idle; gpu_idle.wait_gpu_idle()
    board = subprocess.Popen(
        ["nvidia-smi", "--id=0", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
         "--format=csv,noheader,nounits", "-lms", "500"],
        stdout=(out / "board.csv").open("w"), stderr=subprocess.DEVNULL, start_new_session=True)
    srv_log = out / "server.log"
    srv = subprocess.Popen(cmd, stdout=srv_log.open("w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    rc = 97
    t0 = time.monotonic()
    try:
        wait_ready(a.port, srv, srv_log)
        txt = srv_log.read_text(errors="replace")
        resident = "every expert is resident" in txt
        (out / "sanity.json").write_text(json.dumps(chat(a.port, "What is the capital of France? Answer in one short sentence.", 32, {})) + "\n")
        common = [
            SERVE_PY, SPEED_RECEIPT, "--base-url", f"http://127.0.0.1:{a.port}/v1", "--model", ALIAS,
            "--engine", a.engine_label, "--quant", "nvfp4", "--card", "rtxpro4500", "--drafter", "dflash2" if a.spec == "8" else "none",
            "--temperature", "0", "--nonce-seed", a.nonce_seed, "--active-bytes-gb", "2.1", "--hw-bw-gbs", "745.0",
        ]
        sweeps = {
            "short": ["--contexts", "128", "--no-calibrate-prompts", "--no-verify-prompt-tokens", "--workloads", "code,prose",
                      "--concurrency", "1,2,4,8", "--reps", "3", "--max-tokens", "400"],
            "i8k": ["--profile", "iterate", "--contexts", "8192", "--concurrency", "1,2,4,8", "--workloads", "code,structured",
                    "--reps", "2", "--max-tokens", "200", "--calibrate-prompts", "--cal-cache", str(a.cal_cache)],
        }
        rc = 0
        for sw in a.sweeps.split(","):
            with (out / f"bench_{sw}.log").open("w") as bf:
                r = subprocess.run(common + sweeps[sw] + ["--out", str(out / f"receipt_{sw}.json")], stdout=bf, stderr=subprocess.STDOUT).returncode
            rc = rc or r
        if rc == 0:
            (out / "done").write_text("ok\n")
        (out / "resident.json").write_text(json.dumps({"all_resident": resident}) + "\n")
    finally:
        for p in (srv, board):
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        txt = srv_log.read_text(errors="replace")
        m = re.search(r"engine log:\s+(\S+)", txt)
        if m and Path(m.group(1)).exists():
            (out / "engine.log").write_text(Path(m.group(1)).read_text(errors="replace"))
    print(f"ARM {out.name} ({a.engine_label}) rc={rc} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
