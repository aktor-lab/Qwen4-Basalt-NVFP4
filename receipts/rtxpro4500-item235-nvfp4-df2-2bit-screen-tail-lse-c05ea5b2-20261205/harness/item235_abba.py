#!/usr/bin/env python3
"""Item #235 Cold Bracketed ABBA + RC2 Champion Cross-Check on omarchy-itxed (RTX PRO 4500 32 GB, sm_120a).

Arms: A1_screen0 -> B1_screen1 -> B2_screen1 -> A2_screen0 -> C1_rc2_champ
  - speed_receipt.py --profile iterate --contexts 8192 --concurrency 1,4,8 --workloads code,structured
    --reps 2 --max-tokens 200 --temperature 0 --calibrate-prompts (prefill skipped)
  - Captures HTTP metrics, engine wire.log telemetry (drafts, accept rate, ms/win, engine tok/s),
    engine.log drafter VRAM MiB, and 200ms nvidia-smi board CSV (stock 200 W power limit, SM clock, temp, VRAM).
  - Runs formal fast_gate.py --tier 2 --quality-mode exact --parity-first vs screen=0 AND vs RC2 champion.

Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

QB = Path("./qwen4-basalt/qwen4-basalt")
REF_ROOT = QB / "item103-rc1-4e74c440"
WORK = QB / "item235-df2-screen-tail-lse"
OUT_ROOT = WORK / "abba"
CAS = Path.home() / ".cache/qwen4-cas"
FAST_GATE = "/home/lasse/qwen4/tools/fast_gate.py"
SPEED_RECEIPT = QB / "item206-rc1-slot0-cma/harness/speed_receipt.py"
SERVE_PY = "./qwen4-basalt/local-ai-experiments/models/raon-20261126-venv/bin/python"
LAUNCH_CAPTURE = str(REF_ROOT / "launch_capture.py")
SERVE_SRC = str(REF_ROOT / "serve_src")
MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(QB / "qwen4exp-40x256.prof")
DF2_DIR = str(QB / "dflash2")
CAL_CACHE = WORK / "cal_cache.json"

BASE_EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40"
PORT = 25235


def wait_gpu_idle(timeout_s: int = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 still busy")


def wait_server_ready(port: int, proc: subprocess.Popen, log_path: Path, timeout_s: int = 240) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-1500:] if log_path.exists() else ""
            raise RuntimeError(f"server exited early rc={proc.returncode}: {tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200 and log_path.exists():
                    txt = log_path.read_text(errors="replace")
                    if "weights  loaded" in txt or "READY" in txt or "every expert is resident" in txt:
                        return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server on port {port} did not become ready within {timeout_s}s")


def parse_board_csv(path: Path) -> dict:
    vram, sm, pwr, plim, temp = [], [], [], [], []
    if not path.exists():
        return {}
    for line in path.read_text(errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            vram.append(float(parts[1]))
            sm.append(float(parts[2]))
            pwr.append(float(parts[5]))
            plim.append(float(parts[6]))
            temp.append(float(parts[7]))
        except ValueError:
            continue
    return {
        "peak_vram_mib": round(max(vram), 1) if vram else None,
        "median_sm_mhz": round(statistics.median(sm), 1) if sm else None,
        "peak_power_w": round(max(pwr), 1) if pwr else None,
        "power_limit_w": round(statistics.median(plim), 1) if plim else None,
        "max_temp_c": round(max(temp), 1) if temp else None,
    }


def parse_drafter_banner(eng_txt: str) -> tuple[str | None, float | None]:
    for line in eng_txt.splitlines():
        if "DFlash 2" in line and "head" in line and "ready" in line:
            m = re.search(r"total\s+([0-9.]+)\s+MiB", line)
            return line.strip(), (float(m.group(1)) if m else None)
    return None, None


def parse_wire_stats(wire_path: Path) -> dict:
    """Summarize 200-token benchmark BDONE telemetry (drafts, accept rate, windows, engine ms/win) from wire.log.

    launch_capture.py prefixes each line with a monotonic ns timestamp:
      <ts_ns> BDONE <slot> <produced> <finish> <ms> <draft_accepted> <draft_offered> <windows> <hits> <lookups> <offloaded>
    Also breaks down requests into chronological cells matching speed_receipt order (c=1 x 4, c=4 x 16, c=8 x 32).
    """
    if not wire_path.exists():
        return {}
    bwait_count = 0
    recs: list[dict] = []
    for line in wire_path.read_text(errors="replace").splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "BWAIT" or (len(f) > 1 and f[1] == "BWAIT"):
            bwait_count += 1
            continue
        idx = 1 if (len(f) >= 9 and f[1] == "BDONE") else (0 if f[0] == "BDONE" else -1)
        if idx >= 0 and len(f) >= idx + 8:
            try:
                gen_n = int(f[idx + 2])
                ms = float(f[idx + 4])
                acc = int(f[idx + 5])
                off = int(f[idx + 6])
                wins = int(f[idx + 7])
            except ValueError:
                continue
            if gen_n < 150:
                continue  # skip 1-tok calibration probes and 16/25-tok warmup
            recs.append({"gen": gen_n, "ms": ms, "acc": acc, "off": off, "wins": wins})

    def agg(sub: list[dict]) -> dict:
        gen = sum(r["gen"] for r in sub)
        ms = sum(r["ms"] for r in sub)
        acc = sum(r["acc"] for r in sub)
        off = sum(r["off"] for r in sub)
        wins = sum(r["wins"] for r in sub)
        return {
            "reqs": len(sub),
            "gen_tokens": gen,
            "draft_accepted": acc,
            "draft_offered": off,
            "accept_pct": round(100.0 * acc / off, 2) if off else None,
            "windows": wins,
            "drafts_offered_per_win": round(off / wins, 3) if wins else None,
            "emitted_tok_per_win": round(gen / wins, 3) if wins else None,
            "ms_per_win": round(ms / wins, 3) if wins and ms > 0 else None,
            "engine_decode_tok_s": round(1000.0 * gen / ms, 2) if ms > 0 else None,
        }

    # speed_receipt runs contexts=[8192], workloads=[code, structured], concurrency=[1,4,8], reps=2
    # Each workload has 2*1=2 c=1 reqs, 2*4=8 c=4 reqs, 2*8=16 c=8 reqs -> 26 reqs per workload, 52 total
    c1_recs, c4_recs, c8_recs = [], [], []
    if len(recs) == 52:
        for base in (0, 26):
            c1_recs.extend(recs[base : base + 2])
            c4_recs.extend(recs[base + 2 : base + 10])
            c8_recs.extend(recs[base + 10 : base + 26])

    return {
        "bwait_count": bwait_count,
        "all": agg(recs),
        "c1": agg(c1_recs) if c1_recs else {},
        "c4": agg(c4_recs) if c4_recs else {},
        "c8": agg(c8_recs) if c8_recs else {},
    }


def run_arm(arm: str, binary: str, engine_tag: str, exp_str: str, expect_screen: bool) -> dict:
    out = OUT_ROOT / arm
    rec_path = out / "receipt.json"
    if rec_path.exists():
        print(f"[abba] cached {arm}", flush=True)
        rec = json.loads(rec_path.read_text())
        rec["wire"] = parse_wire_stats(out / "wire.log")
        rec_path.write_text(json.dumps(rec, indent=2) + "\n")
        return rec
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)

    cmd = [
        SERVE_PY, LAUNCH_CAPTURE, SERVE_SRC, binary, str(out / "wire.log"),
        "--alias", "RadixArk--Qwen4-35B-A3B-NVFP4",
        "--host", "127.0.0.1", "--port", str(PORT), "--gpu", "0",
        "--answer-room", "0",
        "--model", MODEL, "--max-context", "8704",
        "--expert-profile", PROFILE, "--expert-cache", "10240", "--resident-experts",
        "--ple-io", "direct", "--kv", "int8",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--checkpoint-pool-mib", "0",
        "--max-running", "32", "--prompt-cache", "0",
        "--spec", "8", "--dflash2", DF2_DIR,
        "--exp", exp_str,
    ]
    (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{QB}/overlay/lib64"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["XDG_CACHE_HOME"] = str(out / "cache")
    env["CUDA_CACHE_PATH"] = f"{QB}/cache/cuda"

    wait_gpu_idle()
    board_path = out / "board.csv"
    mon = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
            "--format=csv,noheader,nounits", "-lms", "200",
        ],
        stdout=board_path.open("w"), stderr=subprocess.DEVNULL,
    )
    eng_cache_dir = Path.home() / ".cache/basalt"
    eng_offsets = {str(f): f.stat().st_size for f in eng_cache_dir.glob("*/engine.log")} if eng_cache_dir.exists() else {}
    srv_log = out / "server.log"
    srv_fh = srv_log.open("w")
    srv = subprocess.Popen(cmd, stdout=srv_fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)

    banner = None
    drafter_mib = None
    try:
        wait_server_ready(PORT, srv, srv_log)
        txt = srv_log.read_text(errors="replace")
        if "every expert is resident" not in txt:
            raise RuntimeError(f"{arm}: missing all-resident confirmation")
        eng_log_txt = txt
        m_el = re.search(r"engine log:\s+(\S+)", txt)
        if m_el and Path(m_el.group(1)).exists():
            ep = Path(m_el.group(1))
            off = eng_offsets.get(str(ep), 0)
            with ep.open("rb") as ef:
                ef.seek(min(off, ep.stat().st_size))
                eng_log_txt = ef.read().decode("utf-8", errors="replace")
            (out / "engine.log").write_text(eng_log_txt)
        banner, drafter_mib = parse_drafter_banner(eng_log_txt + "\n" + txt)
        if expect_screen:
            if not banner or "2-bit head screen" not in banner:
                raise RuntimeError(f"{arm}: missing 2-bit head screen banner (got {banner!r})")
        else:
            if not banner or "2-bit head screen" in banner or "head + scratch ready" not in banner:
                raise RuntimeError(f"{arm}: missing NVFP4/stock head banner (got {banner!r})")

        # Sanity warmup
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            data=json.dumps({
                "model": "RadixArk--Qwen4-35B-A3B-NVFP4",
                "temperature": 0, "max_tokens": 32,
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            (out / "sanity.json").write_bytes(resp.read())

        sr_cmd = [
            SERVE_PY, str(SPEED_RECEIPT),
            "--base-url", f"http://127.0.0.1:{PORT}/v1",
            "--model", "RadixArk--Qwen4-35B-A3B-NVFP4",
            "--engine", engine_tag, "--quant", "nvfp4", "--card", "rtxpro4500", "--drafter", "dflash2",
            "--profile", "iterate",
            "--contexts", "8192", "--concurrency", "1,4,8",
            "--workloads", "code,structured", "--reps", "2", "--max-tokens", "200",
            "--temperature", "0",
            "--calibrate-prompts", "--cal-cache", str(CAL_CACHE),
            "--nonce-seed", "item235-sm120-tail-lse-v1",
            "--active-bytes-gb", "2.1", "--hw-bw-gbs", "745.0",
            "--out", str(out / "receipt.json.tmp"),
        ]
        with (out / "harness.log").open("w") as hlog:
            subprocess.run(sr_cmd, check=True, stdout=hlog, stderr=subprocess.STDOUT)
        (out / "receipt.json.tmp").replace(rec_path)
    finally:
        try:
            os.killpg(srv.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(srv.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            srv.wait()
        mon.terminate()
        try:
            mon.wait(timeout=5)
        except subprocess.TimeoutExpired:
            mon.kill()
        srv_fh.close()

    rec = json.loads(rec_path.read_text())
    rec["board"] = parse_board_csv(board_path)
    rec["wire"] = parse_wire_stats(out / "wire.log")
    rec["drafter_banner"] = banner
    rec["drafter_mib"] = drafter_mib
    rec["exp"] = exp_str
    rec_path.write_text(json.dumps(rec, indent=2) + "\n")
    print(
        f"[abba] DONE {arm} drafter_mib={drafter_mib} peak_vram={rec['board'].get('peak_vram_mib')} "
        f"drafts={rec['wire'].get('draft_accepted')}/{rec['wire'].get('draft_offered')} ({rec['wire'].get('accept_pct')}%)",
        flush=True,
    )
    return rec


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rc2_stage = json.loads((WORK / "cas-stage-rc2.json").read_text())
    reb_stage = json.loads((WORK / "cas-stage-rebased.json").read_text())
    rc2_sha = (rc2_stage.get("staged") or rc2_stage)["binary_sha256"]
    reb_sha = (reb_stage.get("staged") or reb_stage)["binary_sha256"]
    rc2_bin = str(CAS / rc2_sha / "basalt")
    reb_bin = str(CAS / reb_sha / "basalt")

    arms_cfg = [
        ("A1_screen0", reb_bin, "basalt-c05ea5b2-screen0", f"{BASE_EXP},df2_nvfp4_head_screen=0", False),
        ("B1_screen1", reb_bin, "basalt-c05ea5b2-screen1", f"{BASE_EXP},df2_nvfp4_head_screen=1", True),
        ("B2_screen1", reb_bin, "basalt-c05ea5b2-screen1", f"{BASE_EXP},df2_nvfp4_head_screen=1", True),
        ("A2_screen0", reb_bin, "basalt-c05ea5b2-screen0", f"{BASE_EXP},df2_nvfp4_head_screen=0", False),
        ("C1_rc2_champ", rc2_bin, "basalt-rc2-6278d542", BASE_EXP, False),
    ]
    arms_out = {name: run_arm(name, b, tag, exp, scr) for name, b, tag, exp, scr in arms_cfg}

    # Per (workload, concurrency) and combined concurrency summary
    by_key: dict[str, dict] = {}
    for arm, rec in arms_out.items():
        for cell in rec["cells"]:
            key = f"{cell['workload']}_c{cell['concurrency']}"
            by_key.setdefault(key, {})[arm] = cell

    def metric_summary(vals: dict[str, float]) -> dict:
        a1, a2 = vals["A1_screen0"], vals["A2_screen0"]
        b1, b2 = vals["B1_screen1"], vals["B2_screen1"]
        c1 = vals["C1_rc2_champ"]
        mean_a = 0.5 * (a1 + a2)
        mean_b = 0.5 * (b1 + b2)
        best_a = max(a1, a2)
        a_spread = abs(a1 - a2) / mean_a * 100.0 if mean_a else 0.0
        return {
            "A1": round(a1, 2), "A2": round(a2, 2), "mean_A": round(mean_a, 2), "best_A": round(best_a, 2),
            "A_spread_pct": round(a_spread, 2),
            "B1": round(b1, 2), "B2": round(b2, 2), "mean_B": round(mean_b, 2),
            "C1_rc2": round(c1, 2),
            "delta_vs_mean_A_pct": round((mean_b - mean_a) / mean_a * 100.0, 2),
            "delta_vs_best_A_pct": round((mean_b - best_a) / best_a * 100.0, 2),
            "delta_vs_rc2_pct": round((mean_b - c1) / c1 * 100.0, 2),
            "both_B_gt_max_A": (b1 > best_a and b2 > best_a),
        }

    cell_rows = {}
    for key, m in sorted(by_key.items()):
        c = int(key.split("_c")[-1])
        cell_rows[key] = {
            "valid_all": all(m[a].get("valid") and m[a].get("prompt_tokens_ok") for a in m),
            "agg_decode_tok_s": metric_summary({a: m[a]["median_agg_decode_tok_s"] for a in m}),
            "stream_x_c_tok_s": metric_summary({a: m[a]["median_stream_tok_s"] * c for a in m}),
            "agg_e2e_tok_s": metric_summary({a: m[a]["median_agg_tok_s"] for a in m}),
        }

    # Combined across code + structured per concurrency
    combined: dict[str, dict] = {}
    for c in (1, 4, 8):
        keys = [f"code_c{c}", f"structured_c{c}"]
        def avg_arm(metric: str, mult: float = 1.0) -> dict[str, float]:
            return {
                arm: 0.5 * sum(by_key[k][arm][metric] * mult for k in keys)
                for arm in arms_out
            }
        combined[f"c{c}"] = {
            "agg_decode_tok_s": metric_summary(avg_arm("median_agg_decode_tok_s")),
            "stream_x_c_tok_s": metric_summary(avg_arm("median_stream_tok_s", float(c))),
            "agg_e2e_tok_s": metric_summary(avg_arm("median_agg_tok_s")),
        }

    summary = {
        "schema": "item235-abba-summary/1",
        "rebased_commit": "c05ea5b2135af75e0ec627f1069c694255f229f9",
        "rebased_pre_spill_fix_commit": "84a9e50b94474333d298c3d7287198cac8d9fd2a",
        "rebased_sha256": reb_sha,
        "original_sm121_commit": "4c32380d518044bd832900140fe5dbd625501ecc",
        "rc2_champion_commit": "6278d54247f615a6103b7b917b87d6d173cfa13d",
        "rc2_champion_sha256": rc2_sha,
        "combined": combined,
        "cells": cell_rows,
        "boards": {k: v.get("board") for k, v in arms_out.items()},
        "wire": {k: v.get("wire") for k, v in arms_out.items()},
        "drafter_mib": {k: v.get("drafter_mib") for k, v in arms_out.items()},
        "drafter_banners": {k: v.get("drafter_banner") for k, v in arms_out.items()},
    }
    (OUT_ROOT / "abba_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Run formal fast_gate.py --tier 2 --quality-mode exact --parity-first
    # Use c=1 decode and c=8 E2E (same canonical cells as Item #217 gate_pass.json)
    perf_json = OUT_ROOT / "perf_for_gate.json"
    c1_cand = combined["c1"]["stream_x_c_tok_s"]["mean_B"]
    c1_s0 = combined["c1"]["stream_x_c_tok_s"]["mean_A"]
    c1_rc2 = combined["c1"]["stream_x_c_tok_s"]["C1_rc2"]
    c8_cand = combined["c8"]["agg_e2e_tok_s"]["mean_B"]
    c8_s0 = combined["c8"]["agg_e2e_tok_s"]["mean_A"]
    c8_rc2 = combined["c8"]["agg_e2e_tok_s"]["C1_rc2"]
    perf_json.write_text(json.dumps({"8k_c1_tok_s": c1_cand, "8k_c8_tok_s": c8_cand}, indent=2) + "\n")

    p0 = WORK / "parity/fast_gate_spec0.json"
    p8 = WORK / "parity/fast_gate_spec8.json"

    for label, champ_c1, champ_c8, out_name in (
        ("vs_screen0", c1_s0, c8_s0, "gate_pass_vs_screen0.json"),
        ("vs_rc2_champ", c1_rc2, c8_rc2, "gate_pass.json"),
    ):
        fg_cmd = [
            sys.executable, FAST_GATE,
            "--candidate", f"c05ea5b2-rc2-df2-screen1-tail-lse-{label}",
            "--track", "basalt",
            "--arch", "sm_120",
            "--tier", "2",
            "--quality-mode", "exact",
            "--parity-first",
            "--champion-c1", str(champ_c1),
            "--champion-c8", str(champ_c8),
            "--perf-cmd", f"cat {perf_json}",
            "--parity-cmd-spec0", f"cat {p0}",
            "--parity-cmd-spec8", f"cat {p8}",
            "--out", str(OUT_ROOT / out_name),
        ]
        p = subprocess.run(fg_cmd, text=True, capture_output=True, check=False)
        (OUT_ROOT / f"fast_gate_{label}.log").write_text(p.stdout + "\n" + p.stderr)
        print(f"=== FAST_GATE TIER 2 ({label}) rc={p.returncode} ===", flush=True)
        print(p.stdout, flush=True)

    print("=== ITEM #235 COMBINED COLD ABBA SUMMARY (8K int8 DF2) ===", flush=True)
    for c in (1, 4, 8):
        sc = combined[f"c{c}"]["stream_x_c_tok_s"]
        e2 = combined[f"c{c}"]["agg_e2e_tok_s"]
        print(
            f"c={c}: stream*c A=({sc['A1']},{sc['A2']})->{sc['mean_A']} B=({sc['B1']},{sc['B2']})->{sc['mean_B']} "
            f"RC2={sc['C1_rc2']} (vs_s0={sc['delta_vs_mean_A_pct']:+.2f}% vs_rc2={sc['delta_vs_rc2_pct']:+.2f}%) | "
            f"E2E A={e2['mean_A']} B={e2['mean_B']} RC2={e2['C1_rc2']} (vs_s0={e2['delta_vs_mean_A_pct']:+.2f}% vs_rc2={e2['delta_vs_rc2_pct']:+.2f}%)",
            flush=True,
        )
    print("ITEM235_ABBA_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
