#!/usr/bin/env python3
"""Item #192 (P0 Item #176) Arm B Part 1: 4-leg Fresh vs Post-Probe solo DFlash2 proof on RTX PRO 6000 (sm_120).
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Runs the EXACT Item #164 speed_st 8K code (8,232 tok) and structured (8,189 tok) prompts with
--max-running 1 --spec 8 --dflash2 (temperature 0, 200 tokens) in 4 legs:
  1. 4e74c440-FRESH      : brand-new server per prompt (NO warmup, NO calibration probe)
  2. 4e74c440-POST-PROBE : single server with exact Item #164 55-tok warmup + 1-tok calibration probes before prompts
  3. rc2_6278d542-FRESH      : brand-new server per prompt (NO warmup, NO calibration probe)
  4. rc2_6278d542-POST-PROBE : single server with exact Item #164 55-tok warmup + 1-tok calibration probes before prompts

Captures exact 200 integer token IDs per request via a non-intrusive ProcessEngine.generate trace hook
(zero changes to basalt binary or serve source), plus engine-reported DFlash2 accepted/offered drafts
and decode tok/s (prefill NOT reported).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, "/home/lasse/qwen4/bench")
import speed_receipt as sr  # noqa: E402

MODEL_FILE = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DF2_DIR = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-rc2-unified/data/profiles/qwen4exp-40x256.prof"
SERVE_SRC = "/scratch/src/basalt-rc2-unified"
SERVER_PY = "/scratch/work/official1263-venv/bin/python"
MODEL_ALIAS = "RadixArk--Qwen4-35B-A3B-NVFP4"
EXP_STR = "a3b_down_stream_min=65,df2_max_t=8"
NONCE_SEED = "item164-slot0-drain-st-v1"
PORT = 24985
BASE_URL = f"http://127.0.0.1:{PORT}/v1"

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")

SERVER_WRAPPER = r'''
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["SERVE_SRC"])
from serve.engine.process import ProcessEngine

trace_path = Path(os.environ["TOKEN_TRACE_FILE"])
_orig_gen = ProcessEngine.generate

def _traced_gen(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
    toks = []
    try:
        for tok in _orig_gen(self, ids, max_new, sampling, cancel, embeddings, session, stop_soon):
            if tok is not None:
                toks.append(int(tok))
            yield tok
    finally:
        last = getattr(self, "last", None)
        rec = {
            "max_new": int(max_new),
            "n_tokens": len(toks),
            "token_ids": toks,
            "last": last if isinstance(last, dict) else str(last),
        }
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

ProcessEngine.generate = _traced_gen

from serve import server
sys.argv = ["serve.server"] + sys.argv[1:]
server.main()
'''


def wait_gpu_idle() -> None:
    for _ in range(60):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
            env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")


def parse_engine_requests(engine_log_text: str) -> list[dict]:
    pat = re.compile(
        r"basalt serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in [\d.]+ ms \([\d.]+ tok/s\), "
        r"(\d+) generated in ([\d.]+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)"
    )
    out = []
    for m in pat.finditer(engine_log_text):
        out.append({
            "prompt_tokens": int(m.group(1)),
            "reused_tokens": int(m.group(2)),
            "read_tokens": int(m.group(3)),
            "generated_tokens": int(m.group(4)),
            "decode_ms": float(m.group(5)),
            "engine_decode_tok_s": float(m.group(6)),
            "drafts_accepted": int(m.group(7)),
            "drafts_offered": int(m.group(8)),
        })
    return out


def check_residency(engine_log_text: str) -> dict:
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", engine_log_text)]
    cpu = [float(n) for n in re.findall(r"([0-9.]+) CPU experts", engine_log_text)]
    return {
        "min_expert_cache_slots": min(cache) if cache else None,
        "max_expert_cache_slots": max(cache) if cache else None,
        "max_cpu_experts": max(cpu, default=0.0),
        "full_10240": bool(cache) and min(cache) == 10240 and not any(cpu),
    }


def start_server(binary: str, out_dir: Path, wrapper_path: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_file = out_dir / "token_trace.jsonl"
    if trace_file.exists():
        trace_file.unlink()
    cmd = [
        SERVER_PY, str(wrapper_path),
        "--alias", MODEL_ALIAS,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "--gpu", "0",
        "--answer-room", "0",
        "--engine-bin", binary,
        "--model", MODEL_FILE,
        "--max-context", "8704",
        "--max-running", "1",
        "--expert-profile", PROFILE,
        "--expert-cache", "10240",
        "--resident-experts",
        "--ple-io", "direct",
        "--kv", "int8",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--suffix-draft", "0",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0",
        "--prompt-cache", "0",
        "--exp", EXP_STR,
        "--spec", "8",
        "--dflash2", DF2_DIR,
    ]
    (out_dir / "command.txt").write_text(shlex.join(cmd) + "\n")
    wait_gpu_idle()

    ready = threading.Event()
    log_state = {"path": None, "offset": 0}

    env = dict(
        ENV,
        SERVE_SRC=SERVE_SRC,
        PYTHONPATH=SERVE_SRC,
        TOKEN_TRACE_FILE=str(trace_file),
        XDG_CACHE_HOME=str(out_dir / "cache"),
        PYTHONUNBUFFERED="1",
    )
    server = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
    )

    def _reader():
        with (out_dir / "server.log").open("w", buffering=1) as fh:
            for line in server.stdout:
                fh.write(line)
                if "engine log: " in line:
                    p = Path(line.split("engine log: ", 1)[1].strip())
                    log_state["path"] = p
                    log_state["offset"] = p.stat().st_size if p.is_file() else 0
                if re.search(r"weights\s+loaded, ctx=", line):
                    ready.set()
            ready.set()

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    if not ready.wait(timeout=180) or server.poll() is not None or log_state["path"] is None:
        stop_server(server, th, log_state, out_dir)
        raise RuntimeError(f"Server failed to start in {out_dir}; see server.log")
    return server, th, log_state, trace_file


def stop_server(server, th, log_state: dict, out_dir: Path) -> str:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()
    th.join(timeout=10)
    engine_text = ""
    if log_state["path"] is not None and log_state["path"].exists():
        with log_state["path"].open("rb") as fh:
            fh.seek(log_state["offset"])
            raw = fh.read()
        (out_dir / "engine.log").write_bytes(raw)
        engine_text = raw.decode("utf-8", errors="replace")
    return engine_text


def read_traces(trace_file: Path) -> list[dict]:
    return [json.loads(line) for line in trace_file.read_text().splitlines() if line.strip()]


def calibrate_exact_item164_prompts(binary: str, out_dir: Path, wrapper_path: Path) -> dict:
    """Reproduce exact Item #164 speed_st calibration probes to obtain the exact 8232/8189 prompts."""
    server, th, log_state, trace_file = start_server(binary, out_dir, wrapper_path)
    cal = {}
    try:
        # Same warmup + calibration probes as speed_receipt.py --profile iterate --prompt-token-tolerance-pct 1
        _ = sr.chat_once(BASE_URL, MODEL_ALIAS, "Say OK.", 16, 0.0)
        for wl in ("code", "structured"):
            probe_prompts = []

            def _probe(p_text: str) -> int:
                res = sr.chat_once(BASE_URL, MODEL_ALIAS, p_text, 1, 0.0)
                probe_prompts.append({"prompt": p_text, "prompt_tokens": int(res["prompt_tokens"])})
                return int(res["prompt_tokens"])

            cal_prompt, cal_tokens = sr.calibrate_padded_prompt(
                wl, 8192, _probe,
                nonce=f"{NONCE_SEED}-cal-8192-{wl}",
                tolerance_pct=1.0,
            )
            cpt = max(1.0, len(cal_prompt) / 8192.0)
            timed_prompts = [
                {
                    "id": f"{wl}_r{r}",
                    "workload": wl,
                    "rep": r,
                    "prompt": sr.make_padded_prompt(
                        wl, 8192,
                        nonce=f"{NONCE_SEED}-8192-{wl}-c1-r{r}-s0",
                        chars_per_token=cpt,
                    ),
                }
                for r in (0, 1)
            ]
            cal[wl] = {
                "calibrated_cpt": cpt,
                "cal_tokens": cal_tokens,
                "probes": probe_prompts,
                "timed_prompts": timed_prompts,
            }
    finally:
        stop_server(server, th, log_state, out_dir)
    return cal


def run_fresh_leg(leg_name: str, binary: str, cal: dict, root: Path, wrapper_path: Path) -> dict:
    """Start a brand-new server with ZERO prior requests for EACH timed prompt."""
    leg_dir = root / leg_name
    leg_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for wl in ("code", "structured"):
        for item in cal[wl]["timed_prompts"]:
            pid = item["id"]
            pdir = leg_dir / pid
            server, th, log_state, trace_file = start_server(binary, pdir, wrapper_path)
            try:
                http_res = sr.chat_once(BASE_URL, MODEL_ALIAS, item["prompt"], 200, 0.0)
            finally:
                eng_text = stop_server(server, th, log_state, pdir)
            traces = read_traces(trace_file)
            eng_reqs = parse_engine_requests(eng_text)
            assert len(traces) == 1 and len(eng_reqs) == 1, f"{leg_name}/{pid}: expected 1 req, got trace={len(traces)} eng={len(eng_reqs)}"
            t0 = traces[0]
            e0 = eng_reqs[0]
            assert len(t0["token_ids"]) == 200, f"{leg_name}/{pid}: got {len(t0['token_ids'])} tokens"
            results[pid] = {
                "prompt_tokens": e0["prompt_tokens"],
                "completion_tokens": len(t0["token_ids"]),
                "token_ids": t0["token_ids"],
                "token_ids_sha256": hashlib.sha256(",".join(map(str, t0["token_ids"])).encode()).hexdigest(),
                "drafts_accepted": e0["drafts_accepted"],
                "drafts_offered": e0["drafts_offered"],
                "accept_rate": round(e0["drafts_accepted"] / max(e0["drafts_offered"], 1), 4),
                "engine_decode_tok_s": e0["engine_decode_tok_s"],
                "http_decode_tok_s": round(http_res["decode_tok_s"], 2),
                "decode_ms": e0["decode_ms"],
                "residency": check_residency(eng_text),
            }
            print(
                f"  [{leg_name}] {pid}: prompt={e0['prompt_tokens']} gen={len(t0['token_ids'])} "
                f"eng_dec={e0['engine_decode_tok_s']} http_dec={results[pid]['http_decode_tok_s']} "
                f"df2={e0['drafts_accepted']}/{e0['drafts_offered']} sha={results[pid]['token_ids_sha256'][:12]}",
                flush=True,
            )
    return results


def run_post_probe_leg(leg_name: str, binary: str, cal: dict, root: Path, wrapper_path: Path) -> dict:
    """Single server running exact Item #164 sequence: 55-tok warmup + cal probes + timed prompts."""
    leg_dir = root / leg_name
    server, th, log_state, trace_file = start_server(binary, leg_dir, wrapper_path)
    timed_order = []
    http_map = {}
    try:
        # 1. Exact 55-tok warmup
        w = sr.chat_once(BASE_URL, MODEL_ALIAS, "Say OK.", 16, 0.0)
        print(f"  [{leg_name}] warmup: prompt={w['prompt_tokens']} gen={w['completion_tokens']}", flush=True)
        # 2. Exact Item #164 interleaved cal probes -> timed reps per workload
        for wl in ("code", "structured"):
            for p_idx, probe in enumerate(cal[wl]["probes"]):
                pr = sr.chat_once(BASE_URL, MODEL_ALIAS, probe["prompt"], 1, 0.0)
                print(f"  [{leg_name}] cal_{wl}_{p_idx}: prompt={pr['prompt_tokens']} gen={pr['completion_tokens']}", flush=True)
            for item in cal[wl]["timed_prompts"]:
                pid = item["id"]
                timed_order.append(pid)
                http_map[pid] = sr.chat_once(BASE_URL, MODEL_ALIAS, item["prompt"], 200, 0.0)
    finally:
        eng_text = stop_server(server, th, log_state, leg_dir)

    traces = read_traces(trace_file)
    eng_reqs = parse_engine_requests(eng_text)
    residency = check_residency(eng_text)
    assert len(traces) == len(eng_reqs), f"{leg_name}: trace={len(traces)} != eng={len(eng_reqs)}"

    # Identify the 4 timed requests (generated == 200) in exact order
    timed_pairs = [(t, e) for t, e in zip(traces, eng_reqs) if e["generated_tokens"] == 200]
    assert len(timed_pairs) == len(timed_order) == 4, f"{leg_name}: expected 4 timed reqs, got {len(timed_pairs)}"

    results = {}
    for pid, (t0, e0) in zip(timed_order, timed_pairs):
        assert len(t0["token_ids"]) == 200, f"{leg_name}/{pid}: got {len(t0['token_ids'])} tokens"
        results[pid] = {
            "prompt_tokens": e0["prompt_tokens"],
            "completion_tokens": len(t0["token_ids"]),
            "token_ids": t0["token_ids"],
            "token_ids_sha256": hashlib.sha256(",".join(map(str, t0["token_ids"])).encode()).hexdigest(),
            "drafts_accepted": e0["drafts_accepted"],
            "drafts_offered": e0["drafts_offered"],
            "accept_rate": round(e0["drafts_accepted"] / max(e0["drafts_offered"], 1), 4),
            "engine_decode_tok_s": e0["engine_decode_tok_s"],
            "http_decode_tok_s": round(http_map[pid]["decode_tok_s"], 2),
            "decode_ms": e0["decode_ms"],
            "residency": residency,
        }
        print(
            f"  [{leg_name}] {pid}: prompt={e0['prompt_tokens']} gen={len(t0['token_ids'])} "
            f"eng_dec={e0['engine_decode_tok_s']} http_dec={results[pid]['http_decode_tok_s']} "
            f"df2={e0['drafts_accepted']}/{e0['drafts_offered']} sha={results[pid]['token_ids_sha256'][:12]}",
            flush=True,
        )
    return results


def cmp_pair(a: dict, b: dict) -> dict:
    ids_a, ids_b = a["token_ids"], b["token_ids"]
    matches = sum(x == y for x, y in zip(ids_a, ids_b))
    fdiff = next(({"index": i, "left": x, "right": y} for i, (x, y) in enumerate(zip(ids_a, ids_b)) if x != y), None)
    return {
        "exact_200": ids_a == ids_b and len(ids_a) == 200,
        "matched_tokens": matches,
        "total_tokens": len(ids_a),
        "first_diff": fdiff,
        "drafts_left": [a["drafts_accepted"], a["drafts_offered"]],
        "drafts_right": [b["drafts_accepted"], b["drafts_offered"]],
        "eng_dec_left": a["engine_decode_tok_s"],
        "eng_dec_right": b["engine_decode_tok_s"],
    }


def summarize_leg(leg: dict) -> dict:
    acc = sum(v["drafts_accepted"] for v in leg.values())
    off = sum(v["drafts_offered"] for v in leg.values())
    eng_mean = sum(v["engine_decode_tok_s"] for v in leg.values()) / len(leg)
    http_mean = sum(v["http_decode_tok_s"] for v in leg.values()) / len(leg)
    return {
        "total_accepted": acc,
        "total_offered": off,
        "accept_rate": round(acc / max(off, 1), 4),
        "mean_engine_decode_tok_s": round(eng_mean, 2),
        "mean_http_decode_tok_s": round(http_mean, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    args = ap.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    wrapper_path = args.root / "traced_server.py"
    wrapper_path.write_text(SERVER_WRAPPER)

    print("Step 0: Calibrating exact Item #164 speed_st prompts (code=8232, structured=8189)...", flush=True)
    cal = calibrate_exact_item164_prompts(args.cand_bin, args.root / "cal_setup", wrapper_path)

    legs = {}
    print("Leg 1/4: 4e74c440-FRESH (no warmup/probe, clean server per prompt)...", flush=True)
    legs["4e74c440_fresh"] = run_fresh_leg("leg1_4e74c440_fresh", args.base_bin, cal, args.root, wrapper_path)

    print("Leg 2/4: 4e74c440-POST-PROBE (55-tok warmup + 1-tok cal probes)...", flush=True)
    legs["4e74c440_post_probe"] = run_post_probe_leg("leg2_4e74c440_post_probe", args.base_bin, cal, args.root, wrapper_path)

    print("Leg 3/4: rc2_6278d542-FRESH (no warmup/probe, clean server per prompt)...", flush=True)
    legs["rc2_6278d542_fresh"] = run_fresh_leg("leg3_rc2_6278d542_fresh", args.cand_bin, cal, args.root, wrapper_path)

    print("Leg 4/4: rc2_6278d542-POST-PROBE (55-tok warmup + 1-tok cal probes)...", flush=True)
    legs["rc2_6278d542_post_probe"] = run_post_probe_leg("leg4_rc2_6278d542_post_probe", args.cand_bin, cal, args.root, wrapper_path)

    pids = ["code_r0", "code_r1", "structured_r0", "structured_r1"]
    comparisons = {
        "cand_post_vs_cand_fresh": {p: cmp_pair(legs["rc2_6278d542_post_probe"][p], legs["rc2_6278d542_fresh"][p]) for p in pids},
        "cand_fresh_vs_base_fresh": {p: cmp_pair(legs["rc2_6278d542_fresh"][p], legs["4e74c440_fresh"][p]) for p in pids},
        "cand_post_vs_base_fresh": {p: cmp_pair(legs["rc2_6278d542_post_probe"][p], legs["4e74c440_fresh"][p]) for p in pids},
        "base_post_vs_base_fresh": {p: cmp_pair(legs["4e74c440_post_probe"][p], legs["4e74c440_fresh"][p]) for p in pids},
    }

    leg_summaries = {k: summarize_leg(v) for k, v in legs.items()}
    cand_post_eq_cand_fresh = all(v["exact_200"] for v in comparisons["cand_post_vs_cand_fresh"].values())
    cand_fresh_eq_base_fresh = all(v["exact_200"] for v in comparisons["cand_fresh_vs_base_fresh"].values())
    cand_post_eq_base_fresh = all(v["exact_200"] for v in comparisons["cand_post_vs_base_fresh"].values())
    base_post_diverged_from_base_fresh = any(not v["exact_200"] for v in comparisons["base_post_vs_base_fresh"].values())

    proof_passed = bool(
        cand_post_eq_cand_fresh
        and cand_fresh_eq_base_fresh
        and cand_post_eq_base_fresh
        and base_post_diverged_from_base_fresh
    )

    summary = {
        "schema": "item204-rc2-4leg-proof/1",
        "hardware": "NVIDIA RTX PRO 6000 Blackwell 96 GB (sm_120)",
        "collaborators": [
            "Lasse (Maxrio9 / @lasse_ai)",
            "Niklas Lenz (Nipale-ai / @niklaslenz_ai)",
        ],
        "nonce_seed": NONCE_SEED,
        "exp": EXP_STR,
        "leg_summaries": leg_summaries,
        "comparisons": comparisons,
        "checks": {
            "cand_post_eq_cand_fresh_800_of_800": cand_post_eq_cand_fresh,
            "cand_fresh_eq_base_fresh_800_of_800": cand_fresh_eq_base_fresh,
            "cand_post_eq_base_fresh_800_of_800": cand_post_eq_base_fresh,
            "base_post_diverged_from_base_fresh": base_post_diverged_from_base_fresh,
        },
        "proof_passed": proof_passed,
        "legs": legs,
    }
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("4-LEG SUMMARIES:", json.dumps(leg_summaries, indent=2), flush=True)
    print("4-LEG CHECKS:", json.dumps(summary["checks"], indent=2), flush=True)
    print("ARM B 4-LEG PROOF:", "PASS" if proof_passed else "FAIL", flush=True)
    return 0 if proof_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
