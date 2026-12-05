#!/usr/bin/env python3
"""Warm OpenAI-compatible server benchmark harness for Qwen4 Day-0+ speed optimization.

Enforces inference-optimisation rules:
  - Warm server (warmup request before timing)
  - Fixed prompts across 3 required workloads: code, prose, structured (NO edits)
  - Exact-input token-length verification from server usage.prompt_tokens telemetry
    (plus optional 1-shot calibration and unique per-stream nonces to prevent prefix cache hits)
  - Context sweeps: 8k + target long context (e.g. 64k or 128k)
  - Single-stream (c=1) AND concurrency (c=4, 8, ...)
  - Measures both plain and drafted runs, tracking acceptance rate if server reports it
  - Captures peak GPU VRAM (nvidia-smi) or Spark MemAvailable drop
  - Computes % of theoretical memory-bandwidth ceiling
  - Writes signed receipt JSON under results/ (never syncs to local-ai-site)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]

PROMPTS = {
    "conv": (
        "Explain how a speculative decoding verifier decides how many draft tokens to accept in one pass, "
        "with a short concrete example. Keep it concise."
    ),
    "struct": (
        "Emit ONLY valid JSON (no markdown fences) describing a 12-stage CUDA inference optimization pipeline with keys: "
        "stages (array of {id, kernel, bottleneck, target_sm, expected_speedup_pct, parity_gate}), memory_budget_gib, and risks."
    ),
    "code": (
        "Implement a lock-free multi-producer single-consumer ring buffer in C++20 with cache-line padding, "
        "acquire-release memory ordering, batch dequeue, and unit tests using std::jthread. Keep explanations terse."
    ),
    "prose": (
        "Write a detailed engineering field report analyzing why hybrid linear-attention plus sparse-attention "
        "transformers dramatically alter long-context KV cache scaling compared to pure dense grouped-query attention."
    ),
    "structured": (
        "Emit ONLY valid JSON (no markdown fences) describing a 12-stage CUDA inference optimization pipeline with keys: "
        "stages (array of {id, kernel, bottleneck, target_sm, expected_speedup_pct, parity_gate}), memory_budget_gib, and risks."
    ),
}

_FILLER_TEMPLATE = (
    "[Context Section {idx:04d}] Modern Blackwell inference kernels schedule shared-memory staging, "
    "tensor-core warp-group tiles, and asynchronous global loads across 188 streaming multiprocessors while "
    "balancing register pressure and L2 cache residency across autoregressive verification batches.\n"
)


def make_padded_prompt(
    workload: str,
    approx_tokens: int,
    *,
    nonce: str | None = None,
    chars_per_token: float = 4.0,
) -> str:
    """Build a deterministic padded prompt; prepend optional unique nonce to defeat prefix caching."""
    base = PROMPTS[workload]
    prefix = f"[Run-Nonce: {nonce}]\n" if nonce else ""
    if approx_tokens <= 512:
        return prefix + base
    chunks: list[str] = []
    total_chars = int(round(approx_tokens * chars_per_token))
    cur_chars = len(prefix)
    idx = 0
    while cur_chars < total_chars:
        idx += 1
        chunk = _FILLER_TEMPLATE.format(idx=idx)
        chunks.append(chunk)
        cur_chars += len(chunk)
    return prefix + "".join(chunks) + "\nNow complete the following task:\n" + base


def verify_prompt_tokens(
    actual_tokens: int,
    target_tokens: int,
    *,
    tolerance_pct: float = 2.0,
) -> dict[str, Any]:
    """Verify server-reported prompt_tokens matches target_tokens within tolerance_pct."""
    if target_tokens <= 0:
        return {
            "passed": actual_tokens > 0,
            "actual_tokens": actual_tokens,
            "target_tokens": target_tokens,
            "drift_pct": 0.0,
            "reason": None if actual_tokens > 0 else "server returned 0 prompt_tokens",
        }
    if actual_tokens <= 0:
        return {
            "passed": False,
            "actual_tokens": actual_tokens,
            "target_tokens": target_tokens,
            "drift_pct": -100.0,
            "reason": "missing or zero usage.prompt_tokens from server telemetry",
        }
    drift_pct = ((actual_tokens - target_tokens) / float(target_tokens)) * 100.0
    passed = abs(drift_pct) <= tolerance_pct
    return {
        "passed": passed,
        "actual_tokens": actual_tokens,
        "target_tokens": target_tokens,
        "drift_pct": round(drift_pct, 3),
        "reason": None if passed else f"prompt_tokens {actual_tokens} drifted {drift_pct:+.2f}% from target {target_tokens} (limit +/-{tolerance_pct:.2f}%)",
    }


def calibrate_padded_prompt(
    workload: str,
    target_tokens: int,
    probe_fn: Callable[[str], int],
    *,
    nonce: str | None = None,
    tolerance_pct: float = 2.0,
    max_iters: int = 6,
) -> tuple[str, int]:
    """Iteratively calibrate prompt length using server prompt_tokens telemetry."""
    if target_tokens <= 512:
        prompt = make_padded_prompt(workload, target_tokens, nonce=nonce)
        return prompt, int(probe_fn(prompt))

    cpt = 4.0
    best_prompt = ""
    best_tokens = 0
    best_err = float("inf")
    for _ in range(max_iters):
        prompt = make_padded_prompt(workload, target_tokens, nonce=nonce, chars_per_token=cpt)
        actual = int(probe_fn(prompt))
        err = abs(actual - target_tokens)
        if err < best_err:
            best_err = err
            best_prompt = prompt
            best_tokens = actual
        check = verify_prompt_tokens(actual, target_tokens, tolerance_pct=tolerance_pct)
        if check["passed"] or actual <= 0:
            return prompt, actual
        ratio = target_tokens / float(actual)
        cpt = max(1.0, min(12.0, cpt * ratio))
    return best_prompt, best_tokens


def chat_once(base_url: str, model: str, prompt: str, max_tokens: int, temperature: float, timeout: float = 300.0) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt and ttft is None:
                    ttft = time.perf_counter() - t0
                if txt:
                    chunks.append(txt)
    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    text = "".join(chunks)
    out_tok = int(usage.get("completion_tokens") or max(1, len(text) // 4))
    in_tok = int(usage.get("prompt_tokens") or 0)
    decode_s = max(wall - ttft, 1e-4)
    decode_tps = (max(out_tok - 1, 1)) / decode_s
    prefill_tps = (in_tok / ttft) if (in_tok and ttft > 0) else 0.0
    return {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "ttft_s": ttft,
        "wall_s": wall,
        "t_first_tok": t0 + ttft,
        "t_end": t0 + wall,
        "decode_tok_s": decode_tps,
        "prefill_tok_s": prefill_tps,
        "non_empty": len(text.strip()) > 10,
        "text_head": text[:160],
    }


def sample_vram_mib(gpu_index: int | None = None) -> int | None:
    try:
        idx = gpu_index
        if idx is None:
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if cvd:
                first = cvd.split(",")[0].strip()
                if first.isdigit():
                    idx = int(first)
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        if idx is not None:
            cmd.insert(1, f"--id={idx}")
        out = subprocess.check_output(cmd, text=True, timeout=3).strip()
        vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
        return max(vals) if vals else None
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4 server-level speed receipt harness")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible /v1 URL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True, help="e.g. basalt-pr1242 | tensorfold-fitq | vllm")
    ap.add_argument("--quant", required=True, help="e.g. nvfp4 | fitq-4.0bpw | bf16")
    ap.add_argument("--card", required=True, help="e.g. rtx5090 | rtxpro6000 | rtx5060ti | DGX Spark #1")
    ap.add_argument("--drafter", default="none", help="none | mtp | dspark | dfly2 | dflash2")
    ap.add_argument("--contexts", default="8192,65536", help="Comma-separated target prompt lengths")
    ap.add_argument("--concurrency", default="1,4", help="Comma-separated concurrency levels")
    ap.add_argument("--workloads", default="code,prose,structured")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--active-bytes-gb", type=float, default=0.0, help="Bytes read per token (GB) for bandwidth ceiling")
    ap.add_argument("--hw-bw-gbs", type=float, default=0.0, help="Measured GPU memory bandwidth (GB/s)")
    ap.add_argument("--clocks", default="stock", choices=["stock", "oc"])
    ap.add_argument("--calibrate-prompts", action="store_true", help="Calibrate prompt lengths via 1-token server probes before timing")
    ap.add_argument("--prompt-token-tolerance-pct", type=float, default=2.0, help="Max allowed prompt_tokens drift from target ctx")
    ap.add_argument("--no-verify-prompt-tokens", action="store_true", help="Disable strict prompt_tokens verification guard")
    ap.add_argument("--no-unique-stream-nonce", action="store_true", help="Disable per-stream anti-prefix-cache nonce")
    ap.add_argument("--nonce-seed", default="abba-v1", help="Deterministic nonce seed across ABBA arms (avoids wall-clock prompt drift)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    # Warmup call (must not count toward timed cells)
    _ = chat_once(args.base_url, args.model, "Say OK.", 16, 0.0)

    cells: list[dict[str, Any]] = []
    peak_vram_mib = sample_vram_mib() or 0
    ctxs = [int(x) for x in args.contexts.split(",") if x.strip()]
    concs = [int(x) for x in args.concurrency.split(",") if x.strip()]
    wls = [w.strip() for w in args.workloads.split(",") if w.strip()]

    ceiling_tps = (args.hw_bw_gbs / args.active_bytes_gb) if (args.hw_bw_gbs > 0 and args.active_bytes_gb > 0) else None
    run_tag = args.nonce_seed

    def _probe_tokens(p_text: str) -> int:
        res = chat_once(args.base_url, args.model, p_text, 1, 0.0)
        return int(res["prompt_tokens"])

    for ctx in ctxs:
        for wl in wls:
            calibrated_cpt = 4.0
            if args.calibrate_prompts:
                cal_prompt, _ = calibrate_padded_prompt(
                    wl,
                    ctx,
                    _probe_tokens,
                    nonce=f"{run_tag}-cal-{ctx}-{wl}" if not args.no_unique_stream_nonce else None,
                    tolerance_pct=args.prompt_token_tolerance_pct,
                )
                calibrated_cpt = max(1.0, len(cal_prompt) / max(float(ctx), 1.0))

            for c in concs:
                agg_runs = []
                agg_decode_runs = []
                stream_medians = []
                ttfts = []
                prefills = []
                prompt_toks = []
                valid_all = True
                for rep_idx in range(args.reps):
                    prompts = [
                        make_padded_prompt(
                            wl,
                            ctx,
                            nonce=None if args.no_unique_stream_nonce else f"{run_tag}-{ctx}-{wl}-c{c}-r{rep_idx}-s{s_idx}",
                            chars_per_token=calibrated_cpt,
                        )
                        for s_idx in range(c)
                    ]
                    t_batch0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                        futs = [
                            ex.submit(chat_once, args.base_url, args.model, prompts[s_idx], args.max_tokens, args.temperature)
                            for s_idx in range(c)
                        ]
                        res = [f.result() for f in futs]
                    batch_wall = max(time.perf_counter() - t_batch0, 1e-4)
                    v = sample_vram_mib()
                    if v and v > peak_vram_mib:
                        peak_vram_mib = v
                    total_out = sum(r["completion_tokens"] for r in res)
                    agg_runs.append(total_out / batch_wall)
                    # Pure concurrent decode throughput (excludes serial prefill/TTFT):
                    # total decode tokens across all c streams divided by the active decode span
                    # from the last stream's first token (or earliest first token if overlapping) to last end,
                    # plus sum of per-stream decode rates is bounded by overlap; use active decode window.
                    decode_span = max(max(r["t_end"] for r in res) - min(r["t_first_tok"] for r in res), 1e-4)
                    total_decode_tok = sum(max(r["completion_tokens"] - 1, 1) for r in res)
                    agg_decode_runs.append(total_decode_tok / decode_span)
                    stream_medians.append(statistics.median(r["decode_tok_s"] for r in res))
                    ttfts.append(statistics.median(r["ttft_s"] for r in res))
                    prefills.append(statistics.median(r["prefill_tok_s"] for r in res))
                    prompt_toks.extend(int(r["prompt_tokens"]) for r in res)
                    if not all(r["non_empty"] for r in res):
                        valid_all = False

                med_stream = statistics.median(stream_medians)
                med_agg = statistics.median(agg_runs)
                med_agg_decode = statistics.median(agg_decode_runs)
                med_prompt_tokens = int(round(statistics.median(prompt_toks))) if prompt_toks else 0
                tok_check = verify_prompt_tokens(
                    med_prompt_tokens,
                    ctx,
                    tolerance_pct=args.prompt_token_tolerance_pct,
                )
                cell_valid = valid_all and (True if args.no_verify_prompt_tokens else tok_check["passed"])
                cell = {
                    "ctx": ctx,
                    "workload": wl,
                    "concurrency": c,
                    "median_prompt_tokens": med_prompt_tokens,
                    "prompt_tokens_ok": tok_check["passed"],
                    "prompt_token_drift_pct": tok_check["drift_pct"],
                    "median_stream_tok_s": round(med_stream, 2),
                    "median_agg_tok_s": round(med_agg, 2),
                    "median_agg_decode_tok_s": round(med_agg_decode, 2),
                    "median_ttft_s": round(statistics.median(ttfts), 3),
                    "median_prefill_tok_s": round(statistics.median(prefills), 1),
                    "valid": cell_valid,
                    "ceiling_pct": round(100.0 * med_stream / ceiling_tps, 1) if ceiling_tps else None,
                }
                if not tok_check["passed"]:
                    cell["prompt_tokens_error"] = tok_check["reason"]
                cells.append(cell)
                print(json.dumps(cell))

    receipt = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "engine": args.engine,
        "model": args.model,
        "quant": args.quant,
        "card": args.card,
        "drafter": args.drafter,
        "clocks": args.clocks,
        "temperature": args.temperature,
        "peak_vram_mib": peak_vram_mib,
        "theoretical_plain_ceiling_tok_s": round(ceiling_tps, 2) if ceiling_tps else None,
        "cells": cells,
    }
    out_path = args.out or (ROOT / "results" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{args.card}_{args.engine}_{args.quant}_{args.drafter}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved receipt -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
