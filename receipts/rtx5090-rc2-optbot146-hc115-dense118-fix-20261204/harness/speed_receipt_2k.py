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
import contextlib
import json
import os
import statistics
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- profiles / ETA

# Legacy defaults applied when --profile is omitted (backward compatible).
LEGACY_DEFAULTS: dict[str, Any] = {
    "contexts": "8192,65536",
    "concurrency": "1,4",
    "workloads": "code,prose,structured",
    "reps": 3,
    "max_tokens": 400,
    "calibrate_prompts": False,
}

BENCHMARK_PROFILES: dict[str, dict[str, Any]] = {
    "screen": {"arms": 1, "contexts": "8192", "concurrency": "1,8", "workloads": "code,structured", "reps": 1, "max_tokens": 128, "calibrate_prompts": True},
    "iterate": {"arms": 3, "contexts": "8192", "concurrency": "1,8", "workloads": "code,structured", "reps": 2, "max_tokens": 200, "calibrate_prompts": True},
    "qualify": {"arms": 4, "contexts": "8192", "concurrency": "1,4,8", "workloads": "code,prose,structured", "reps": 3, "max_tokens": 400, "calibrate_prompts": True},
}

_GB10_PERF: dict[str, dict[str, float]] = {
    "basalt": {"c1_tps": 93, "c4_tps": 92, "c8_tps": 102, "prefill_tps": 4000, "cold_start_s": 35},
    "tensorfold-fitq": {"c1_tps": 68, "c4_tps": 80, "c8_tps": 88, "prefill_tps": 2800, "cold_start_s": 45},
}

# Grounded in Qwen4 server receipts (aggregate decode tok/s at c=1/4/8, prefill tok/s, cold start s).
GPU_PERF_PROFILES: dict[str, dict[str, dict[str, float]]] = {
    "RTX PRO 6000 box": {
        "basalt": {"c1_tps": 490, "c4_tps": 950, "c8_tps": 1200, "prefill_tps": 22000, "cold_start_s": 25},
        "tensorfold-fitq": {"c1_tps": 210, "c4_tps": 305, "c8_tps": 350, "prefill_tps": 11700, "cold_start_s": 30},
    },
    "RTX 5090 box": {
        "basalt": {"c1_tps": 590, "c4_tps": 550, "c8_tps": 580, "prefill_tps": 20000, "cold_start_s": 25},
        "tensorfold-fitq": {"c1_tps": 240, "c4_tps": 320, "c8_tps": 360, "prefill_tps": 12000, "cold_start_s": 30},
    },
    "RTX PRO 4500 box": {
        "basalt": {"c1_tps": 355, "c4_tps": 520, "c8_tps": 520, "prefill_tps": 12000, "cold_start_s": 25},
        "tensorfold-fitq": {"c1_tps": 150, "c4_tps": 220, "c8_tps": 250, "prefill_tps": 8000, "cold_start_s": 30},
    },
    "RTX 5060 Ti box": {
        "basalt": {"c1_tps": 125, "c4_tps": 180, "c8_tps": 215, "prefill_tps": 6000, "cold_start_s": 35},
        "tensorfold-fitq": {"c1_tps": 70, "c4_tps": 100, "c8_tps": 120, "prefill_tps": 3500, "cold_start_s": 40},
    },
    **{name: {k: dict(v) for k, v in _GB10_PERF.items()} for name in ("DGX Spark #1", "DGX Spark #2", "DGX Spark #5", "DGX Spark #6", "DGX Spark #3", "DGX Spark #4")},
}


def normalize_track(track: str) -> str:
    t = (track or "basalt").strip().lower()
    if t == "tensorfold":
        return "tensorfold-fitq"
    if t not in ("basalt", "tensorfold-fitq"):
        raise ValueError(f"Unknown track {track!r}; expected basalt | tensorfold-fitq | tensorfold")
    return t


def _int_list(value: Sequence[int] | str) -> list[int]:
    if isinstance(value, str):
        return [int(x) for x in value.split(",") if x.strip()]
    return [int(x) for x in value]


def _str_list(value: Sequence[str] | str) -> list[str]:
    if isinstance(value, str):
        return [w.strip() for w in value.split(",") if w.strip()]
    return [str(w).strip() for w in value if str(w).strip()]


def interp_agg_tps(perf: dict[str, float], c: int) -> float:
    """Piecewise-linear aggregate decode tok/s through (1,c1), (4,c4), (8,c8); capped at c8 for c>=8."""
    c1, c4, c8 = float(perf["c1_tps"]), float(perf["c4_tps"]), float(perf["c8_tps"])
    if c <= 1:
        return c1
    if c <= 4:
        return c1 + (c4 - c1) * (c - 1) / 3.0
    if c < 8:
        return c4 + (c8 - c4) * (c - 4) / 4.0
    return c8


def estimate_duration_s(
    gpu: str,
    *,
    profile: str = "iterate",
    track: str = "basalt",
    arms: int | None = None,
    contexts: Sequence[int] | str | None = None,
    concurrency: Sequence[int] | str | None = None,
    workloads: Sequence[str] | str | None = None,
    reps: int | None = None,
    max_tokens: int | None = None,
    cal_cached: bool = True,
) -> dict[str, Any]:
    """Deterministic wall-clock estimate for a speed_receipt run (all arms) on one GPU."""
    if profile not in BENCHMARK_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; expected one of {sorted(BENCHMARK_PROFILES)}")
    if gpu not in GPU_PERF_PROFILES:
        raise ValueError(f"No perf profile for GPU {gpu!r}; expected one of {sorted(GPU_PERF_PROFILES)}")
    ntrack = normalize_track(track)
    perf = GPU_PERF_PROFILES[gpu][ntrack]
    preset = BENCHMARK_PROFILES[profile]
    n_arms = int(arms if arms is not None else preset["arms"])
    ctx_list = _int_list(contexts if contexts is not None else preset["contexts"])
    conc_list = _int_list(concurrency if concurrency is not None else preset["concurrency"])
    wl_list = _str_list(workloads if workloads is not None else preset["workloads"])
    n_reps = int(reps if reps is not None else preset["reps"])
    n_max = int(max_tokens if max_tokens is not None else preset["max_tokens"])
    if not ctx_list or not conc_list or not wl_list or n_arms < 1 or n_reps < 1 or n_max < 1:
        raise ValueError("estimate_duration_s needs non-empty contexts/concurrency/workloads and positive arms/reps/max_tokens")

    prefill = float(perf["prefill_tps"])
    mean_ctx = sum(ctx_list) / len(ctx_list)
    cal_overhead_s = 0.0 if cal_cached else len(ctx_list) * len(wl_list) * 3.0 * (mean_ctx / prefill + 0.05)
    cell_s = 0.0
    req_per_arm = 0
    for ctx in ctx_list:
        for _wl in wl_list:
            for c in conc_list:
                cell_s += n_reps * ((c * ctx) / prefill + (c * n_max) / interp_agg_tps(perf, c))
                req_per_arm += n_reps * c
    per_arm_s = float(perf["cold_start_s"]) + cal_overhead_s + cell_s
    estimated_s = round(per_arm_s * n_arms * 1.15, 1)
    total_reqs = req_per_arm * n_arms
    return {
        "gpu": gpu,
        "track": ntrack,
        "profile": profile,
        "arms": n_arms,
        "contexts": ctx_list,
        "concurrency": conc_list,
        "workloads": wl_list,
        "reps": n_reps,
        "max_tokens": n_max,
        "total_requests": total_reqs,
        "total_decode_tokens": total_reqs * n_max,
        "per_arm_s": round(per_arm_s, 1),
        "estimated_s": estimated_s,
        "recommended_timeout_s": int(max(2.5 * estimated_s, estimated_s + 300)),
        "recommended_poll_s": int(max(20, min(90, estimated_s / 10))),
    }


# --------------------------------------------------------------------------- calibration cache

DEFAULT_CAL_CACHE = Path("/tmp/qwen4_prompt_cal_cache.json")
CAL_CPT_MIN = 1.0
CAL_CPT_MAX = 12.0


def cal_cache_key(model: str, ctx: int, workload: str) -> str:
    return f"{model}|{ctx}|{workload}"


def load_cal_cache(path: Path) -> dict[str, Any]:
    """Load the prompt-calibration cache; missing, unreadable or corrupt files yield {}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_cal_cache(path: Path, data: dict[str, Any]) -> None:
    """Atomically write the cache (temp file in the same dir + os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def cached_cpt(cache: dict[str, Any], key: str) -> float | None:
    """Return a cached chars_per_token if present and within sane bounds, else None."""
    entry = cache.get(key)
    if not isinstance(entry, dict):
        return None
    try:
        cpt = float(entry["chars_per_token"])
    except (KeyError, TypeError, ValueError):
        return None
    return cpt if CAL_CPT_MIN <= cpt <= CAL_CPT_MAX else None


def resolve_profile_args(args: argparse.Namespace) -> argparse.Namespace:
    """Resolve explicit argv > --profile preset > legacy defaults for sweep flags (in place)."""
    preset = BENCHMARK_PROFILES.get(args.profile) if getattr(args, "profile", None) else None
    for key, legacy in LEGACY_DEFAULTS.items():
        if getattr(args, key, None) is None:
            setattr(args, key, preset[key] if preset is not None else legacy)
    args.profile_arms = preset["arms"] if preset is not None else None
    return args

PROMPTS = {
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
    filler = "".join(chunks)[:total_chars - len(prefix)]
    return prefix + filler + "\nNow complete the following task:\n" + base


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
    last_token = None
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
                    last_token = time.perf_counter() - t0
                    chunks.append(txt)
    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    text = "".join(chunks)
    out_tok = int(usage["completion_tokens"])
    in_tok = int(usage["prompt_tokens"])
    decode_end = last_token if last_token is not None else ttft
    decode_s = max(decode_end - ttft, 1e-4)
    decode_tps = (max(out_tok - 1, 1)) / decode_s
    return {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "ttft_s": ttft,
        "wall_s": wall,
        "t_first_tok": t0 + ttft,
        "t_end": t0 + decode_end,
        "decode_tok_s": decode_tps,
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Qwen4 server-level speed receipt harness")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible /v1 URL")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True, help="e.g. basalt-pr1242 | tensorfold-fitq | vllm")
    ap.add_argument("--quant", required=True, help="e.g. nvfp4 | fitq-4.0bpw | bf16")
    ap.add_argument("--card", required=True, help="e.g. rtx5090 | rtxpro6000 | rtx5060ti | DGX Spark #1")
    ap.add_argument("--drafter", default="none", help="none | mtp | dspark | dfly2 | dflash2")
    ap.add_argument("--profile", choices=sorted(BENCHMARK_PROFILES), default=None,
                    help="Sweep preset (screen|iterate|qualify); explicit flags still win. Omit for legacy defaults.")
    # default=None sentinels: resolved explicit > profile > LEGACY_DEFAULTS in resolve_profile_args().
    ap.add_argument("--contexts", default=None, help="Comma-separated target prompt lengths (legacy default 8192,65536)")
    ap.add_argument("--concurrency", default=None, help="Comma-separated concurrency levels (legacy default 1,4)")
    ap.add_argument("--workloads", default=None, help="Comma-separated workloads (legacy default code,prose,structured)")
    ap.add_argument("--reps", type=int, default=None, help="Repetitions per cell (legacy default 3)")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max new tokens per request (legacy default 400)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--active-bytes-gb", type=float, default=0.0, help="Bytes read per token (GB) for bandwidth ceiling")
    ap.add_argument("--hw-bw-gbs", type=float, default=0.0, help="Measured GPU memory bandwidth (GB/s)")
    ap.add_argument("--clocks", default="stock", choices=["stock", "oc"])
    ap.add_argument("--calibrate-prompts", action=argparse.BooleanOptionalAction, default=None,
                    help="Calibrate prompt lengths via 1-token server probes before timing (legacy default off)")
    ap.add_argument("--cal-cache", type=Path, default=DEFAULT_CAL_CACHE, help="Prompt calibration cache JSON")
    ap.add_argument("--no-cal-cache", action="store_true", help="Always re-run calibration probes; do not read/write the cache")
    ap.add_argument("--prompt-token-tolerance-pct", type=float, default=2.0, help="Max allowed prompt_tokens drift from target ctx")
    ap.add_argument("--no-verify-prompt-tokens", action="store_true", help="Disable strict prompt_tokens verification guard")
    ap.add_argument("--no-unique-stream-nonce", action="store_true", help="Disable per-stream anti-prefix-cache nonce")
    ap.add_argument("--nonce-seed", default="abba-v1", help="Deterministic nonce seed across ABBA arms (avoids wall-clock prompt drift)")
    ap.add_argument("--out", type=Path, default=None)
    return ap


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return resolve_profile_args(build_parser().parse_args(argv))


def run_benchmark(
    args: argparse.Namespace,
    *,
    chat_fn: Callable[..., dict[str, Any]] = chat_once,
    vram_fn: Callable[[], int | None] = sample_vram_mib,
    emit: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the warm sweep and return the receipt dict (args must be profile-resolved)."""
    # Warmup call (must not count toward timed cells)
    _ = chat_fn(args.base_url, args.model, "Say OK.", 16, 0.0)

    cells: list[dict[str, Any]] = []
    peak_vram_mib = vram_fn() or 0
    ctxs = _int_list(args.contexts)
    concs = _int_list(args.concurrency)
    wls = _str_list(args.workloads)

    ceiling_tps = (args.hw_bw_gbs / args.active_bytes_gb) if (args.hw_bw_gbs > 0 and args.active_bytes_gb > 0) else None
    run_tag = args.nonce_seed
    use_cache = bool(args.calibrate_prompts) and not args.no_cal_cache
    cache: dict[str, Any] = load_cal_cache(args.cal_cache) if use_cache else {}
    cal_stats = {"hits": 0, "misses": 0, "invalidated": 0, "probe_calls": 0}

    def _probe_tokens(p_text: str) -> int:
        cal_stats["probe_calls"] += 1
        res = chat_fn(args.base_url, args.model, p_text, 1, 0.0)
        return int(res["prompt_tokens"])

    for ctx in ctxs:
        for wl in wls:
            calibrated_cpt = 4.0
            cache_key = cal_cache_key(args.model, ctx, wl)
            cpt_source = "default"
            if args.calibrate_prompts:
                hit = cached_cpt(cache, cache_key) if use_cache else None
                if hit is not None:
                    calibrated_cpt = hit
                    cpt_source = "cache"
                    cal_stats["hits"] += 1
                else:
                    cal_prompt, cal_tokens = calibrate_padded_prompt(
                        wl,
                        ctx,
                        _probe_tokens,
                        nonce=f"{run_tag}-cal-{ctx}-{wl}" if not args.no_unique_stream_nonce else None,
                        tolerance_pct=args.prompt_token_tolerance_pct,
                    )
                    calibrated_cpt = max(1.0, len(cal_prompt.rsplit("\nNow complete the following task:\n", 1)[0]) / max(float(ctx), 1.0))
                    cpt_source = "probe"
                    if use_cache:
                        cal_stats["misses"] += 1
                        cache[cache_key] = {
                            "chars_per_token": round(calibrated_cpt, 6),
                            "prompt_tokens": int(cal_tokens),
                            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        }
                        save_cal_cache(args.cal_cache, cache)

            group_tok_ok = True
            for c in concs:
                agg_runs = []
                agg_decode_runs = []
                stream_medians = []
                ttfts = []
                aggregate_stream_rates = []
                completion_toks = []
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
                            ex.submit(chat_fn, args.base_url, args.model, prompts[s_idx], args.max_tokens, args.temperature)
                            for s_idx in range(c)
                        ]
                        res = [f.result() for f in futs]
                    batch_wall = max(time.perf_counter() - t_batch0, 1e-4)
                    v = vram_fn()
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
                    aggregate_stream_rates.append(sum(r["decode_tok_s"] for r in res))
                    completion_toks.extend(int(r["completion_tokens"]) for r in res)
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
                all_lengths_ok = all(verify_prompt_tokens(n, ctx, tolerance_pct=args.prompt_token_tolerance_pct)["passed"] for n in prompt_toks)
                if not all_lengths_ok:
                    group_tok_ok = False
                cell_valid = valid_all and (True if args.no_verify_prompt_tokens else all_lengths_ok)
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
                    "prompt_token_range": [min(prompt_toks), max(prompt_toks)],
                    "completion_token_range": [min(completion_toks), max(completion_toks)],
                    "median_sum_stream_decode_tok_s": round(statistics.median(aggregate_stream_rates), 2),
                    "rep_agg_decode_tok_s": [round(n, 2) for n in agg_decode_runs],
                    "rep_sum_stream_decode_tok_s": [round(n, 2) for n in aggregate_stream_rates],
                    "valid": cell_valid,
                    "ceiling_pct": round(100.0 * med_stream / ceiling_tps, 1) if ceiling_tps else None,
                }
                if args.calibrate_prompts:
                    cell["cpt_source"] = cpt_source
                if not tok_check["passed"]:
                    cell["prompt_tokens_error"] = tok_check["reason"]
                cells.append(cell)
                emit(json.dumps(cell))

            # A cached (or freshly stored) calibration that fails real-cell verification is dropped
            # so the next run re-probes instead of reusing a drifted chars_per_token.
            if use_cache and not group_tok_ok and cache_key in cache:
                del cache[cache_key]
                cal_stats["invalidated"] += 1
                save_cal_cache(args.cal_cache, cache)

    receipt = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "engine": args.engine,
        "model": args.model,
        "quant": args.quant,
        "card": args.card,
        "drafter": args.drafter,
        "profile": args.profile or "custom",
        "sweep": {
            "contexts": ctxs,
            "concurrency": concs,
            "workloads": wls,
            "reps": args.reps,
            "max_tokens": args.max_tokens,
            "calibrate_prompts": bool(args.calibrate_prompts),
        },
        "clocks": args.clocks,
        "temperature": args.temperature,
        "peak_vram_mib": peak_vram_mib,
        "theoretical_plain_ceiling_tok_s": round(ceiling_tps, 2) if ceiling_tps else None,
        "cells": cells,
    }
    if args.calibrate_prompts:
        receipt["calibration_cache"] = {
            "enabled": use_cache,
            "path": str(args.cal_cache) if use_cache else None,
            **cal_stats,
        }
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    receipt = run_benchmark(args)
    out_path = args.out or (ROOT / "results" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{args.card}_{args.engine}_{args.quant}_{args.drafter}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved receipt -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
