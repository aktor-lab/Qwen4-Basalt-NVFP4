#!/usr/bin/env python3
"""Warm OpenAI-compatible server benchmark harness for Qwen4 Day-0+ speed optimization.

Enforces inference-optimisation rules:
  - Warm server (warmup request before timing)
  - Fixed prompts across 4 workloads: code, prose, conv (free-form conversational Q&A), structured (NO edits)
  - PRIMARY decision metric = unweighted mean of per-workload c=1 medians over prose + code + conv,
    with hard per-workload regression guards on prose and code; structured is informational only
    (never gate on a struct-dominated token-weighted composite)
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
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- profiles / ETA

DEFAULT_WARM_CACHE_FOLLOWUP = "Summarize the three highest-impact points from your previous answer in 4 bullet points."
DEFAULT_SAMPLED_SEEDS = "101,202,303,404,505"
MIN_SAMPLED_SEEDS = 5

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
    "screen": {"arms": 1, "contexts": "8192", "concurrency": "1,8", "workloads": "code,prose", "reps": 1, "max_tokens": 128, "calibrate_prompts": True},
    "fast-iterate": {"arms": 2, "contexts": "8192", "concurrency": "1,8", "workloads": "prose,code,conv", "reps": 1, "max_tokens": 160, "calibrate_prompts": True},
    "iterate": {"arms": 3, "contexts": "8192", "concurrency": "1,8", "workloads": "code,prose,conv", "reps": 2, "max_tokens": 160, "calibrate_prompts": True},
    "qualify": {"arms": 4, "contexts": "8192", "concurrency": "1,4,8", "workloads": "code,prose,conv,structured", "reps": 3, "max_tokens": 256, "calibrate_prompts": True},
}

# Validation Bloat Diet (2026-12-05): wall-clock budget per profile (all arms). A run whose
# estimate exceeds its budget is refused unless --allow-long-run is passed.
PROFILE_MAX_EST_MINUTES: dict[str, float] = {"screen": 5.0, "fast-iterate": 10.0, "iterate": 20.0, "qualify": 45.0}
DEFAULT_MAX_EST_MINUTES = 45.0

# Owner directive (internal run): prose + code + conv are the optimization targets. The primary
# decision metric is the UNWEIGHTED mean of their per-workload medians; prose and code carry hard
# regression guards. structured is reported separately and never enters the primary metric.
PRIMARY_WORKLOADS: tuple[str, ...] = ("prose", "code", "conv")
GUARDED_WORKLOADS: tuple[str, ...] = ("prose", "code")
DEFAULT_REGRESSION_GUARD_PCT = 1.0
PRIMARY_METRIC_KEY = "median_stream_tok_s"
PRIMARY_METRIC_CONCURRENCY = 1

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


def parse_sampled_seeds(value: Sequence[int] | str) -> list[int]:
    """Parse and validate >=5 distinct integer seeds for sampled speculative runs."""
    try:
        seeds = _int_list(value)
    except ValueError as exc:
        raise ValueError(f"Invalid --sampled-seeds {value!r}: expected comma-separated integers") from exc
    if len(seeds) < MIN_SAMPLED_SEEDS:
        raise ValueError(f"--sampled-seeds requires at least {MIN_SAMPLED_SEEDS} seeds (got {len(seeds)})")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"--sampled-seeds entries must be distinct (got {seeds})")
    return seeds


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


def check_wall_time_budget(
    est_result: dict[str, Any],
    max_est_minutes: float | None = None,
    allow_long_run: bool = False,
) -> dict[str, Any]:
    """Compare an estimate_duration_s() result against a wall-clock budget (minutes).

    Budget precedence: explicit max_est_minutes > PROFILE_MAX_EST_MINUTES[profile] > 45.0.
    status is "ok", "over_budget_allowed" (allow_long_run) or "over_budget_refused".
    """
    if max_est_minutes is None:
        max_est_minutes = PROFILE_MAX_EST_MINUTES.get(str(est_result.get("profile")), DEFAULT_MAX_EST_MINUTES)
    budget = float(max_est_minutes)
    if not budget > 0.0:
        raise ValueError(f"max_est_minutes must be > 0 (got {max_est_minutes!r})")
    est_min = round(float(est_result["estimated_s"]) / 60.0, 2)
    within = est_min <= budget
    status = "ok" if within else ("over_budget_allowed" if allow_long_run else "over_budget_refused")
    return {
        "est_total_minutes": est_min,
        "max_est_minutes": budget,
        "within_budget": within,
        "allow_long_run": bool(allow_long_run),
        "status": status,
        "refuse": status == "over_budget_refused",
    }


def estimate_for_args(args: argparse.Namespace) -> dict[str, Any] | None:
    """estimate_duration_s() for profile-resolved CLI args, or None when --gpu is not given."""
    gpu = getattr(args, "gpu", None)
    if not gpu:
        return None
    track = getattr(args, "track", None) or (
        "tensorfold-fitq" if str(getattr(args, "engine", "")).lower().startswith("tensorfold") else "basalt"
    )
    profile = getattr(args, "profile", None)
    arms = getattr(args, "arms", None) or getattr(args, "profile_arms", None) or 1
    est = estimate_duration_s(
        gpu,
        profile=profile or "qualify",
        track=track,
        arms=arms,
        contexts=args.contexts,
        concurrency=args.concurrency,
        workloads=args.workloads,
        reps=args.reps,
        max_tokens=args.max_tokens,
    )
    if not profile:
        est["profile"] = "custom"
    return est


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

    max_est = getattr(args, "max_est_minutes", None)
    if max_est is not None and not float(max_est) > 0.0:
        raise ValueError("--max-est-minutes must be > 0")
    arms = getattr(args, "arms", None)
    if arms is not None and int(arms) < 1:
        raise ValueError("--arms must be >= 1")

    measure_warm = bool(getattr(args, "measure_warm_cache_ttft", False))
    measure_sampled = bool(getattr(args, "measure_sampled_spec", False))
    info_only = bool(getattr(args, "informational_only", False))

    if info_only and not (measure_warm or measure_sampled):
        raise ValueError("--informational-only requires --measure-warm-cache-ttft and/or --measure-sampled-spec")

    if measure_warm:
        if int(getattr(args, "warm_cache_reps", 3)) < 1:
            raise ValueError("--warm-cache-reps must be >= 1")
        if int(getattr(args, "warm_cache_turn1_max_tokens", 32)) < 1:
            raise ValueError("--warm-cache-turn1-max-tokens must be >= 1")
        if int(getattr(args, "warm_cache_followup_max_tokens", 32)) < 1:
            raise ValueError("--warm-cache-followup-max-tokens must be >= 1")
        raw_ctxs = getattr(args, "warm_cache_contexts", None)
        if raw_ctxs is not None:
            warm_ctxs = _int_list(raw_ctxs)
            if not warm_ctxs or any(c <= 0 for c in warm_ctxs):
                raise ValueError("--warm-cache-contexts must be non-empty positive integers")
        warm_wl = getattr(args, "warm_cache_workload", None)
        if warm_wl is not None and warm_wl not in PROMPTS:
            raise ValueError(f"Unknown --warm-cache-workload {warm_wl!r}; expected one of {sorted(PROMPTS)}")

    if measure_sampled:
        parse_sampled_seeds(getattr(args, "sampled_seeds", DEFAULT_SAMPLED_SEEDS))
        top_p = float(getattr(args, "sampled_top_p", 0.95))
        top_k = int(getattr(args, "sampled_top_k", 20))
        temp = float(getattr(args, "sampled_temperature", 1.0))
        if not (0.0 < top_p <= 1.0):
            raise ValueError(f"--sampled-top-p must be in (0, 1] (got {top_p})")
        if top_k < 0:
            raise ValueError(f"--sampled-top-k must be >= 0 (got {top_k})")
        if temp < 0.0:
            raise ValueError(f"--sampled-temperature must be >= 0.0 (got {temp})")
        s_ctx = getattr(args, "sampled_ctx", None)
        if s_ctx is not None and int(s_ctx) <= 0:
            raise ValueError("--sampled-ctx must be > 0")
        s_max = getattr(args, "sampled_max_tokens", None)
        if s_max is not None and int(s_max) <= 0:
            raise ValueError("--sampled-max-tokens must be > 0")
        s_wls = getattr(args, "sampled_workloads", None)
        if s_wls is not None:
            wls_list = _str_list(s_wls)
            bad = [w for w in wls_list if w not in PROMPTS]
            if not wls_list or bad:
                raise ValueError(f"Invalid --sampled-workloads {s_wls!r}; expected subset of {sorted(PROMPTS)}")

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
    "conv": (
        "We're chatting about my home lab. Earlier you said a used workstation GPU is fine for local LLMs. "
        "Follow-up question: why does the chatbot answer slower when I paste a long document, "
        "and would buying more RAM help? Answer conversationally in plain paragraphs, like you're "
        "explaining it to a curious friend over coffee, then suggest two practical things I could try tonight."
    ),
    "structured": (
        "Emit ONLY valid JSON (no markdown fences) describing a 12-stage CUDA inference optimization pipeline with keys: "
        "stages (array of {id, kernel, bottleneck, target_sm, expected_speedup_pct, parity_gate}), memory_budget_gib, and risks."
    ),
}

def workload_medians(
    cells: Sequence[dict[str, Any]],
    *,
    concurrency: int = PRIMARY_METRIC_CONCURRENCY,
    metric: str = PRIMARY_METRIC_KEY,
    valid_only: bool = True,
) -> dict[str, float]:
    """Per-workload median of ``metric`` over matching cells (all contexts at one concurrency)."""
    by_wl: dict[str, list[float]] = {}
    for cell in cells:
        if int(cell.get("concurrency", -1)) != concurrency:
            continue
        if valid_only and not cell.get("valid", True):
            continue
        val = cell.get(metric)
        if val is None:
            continue
        by_wl.setdefault(str(cell["workload"]), []).append(float(val))
    return {wl: round(statistics.median(vals), 2) for wl, vals in by_wl.items() if vals}


def primary_metric(medians: dict[str, float | None]) -> dict[str, Any]:
    """Unweighted mean of prose/code/conv medians; never token-weighted, never includes structured."""
    present = [wl for wl in PRIMARY_WORKLOADS if medians.get(wl) is not None]
    missing = [wl for wl in PRIMARY_WORKLOADS if medians.get(wl) is None]
    mean = round(sum(float(medians[wl]) for wl in present) / len(present), 2) if present else None  # type: ignore[arg-type]
    return {"workloads": list(PRIMARY_WORKLOADS), "present": present, "missing": missing,
            "complete": not missing, "mean_tok_s": mean}


def summarize_workloads(cells: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per-workload medians at every measured concurrency plus the primary prose+code+conv metric."""
    concs = sorted({int(c["concurrency"]) for c in cells})
    per_wl: dict[str, dict[str, Any]] = {}
    for c in concs:
        stream = workload_medians(cells, concurrency=c, metric="median_stream_tok_s")
        agg = workload_medians(cells, concurrency=c, metric="median_agg_decode_tok_s")
        for wl in sorted(set(stream) | set(agg)):
            entry = per_wl.setdefault(wl, {"stream_tok_s": {}, "agg_decode_tok_s": {}})
            if wl in stream:
                entry["stream_tok_s"][f"c{c}"] = stream[wl]
            if wl in agg:
                entry["agg_decode_tok_s"][f"c{c}"] = agg[wl]
    primary_meds = workload_medians(cells)
    return {
        "metric": f"{PRIMARY_METRIC_KEY}@c{PRIMARY_METRIC_CONCURRENCY}",
        "per_workload": per_wl,
        "primary_medians": {wl: primary_meds.get(wl) for wl in PRIMARY_WORKLOADS},
        "primary": primary_metric(primary_meds),
        "informational_medians": {wl: v for wl, v in primary_meds.items() if wl not in PRIMARY_WORKLOADS},
    }


def primary_decision(
    baseline: dict[str, float | None],
    candidate: dict[str, float | None],
    *,
    guard_pct: float = DEFAULT_REGRESSION_GUARD_PCT,
    guarded: Sequence[str] = GUARDED_WORKLOADS,
) -> dict[str, Any]:
    """KEEP/REJECT on per-workload medians: prose/code must not regress > guard_pct, and the
    unweighted prose+code+conv mean must improve. structured deltas are reported, never gated."""
    deltas: dict[str, dict[str, float]] = {}
    for wl in sorted(set(baseline) & set(candidate)):
        b, c = baseline.get(wl), candidate.get(wl)
        if b is None or c is None or float(b) <= 0:
            continue
        deltas[wl] = {"baseline": float(b), "candidate": float(c), "delta_tok_s": round(float(c) - float(b), 2),
                      "delta_pct": round(100.0 * (float(c) - float(b)) / float(b), 2)}
    pb, pc = primary_metric(baseline), primary_metric(candidate)
    out: dict[str, Any] = {"guard_pct": guard_pct, "guarded": list(guarded), "per_workload_delta": deltas,
                           "baseline_primary_tok_s": pb["mean_tok_s"], "candidate_primary_tok_s": pc["mean_tok_s"]}
    missing = sorted(set(pb["missing"]) | set(pc["missing"]))
    if missing:
        out.update(verdict="INCOMPLETE", reasons=[f"missing primary workload(s): {','.join(missing)}"])
        return out
    out["primary_delta_pct"] = round(100.0 * (pc["mean_tok_s"] - pb["mean_tok_s"]) / pb["mean_tok_s"], 2)
    reasons = [f"{wl} regressed {deltas[wl]['delta_pct']}% (guard -{guard_pct}%)"
               for wl in guarded if wl in deltas and deltas[wl]["delta_pct"] < -guard_pct]
    if "conv" in deltas and deltas["conv"]["delta_pct"] < -guard_pct:
        out["warnings"] = [f"conv regressed {deltas['conv']['delta_pct']}%"]
    if out["primary_delta_pct"] <= 0:
        reasons.append(f"primary prose+code+conv mean did not improve ({out['primary_delta_pct']}%)")
    out.update(verdict="REJECT" if reasons else "KEEP", reasons=reasons)
    return out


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


def _lookup_num(mapping: Any, keys: Sequence[str], *, as_int: bool = False) -> int | float | None:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        val = mapping.get(key)
        if val is None or isinstance(val, bool):
            continue
        try:
            return int(val) if as_int else float(val)
        except (TypeError, ValueError):
            continue
    return None


def extract_cached_tokens(
    usage: dict[str, Any] | None,
    timings: dict[str, Any] | None,
) -> int | None:
    """Extract cached prompt tokens from OpenAI usage details or engine timings (preserving 0 vs None)."""
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        val = _lookup_num(details, ("cached_tokens",), as_int=True)
        if val is not None:
            return int(val)
        val = _lookup_num(usage, ("cached_tokens",), as_int=True)
        if val is not None:
            return int(val)
    val = _lookup_num(timings, ("cache_n", "cached_tokens"), as_int=True)
    if val is not None:
        return int(val)
    return None


def extract_spec_telemetry(
    usage: dict[str, Any] | None,
    timings: dict[str, Any] | None,
    completion_tokens: int,
) -> dict[str, Any]:
    """Compute speculative decoding counts, accepted draft length dl, and acceptance rate."""
    draft_n = _lookup_num(timings, ("draft_n", "drafts_offered", "offered_draft_tokens", "num_draft_tokens"), as_int=True)
    if draft_n is None:
        draft_n = _lookup_num(usage, ("draft_n", "drafts_offered", "offered_draft_tokens", "num_draft_tokens"), as_int=True)
    draft_n_accepted = _lookup_num(
        timings, ("draft_n_accepted", "drafts_accepted", "accepted_draft_tokens", "num_accepted_tokens"), as_int=True,
    )
    if draft_n_accepted is None:
        draft_n_accepted = _lookup_num(
            usage, ("draft_n_accepted", "drafts_accepted", "accepted_draft_tokens", "num_accepted_tokens"), as_int=True,
        )
    direct_dl = _lookup_num(
        timings, ("dl", "draft_len", "tokens_per_pass", "mean_accepted_length", "avg_tokens_per_step"), as_int=False,
    )
    if direct_dl is None:
        direct_dl = _lookup_num(
            usage, ("dl", "draft_len", "tokens_per_pass", "mean_accepted_length", "avg_tokens_per_step"), as_int=False,
        )
    direct_acc = _lookup_num(timings, ("acceptance_rate", "draft_acceptance_rate"), as_int=False)
    if direct_acc is None:
        direct_acc = _lookup_num(usage, ("acceptance_rate", "draft_acceptance_rate"), as_int=False)

    pred_n = _lookup_num(timings, ("predicted_n",), as_int=True)
    tok_n = int(pred_n) if (pred_n is not None and pred_n > 0) else int(completion_tokens)

    if draft_n is not None and draft_n > 0 and draft_n_accepted is not None and tok_n > 0:
        verify_passes: int | None = max(tok_n - int(draft_n_accepted), 1)
        dl: float | None = round(float(tok_n) / float(verify_passes), 4)
        acceptance_rate: float | None = round(float(draft_n_accepted) / float(draft_n), 4)
    elif direct_dl is not None:
        dl = round(float(direct_dl), 4)
        verify_passes = None
        acceptance_rate = round(float(direct_acc), 4) if direct_acc is not None else None
    elif draft_n is None and draft_n_accepted is not None and draft_n_accepted > 0 and tok_n > 0:
        verify_passes = max(tok_n - int(draft_n_accepted), 1)
        dl = round(float(tok_n) / float(verify_passes), 4)
        acceptance_rate = round(float(direct_acc), 4) if direct_acc is not None else None
    else:
        verify_passes = None
        dl = None
        acceptance_rate = None

    return {
        "draft_n": int(draft_n) if draft_n is not None else None,
        "draft_n_accepted": int(draft_n_accepted) if draft_n_accepted is not None else None,
        "verify_passes": verify_passes,
        "dl": dl,
        "acceptance_rate": acceptance_rate,
    }


def chat_once(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float = 300.0,
    *,
    messages: list[dict[str, str]] | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    req_body: dict[str, Any] = {
        "model": model,
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        req_body["top_p"] = top_p
    if top_k is not None:
        req_body["top_k"] = top_k
    if seed is not None:
        req_body["seed"] = seed
    payload = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    content_chunks = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            if isinstance(obj.get("timings"), dict) and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or ""
                txt = content or delta.get("reasoning_content") or ""
                if txt and ttft is None:
                    ttft = time.perf_counter() - t0
                if txt:
                    chunks.append(txt)
                if content:
                    content_chunks.append(content)
    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    text = "".join(chunks)
    assistant_text = "".join(content_chunks) or text
    out_tok = int(usage.get("completion_tokens") or max(1, len(text) // 4))
    in_tok = int(usage.get("prompt_tokens") or 0)
    decode_s = max(wall - ttft, 1e-4)
    decode_tps = (max(out_tok - 1, 1)) / decode_s
    prefill_tps = (in_tok / ttft) if (in_tok and ttft > 0) else 0.0
    cached_tokens = extract_cached_tokens(usage, timings)
    spec = extract_spec_telemetry(usage, timings, out_tok)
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
        "text": assistant_text,
        "cached_tokens": cached_tokens,
        "draft_n": spec["draft_n"],
        "draft_n_accepted": spec["draft_n_accepted"],
        "verify_passes": spec["verify_passes"],
        "dl": spec["dl"],
        "acceptance_rate": spec["acceptance_rate"],
        "timings": timings or None,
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
                    help="Sweep preset (screen|fast-iterate|iterate|qualify); explicit flags still win. Omit for legacy defaults.")
    ap.add_argument("--gpu", default=None, choices=sorted(GPU_PERF_PROFILES),
                    help="Fleet GPU id; enables the ETA estimate and wall-time budget guard")
    ap.add_argument("--track", default=None, help="basalt | tensorfold-fitq (default: derived from --engine)")
    ap.add_argument("--arms", type=int, default=None,
                    help="Arms in the full A/B run this receipt belongs to (ETA only; default: profile arms or 1)")
    ap.add_argument("--max-est-minutes", type=float, default=None,
                    help="Wall-time budget in minutes (default: profile budget, or 45.0 without --profile)")
    ap.add_argument("--allow-long-run", action="store_true",
                    help="Run even when the --gpu estimate exceeds --max-est-minutes")
    ap.add_argument("--dry-run", action="store_true", help="Print the resolved sweep, ETA and budget status, then exit")
    # default=None sentinels: resolved explicit > profile > LEGACY_DEFAULTS in resolve_profile_args().
    ap.add_argument("--contexts", default=None, help="Comma-separated target prompt lengths (legacy default 8192,65536)")
    ap.add_argument("--concurrency", default=None, help="Comma-separated concurrency levels (legacy default 1,4)")
    ap.add_argument("--workloads", default=None, help="Comma-separated workloads (legacy default code,prose,structured)")
    ap.add_argument("--reps", type=int, default=None, help="Repetitions per cell (legacy default 3)")
    ap.add_argument("--max-tokens", type=int, default=None, help="Max new tokens per request (legacy default 400; qualify 256, iterate 160)")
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
    ap.add_argument("--measure-warm-cache-ttft", action="store_true",
                    help="Opt-in non-gate informational probe: measure follow-up turn TTFT with prompt cache enabled (cold ABBA cells remain unchanged)")
    ap.add_argument("--warm-cache-base-url", default=None,
                    help="Optional separate prompt-cache-enabled /v1 URL for --measure-warm-cache-ttft (defaults to --base-url)")
    ap.add_argument("--warm-cache-contexts", default=None,
                    help="Comma-separated prompt lengths for --measure-warm-cache-ttft, e.g. 32768,49152 (defaults to first --contexts entry)")
    ap.add_argument("--warm-cache-workload", default=None,
                    help="Workload for --measure-warm-cache-ttft (defaults to first --workloads entry)")
    ap.add_argument("--warm-cache-reps", type=int, default=3, help="Cold+warm follow-up pairs per context (default 3)")
    ap.add_argument("--warm-cache-turn1-max-tokens", type=int, default=32, help="Max tokens for cold Turn 1 before follow-up turn (default 32)")
    ap.add_argument("--warm-cache-followup-max-tokens", type=int, default=32, help="Max tokens for warm follow-up Turn 2 (default 32)")
    ap.add_argument("--warm-cache-followup", default=DEFAULT_WARM_CACHE_FOLLOWUP, help="Follow-up user message sent on Turn 2")
    ap.add_argument("--measure-sampled-spec", action="store_true",
                    help="Opt-in non-gate informational sweep: >=5 seeds at model-card sampling recording tok/s and accepted draft length dl (cold T=0 ABBA cells remain unchanged)")
    ap.add_argument("--sampled-seeds", default=DEFAULT_SAMPLED_SEEDS,
                    help="Comma-separated distinct integer seeds for --measure-sampled-spec (>=5 required; default 101,202,303,404,505)")
    ap.add_argument("--sampled-temperature", type=float, default=1.0, help="Sampling temperature for --measure-sampled-spec (default 1.0)")
    ap.add_argument("--sampled-top-p", type=float, default=0.95, help="Sampling top_p for --measure-sampled-spec (default 0.95)")
    ap.add_argument("--sampled-top-k", type=int, default=20, help="Sampling top_k for --measure-sampled-spec (default 20)")
    ap.add_argument("--sampled-ctx", type=int, default=None, help="Context length for --measure-sampled-spec (defaults to first --contexts entry)")
    ap.add_argument("--sampled-workloads", default=None, help="Comma-separated workloads for --measure-sampled-spec (defaults to --workloads)")
    ap.add_argument("--sampled-max-tokens", type=int, default=None, help="Max new tokens per seed for --measure-sampled-spec (defaults to --max-tokens)")
    ap.add_argument("--informational-only", action="store_true",
                    help="Skip the cold ABBA cells sweep and run only enabled --measure-* informational probes")
    ap.add_argument("--baseline-receipt", type=Path, default=None,
                    help="Prior receipt to compare against: adds a KEEP/REJECT 'decision' gated on per-workload prose/code/conv medians")
    ap.add_argument("--regression-guard-pct", type=float, default=DEFAULT_REGRESSION_GUARD_PCT,
                    help="Max allowed per-workload regression on prose/code before REJECT (default 1.0%%)")
    ap.add_argument("--out", type=Path, default=None)
    return ap


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = build_parser()
    args = ap.parse_args(argv)
    try:
        return resolve_profile_args(args)
    except ValueError as exc:
        ap.error(str(exc))


def _resolve_telemetry(res: dict[str, Any]) -> tuple[int | None, dict[str, Any]]:
    """Resolve cached_tokens and speculative telemetry from chat_once or simplified mock dicts."""
    cached = res.get("cached_tokens")
    if cached is None:
        cached = extract_cached_tokens(res.get("usage"), res.get("timings"))
    else:
        cached = int(cached)

    timings_aug = dict(res.get("timings") or {})
    for key in ("draft_n", "draft_n_accepted", "dl", "acceptance_rate"):
        if res.get(key) is not None and key not in timings_aug:
            timings_aug[key] = res[key]
    spec = extract_spec_telemetry(res.get("usage"), timings_aug or None, int(res.get("completion_tokens") or 0))
    if res.get("verify_passes") is not None:
        spec["verify_passes"] = int(res["verify_passes"])
    if res.get("dl") is not None:
        spec["dl"] = round(float(res["dl"]), 4)
    if res.get("acceptance_rate") is not None:
        spec["acceptance_rate"] = round(float(res["acceptance_rate"]), 4)
    return cached, spec


def _summary_stats(vals: Sequence[float | None], *, digits: int = 3) -> tuple[float | None, float | None, float | None]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return (None, None, None)
    mean_v = round(statistics.mean(clean), digits)
    med_v = round(statistics.median(clean), digits)
    stdev_v = round(statistics.stdev(clean), digits) if len(clean) >= 2 else 0.0
    return (mean_v, med_v, stdev_v)


def measure_warm_cache_ttft(
    args: argparse.Namespace,
    *,
    chat_fn: Callable[..., dict[str, Any]],
    resolve_cpt: Callable[[int, str, str], tuple[float, str]],
    emit: Callable[[str], None],
    warmed_urls: set[str],
) -> dict[str, Any]:
    """Measure non-gate informational cold-vs-warm follow-up turn TTFT with prompt cache enabled."""
    warm_url = (getattr(args, "warm_cache_base_url", None) or "").strip() or args.base_url
    if warm_url not in warmed_urls:
        _ = chat_fn(warm_url, args.model, "Say OK.", 16, 0.0)
        warmed_urls.add(warm_url)

    ctxs = _int_list(args.contexts)
    wls = _str_list(args.workloads)
    raw_warm_ctxs = getattr(args, "warm_cache_contexts", None)
    warm_ctxs = _int_list(raw_warm_ctxs) if raw_warm_ctxs is not None else [ctxs[0]]
    warm_wl = getattr(args, "warm_cache_workload", None) or wls[0]
    if warm_wl not in PROMPTS:
        raise ValueError(f"Unknown --warm-cache-workload {warm_wl!r}; expected one of {sorted(PROMPTS)}")

    reps = int(getattr(args, "warm_cache_reps", 3))
    turn1_max = int(getattr(args, "warm_cache_turn1_max_tokens", 32))
    followup_max = int(getattr(args, "warm_cache_followup_max_tokens", 32))
    followup_prompt = getattr(args, "warm_cache_followup", DEFAULT_WARM_CACHE_FOLLOWUP)
    run_tag = getattr(args, "nonce_seed", "abba-v1")

    warm_cells: list[dict[str, Any]] = []
    warnings: list[str] = []
    for ctx in warm_ctxs:
        cpt, _src = resolve_cpt(ctx, warm_wl, warm_url)
        runs: list[dict[str, Any]] = []
        for rep_idx in range(reps):
            # Unique Turn-1 nonce per rep ensures Turn 1 stays cold while Turn 2 shares its exact prefix.
            nonce = f"{run_tag}-warm-{ctx}-{warm_wl}-r{rep_idx}"
            base_prompt = make_padded_prompt(warm_wl, ctx, nonce=nonce, chars_per_token=cpt)
            r1 = chat_fn(
                warm_url,
                args.model,
                base_prompt,
                turn1_max,
                0.0,
                messages=[{"role": "user", "content": base_prompt}],
            )
            assistant_reply = (r1.get("text") or r1.get("text_head") or "Acknowledged.").strip() or "Acknowledged."
            messages_t2 = [
                {"role": "user", "content": base_prompt},
                {"role": "assistant", "content": assistant_reply},
                {"role": "user", "content": followup_prompt},
            ]
            r2 = chat_fn(
                warm_url,
                args.model,
                followup_prompt,
                followup_max,
                0.0,
                messages=messages_t2,
            )
            cold_cached_tokens, _ = _resolve_telemetry(r1)
            warm_cached_tokens, _ = _resolve_telemetry(r2)
            cold_prompt_tokens = int(r1["prompt_tokens"])
            warm_prompt_tokens = int(r2["prompt_tokens"])
            cold_ttft_s = float(r1["ttft_s"])
            warm_ttft_s = float(r2["ttft_s"])
            cache_hit_ratio = (
                round(warm_cached_tokens / float(warm_prompt_tokens), 4)
                if (warm_cached_tokens is not None and warm_prompt_tokens > 0)
                else None
            )
            cache_hit_detected = bool(warm_cached_tokens is not None and warm_cached_tokens > 0)
            rep_valid = bool(
                r1.get("non_empty", True)
                and r2.get("non_empty", True)
                and warm_prompt_tokens >= cold_prompt_tokens > 0
            )
            runs.append({
                "rep": rep_idx,
                "cold_prompt_tokens": cold_prompt_tokens,
                "cold_cached_tokens": cold_cached_tokens,
                "warm_prompt_tokens": warm_prompt_tokens,
                "warm_cached_tokens": warm_cached_tokens,
                "cache_hit_ratio": cache_hit_ratio,
                "cache_hit_detected": cache_hit_detected,
                "cold_ttft_s": round(cold_ttft_s, 4),
                "warm_ttft_s": round(warm_ttft_s, 4),
                "ttft_speedup_x": round(cold_ttft_s / max(warm_ttft_s, 1e-6), 2),
                "valid": rep_valid,
            })

        med_cold_ttft = statistics.median(r["cold_ttft_s"] for r in runs)
        med_warm_ttft = statistics.median(r["warm_ttft_s"] for r in runs)
        cached_vals = [r["warm_cached_tokens"] for r in runs if r["warm_cached_tokens"] is not None]
        ratio_vals = [r["cache_hit_ratio"] for r in runs if r["cache_hit_ratio"] is not None]
        ctx_cache_hit = any(r["cache_hit_detected"] for r in runs)

        cell_warning: str | None = None
        if not cached_vals:
            cell_warning = "Server did not report cached_tokens telemetry; verify prompt cache status on the warm-cache endpoint."
        elif all(v == 0 for v in cached_vals):
            cell_warning = "Server reported 0 cached_tokens on follow-up turn; verify prompt cache is enabled (not --prompt-cache 0) on the warm-cache endpoint."
        if cell_warning and cell_warning not in warnings:
            warnings.append(cell_warning)

        cell = {
            "ctx": ctx,
            "workload": warm_wl,
            "reps": reps,
            "median_cold_prompt_tokens": int(round(statistics.median(r["cold_prompt_tokens"] for r in runs))),
            "median_warm_prompt_tokens": int(round(statistics.median(r["warm_prompt_tokens"] for r in runs))),
            "median_warm_cached_tokens": int(round(statistics.median(cached_vals))) if cached_vals else None,
            "median_cache_hit_ratio": round(float(statistics.median(ratio_vals)), 4) if ratio_vals else None,
            "median_cold_ttft_s": round(med_cold_ttft, 4),
            "mean_cold_ttft_s": round(statistics.mean(r["cold_ttft_s"] for r in runs), 4),
            "median_warm_ttft_s": round(med_warm_ttft, 4),
            "mean_warm_ttft_s": round(statistics.mean(r["warm_ttft_s"] for r in runs), 4),
            "ttft_speedup_x": round(med_cold_ttft / max(med_warm_ttft, 1e-6), 2),
            "cache_hit_detected": ctx_cache_hit,
            "valid": all(r["valid"] for r in runs),
            "warning": cell_warning,
            "runs": runs,
        }
        warm_cells.append(cell)
        emit(json.dumps({"informational": "warm_cache_ttft", **{k: v for k, v in cell.items() if k != "runs"}}))

    return {
        "non_gate": True,
        "kind": "warm_cache_ttft",
        "base_url": warm_url,
        "separate_endpoint": warm_url != args.base_url,
        "workload": warm_wl,
        "contexts": warm_ctxs,
        "reps": reps,
        "turn1_max_tokens": turn1_max,
        "followup_max_tokens": followup_max,
        "followup_prompt": followup_prompt,
        "temperature": 0.0,
        "cache_hit_detected": any(c["cache_hit_detected"] for c in warm_cells),
        "warnings": warnings,
        "cells": warm_cells,
    }


def measure_sampled_spec(
    args: argparse.Namespace,
    *,
    chat_fn: Callable[..., dict[str, Any]],
    resolve_cpt: Callable[[int, str, str], tuple[float, str]],
    emit: Callable[[str], None],
) -> dict[str, Any]:
    """Measure non-gate informational sampled speculative decoding over >=5 seeds."""
    seeds = parse_sampled_seeds(getattr(args, "sampled_seeds", DEFAULT_SAMPLED_SEEDS))
    ctxs = _int_list(args.contexts)
    sampled_ctx = int(args.sampled_ctx) if getattr(args, "sampled_ctx", None) is not None else ctxs[0]
    raw_wls = getattr(args, "sampled_workloads", None)
    sampled_wls = _str_list(raw_wls) if raw_wls is not None else _str_list(args.workloads)
    sampled_max_tokens = int(args.sampled_max_tokens) if getattr(args, "sampled_max_tokens", None) is not None else int(args.max_tokens)
    sampled_temp = float(getattr(args, "sampled_temperature", 1.0))
    sampled_top_p = float(getattr(args, "sampled_top_p", 0.95))
    sampled_top_k = int(getattr(args, "sampled_top_k", 20))
    run_tag = getattr(args, "nonce_seed", "abba-v1")
    no_nonce = bool(getattr(args, "no_unique_stream_nonce", False))

    sampled_cells: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    for wl in sampled_wls:
        cpt, _src = resolve_cpt(sampled_ctx, wl, args.base_url)
        runs: list[dict[str, Any]] = []
        for seed in seeds:
            nonce = None if no_nonce else f"{run_tag}-sampled-{sampled_ctx}-{wl}-seed{seed}"
            prompt = make_padded_prompt(wl, sampled_ctx, nonce=nonce, chars_per_token=cpt)
            res = chat_fn(
                args.base_url,
                args.model,
                prompt,
                sampled_max_tokens,
                sampled_temp,
                top_p=sampled_top_p,
                top_k=sampled_top_k,
                seed=seed,
            )
            _, spec = _resolve_telemetry(res)
            run = {
                "seed": seed,
                "prompt_tokens": int(res["prompt_tokens"]),
                "completion_tokens": int(res["completion_tokens"]),
                "decode_tok_s": round(float(res["decode_tok_s"]), 2),
                "ttft_s": round(float(res["ttft_s"]), 3),
                "prefill_tok_s": round(float(res["prefill_tok_s"]), 1),
                "draft_n": spec["draft_n"],
                "draft_n_accepted": spec["draft_n_accepted"],
                "verify_passes": spec["verify_passes"],
                "dl": spec["dl"],
                "acceptance_rate": spec["acceptance_rate"],
                "non_empty": bool(res.get("non_empty", True)),
            }
            runs.append(run)
            all_runs.append(run)

        mean_tps, med_tps, stdev_tps = _summary_stats([r["decode_tok_s"] for r in runs], digits=2)
        mean_dl, med_dl, stdev_dl = _summary_stats([r["dl"] for r in runs], digits=4)
        mean_acc, med_acc, _ = _summary_stats([r["acceptance_rate"] for r in runs], digits=4)
        mean_ttft, med_ttft, _ = _summary_stats([r["ttft_s"] for r in runs], digits=3)
        cell = {
            "ctx": sampled_ctx,
            "workload": wl,
            "num_seeds": len(seeds),
            "seeds": seeds,
            "median_prompt_tokens": int(round(statistics.median(r["prompt_tokens"] for r in runs))),
            "mean_decode_tok_s": mean_tps,
            "median_decode_tok_s": med_tps,
            "stdev_decode_tok_s": stdev_tps,
            "mean_dl": mean_dl,
            "median_dl": med_dl,
            "stdev_dl": stdev_dl,
            "mean_acceptance_rate": mean_acc,
            "median_acceptance_rate": med_acc,
            "mean_ttft_s": mean_ttft,
            "median_ttft_s": med_ttft,
            "dl_reported_seeds": sum(1 for r in runs if r["dl"] is not None),
            "valid": all(r["non_empty"] for r in runs),
            "runs": runs,
        }
        sampled_cells.append(cell)
        emit(json.dumps({"informational": "sampled_spec", **{k: v for k, v in cell.items() if k != "runs"}}))

    ov_mean_tps, ov_med_tps, ov_stdev_tps = _summary_stats([r["decode_tok_s"] for r in all_runs], digits=2)
    ov_mean_dl, ov_med_dl, ov_stdev_dl = _summary_stats([r["dl"] for r in all_runs], digits=4)
    ov_mean_acc, ov_med_acc, _ = _summary_stats([r["acceptance_rate"] for r in all_runs], digits=4)
    dl_telemetry_available = any(r["dl"] is not None for r in all_runs)
    warnings: list[str] = []
    if not dl_telemetry_available:
        warnings.append("Server did not report speculative draft telemetry (timings.draft_n / draft_n_accepted); dl is null.")

    overall = {
        "num_runs": len(all_runs),
        "mean_decode_tok_s": ov_mean_tps,
        "median_decode_tok_s": ov_med_tps,
        "stdev_decode_tok_s": ov_stdev_tps,
        "mean_dl": ov_mean_dl,
        "median_dl": ov_med_dl,
        "stdev_dl": ov_stdev_dl,
        "mean_acceptance_rate": ov_mean_acc,
        "median_acceptance_rate": ov_med_acc,
        "valid": all(r["non_empty"] for r in all_runs),
    }

    return {
        "non_gate": True,
        "kind": "sampled_spec",
        "base_url": args.base_url,
        "ctx": sampled_ctx,
        "workloads": sampled_wls,
        "max_tokens": sampled_max_tokens,
        "sampling": {
            "temperature": sampled_temp,
            "top_p": sampled_top_p,
            "top_k": sampled_top_k,
        },
        "seeds": seeds,
        "num_seeds": len(seeds),
        "dl_formula": "completion_tokens / max(completion_tokens - draft_n_accepted, 1)",
        "dl_telemetry_available": dl_telemetry_available,
        "warnings": warnings,
        "overall": overall,
        "cells": sampled_cells,
    }


def run_benchmark(
    args: argparse.Namespace,
    *,
    chat_fn: Callable[..., dict[str, Any]] = chat_once,
    vram_fn: Callable[[], int | None] = sample_vram_mib,
    emit: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the warm sweep and return the receipt dict (args must be profile-resolved)."""
    measure_warm = bool(getattr(args, "measure_warm_cache_ttft", False))
    measure_sampled = bool(getattr(args, "measure_sampled_spec", False))
    info_only = bool(getattr(args, "informational_only", False))
    warm_url = (getattr(args, "warm_cache_base_url", None) or "").strip() or args.base_url
    warmed_urls: set[str] = set()

    # Warmup call (must not count toward timed cells)
    if not info_only or measure_sampled or (measure_warm and warm_url == args.base_url):
        _ = chat_fn(args.base_url, args.model, "Say OK.", 16, 0.0)
        warmed_urls.add(args.base_url)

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
    resolved_cpts: dict[tuple[str, int, str], tuple[float, str]] = {}

    def _resolve_cpt(ctx: int, wl: str, target_url: str) -> tuple[float, str]:
        cached_pair = resolved_cpts.get((target_url, ctx, wl))
        if cached_pair is not None:
            return cached_pair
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
                def _probe_tokens_for(p_text: str) -> int:
                    cal_stats["probe_calls"] += 1
                    res = chat_fn(target_url, args.model, p_text, 1, 0.0)
                    return int(res["prompt_tokens"])

                cal_prompt, cal_tokens = calibrate_padded_prompt(
                    wl,
                    ctx,
                    _probe_tokens_for,
                    nonce=f"{run_tag}-cal-{ctx}-{wl}" if not args.no_unique_stream_nonce else None,
                    tolerance_pct=args.prompt_token_tolerance_pct,
                )
                calibrated_cpt = max(1.0, len(cal_prompt) / max(float(ctx), 1.0))
                cpt_source = "probe"
                if use_cache:
                    cal_stats["misses"] += 1
                    cache[cache_key] = {
                        "chars_per_token": round(calibrated_cpt, 6),
                        "prompt_tokens": int(cal_tokens),
                        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    }
                    save_cal_cache(args.cal_cache, cache)
        resolved_cpts[(target_url, ctx, wl)] = (calibrated_cpt, cpt_source)
        return calibrated_cpt, cpt_source

    if not info_only:
        for ctx in ctxs:
            for wl in wls:
                calibrated_cpt, cpt_source = _resolve_cpt(ctx, wl, args.base_url)
                cache_key = cal_cache_key(args.model, ctx, wl)

                group_tok_ok = True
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
                    if not tok_check["passed"]:
                        group_tok_ok = False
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

    informational: dict[str, Any] = {}
    if measure_warm:
        informational["warm_cache_ttft"] = measure_warm_cache_ttft(
            args,
            chat_fn=chat_fn,
            resolve_cpt=_resolve_cpt,
            emit=emit,
            warmed_urls=warmed_urls,
        )
    if measure_sampled:
        informational["sampled_spec"] = measure_sampled_spec(
            args,
            chat_fn=chat_fn,
            resolve_cpt=_resolve_cpt,
            emit=emit,
        )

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
    if informational:
        receipt["informational"] = informational
    if cells:
        receipt["workload_summary"] = summarize_workloads(cells)
        baseline_path = getattr(args, "baseline_receipt", None)
        if baseline_path:
            base = json.loads(Path(baseline_path).read_text())
            base_meds = workload_medians(base.get("cells", []))
            receipt["decision"] = primary_decision(
                base_meds,
                workload_medians(cells),
                guard_pct=float(getattr(args, "regression_guard_pct", DEFAULT_REGRESSION_GUARD_PCT)),
            )
            receipt["decision"]["baseline_receipt"] = str(baseline_path)
        emit(json.dumps({"workload_summary": receipt["workload_summary"]["primary_medians"],
                         "primary": receipt["workload_summary"]["primary"]["mean_tok_s"],
                         **({"decision": receipt["decision"]["verdict"]} if "decision" in receipt else {})}))
    return receipt


def budget_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """ETA + budget status for resolved args (enforced only when --gpu makes the ETA known)."""
    est = estimate_for_args(args)
    if est is None:
        return {"gpu": None, "est_total_minutes": None, "status": "unknown_no_gpu", "refuse": False}
    budget = check_wall_time_budget(est, getattr(args, "max_est_minutes", None), bool(getattr(args, "allow_long_run", False)))
    return {"gpu": est["gpu"], "track": est["track"], "profile": est["profile"], "arms": est["arms"],
            "estimated_s": est["estimated_s"], **budget}


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    pre = budget_preflight(args)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "sweep": {k: getattr(args, k) for k in LEGACY_DEFAULTS},
                          "budget": pre}, indent=2))
        return 2 if pre["refuse"] else 0
    if pre["refuse"]:
        print(f"REFUSED: estimated {pre['est_total_minutes']} min on {pre['gpu']} exceeds "
              f"--max-est-minutes {pre['max_est_minutes']} (pass --allow-long-run to override)", file=sys.stderr)
        return 2
    if pre["gpu"]:
        print(f"ETA {pre['est_total_minutes']} min on {pre['gpu']} (budget {pre['max_est_minutes']} min, {pre['status']})")
    receipt = run_benchmark(args)
    if pre["gpu"]:
        receipt["wall_time_budget"] = pre
    out_path = args.out or (ROOT / "results" / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}_{args.card}_{args.engine}_{args.quant}_{args.drafter}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved receipt -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
