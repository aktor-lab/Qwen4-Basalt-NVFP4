#!/usr/bin/env python3
"""Fast-fail candidate gate before full ABBA speed_receipt.py sweeps.

Supports Exact-lane integer token-ID parity mode AND Fast/Lossy KL-bracket mode:
  - Tier 1 (--tier 1):
    * --quality-mode exact (default): Rapid integer token-ID greedy parity smoke (spec_0 & spec_8).
    * --quality-mode lossy: Short-run KL divergence & quality-floor fast reject (does NOT reject slightly lossy builds on 32-token parity).
  - Tier 2 (--tier 2, default):
    * --quality-mode exact: Warmed 8K c=1 / c=8 (+ optional --champion-prefill) vs champion + greedy parity.
    * --quality-mode lossy: Classify KL bracket (exact | B1 | B2 | B2_EXT | REJECT) while checking both decode AND prefill speed from one run (--combined-cmd).
  - Arch-aware default timeouts: 30s for sm_120, 90s for sm_121 (GB10 elastic KV).
  - Optional --warmup-cmd executed before timed stages.
  - Optional --parent-binary / --candidate-binary CAS toolchain check: arms whose CAS manifests record a
    different nvcc / host C++ / SM arch are REFUSED before any stage runs (--allow-toolchain-mismatch
    overrides). Standalone non-CAS binaries without toolchain metadata are never refused.
  - Optional --parity-tokens budget guard (COMPACT_PARITY_LIMITS): >1024 tok at Tier 1/2 or >4096 tok with
    --rc-stack is REFUSED before any stage runs unless --allow-bloated-parity is passed.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cas_toolchain as ct  # noqa: E402

SCHEMA = "qwen4-fast-gate/1"
DEFAULT_TIMEOUT_BY_ARCH = {
    "sm_120": 30.0,
    "sm_121": 90.0,
}
DEFAULT_KL_B1_MAX = 0.010
DEFAULT_PPL_B1_MAX = 1.015
DEFAULT_KL_B2_MAX = 0.030
DEFAULT_KL_B2_HARD_MAX = 0.050
DEFAULT_PPL_B2_MAX = 1.05
VALID_QUALITY_MODES = ("exact", "lossy")
# Validation Bloat Diet (2026-12-05): compact greedy-parity budgets. Tier-1/2 smokes stay <= 1024 tokens
# (640 recommended); only a consolidated RC-stack qualification may run up to 4096. Multi-10k-token parity
# dumps (e.g. 31,488 tok) are blocked unless --allow-bloated-parity is passed.
COMPACT_PARITY_LIMITS: dict[str, int] = {
    "tier1_max_tokens": 1024,
    "tier2_max_tokens": 1024,
    "rc_qualify_max_tokens": 4096,
    "recommended_tier12_tokens": 640,
}

ParityValue = str | Sequence[int]


def _is_int_token_list(val: Any) -> bool:
    return isinstance(val, (list, tuple)) and all(isinstance(x, int) and not isinstance(x, bool) for x in val)


def _parse_finite_metric(val: Any, name: str, *, allow_zero: bool) -> tuple[float | None, str | None]:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None, f"{name} must be finite numeric, got {type(val).__name__}"
    num = float(val)
    if not math.isfinite(num):
        return None, f"{name} is not finite ({num!r})"
    if (num < 0.0) if allow_zero else (num <= 0.0):
        op = "< 0" if allow_zero else "<= 0"
        return None, f"{name} {op} ({num})"
    return num, None


def evaluate_kl_floor(
    metrics: dict[str, Any],
    *,
    max_kl_nats: float = DEFAULT_KL_B2_MAX,
    max_ppl_ratio: float = DEFAULT_PPL_B2_MAX,
) -> dict[str, Any]:
    """Gate Tier 1 fast/lossy candidates on minimum acceptable KL and baseline quality floor."""
    failures: list[str] = []
    if not isinstance(metrics, dict):
        return {
            "passed": False,
            "kl_nats": None,
            "max_kl_nats": max_kl_nats,
            "ppl_ratio": None,
            "max_ppl_ratio": max_ppl_ratio,
            "failures": ["metrics payload must be a dict"],
        }

    kl: float | None = None
    if metrics.get("kl_nats") is None:
        failures.append("missing kl_nats")
    else:
        kl, kl_err = _parse_finite_metric(metrics.get("kl_nats"), "kl_nats", allow_zero=True)
        if kl_err:
            failures.append(kl_err)
        elif kl is not None and kl > max_kl_nats:
            failures.append(f"kl_nats {kl:.6f} exceeds max_kl_nats {max_kl_nats:.6f}")

    ppl: float | None = None
    if metrics.get("ppl_ratio") is not None:
        ppl, ppl_err = _parse_finite_metric(metrics.get("ppl_ratio"), "ppl_ratio", allow_zero=False)
        if ppl_err:
            failures.append(ppl_err)
        elif ppl is not None and ppl > max_ppl_ratio:
            failures.append(f"ppl_ratio {ppl:.6f} exceeds max_ppl_ratio {max_ppl_ratio:.6f}")

    for flag, expected in (
        ("finite_logits", True),
        ("non_empty", True),
        ("degenerate_loop", False),
        ("active_path_ok", True),
    ):
        if flag in metrics and metrics[flag] is not None and bool(metrics[flag]) is not expected:
            failures.append(f"quality floor flag {flag}={metrics[flag]!r} (expected {expected!r})")

    return {
        "passed": len(failures) == 0,
        "kl_nats": kl,
        "max_kl_nats": max_kl_nats,
        "ppl_ratio": ppl,
        "max_ppl_ratio": max_ppl_ratio,
        "failures": failures,
    }


def classify_kl_bracket(
    metrics: dict[str, Any],
    *,
    b1_max_kl: float = DEFAULT_KL_B1_MAX,
    b1_max_ppl: float = DEFAULT_PPL_B1_MAX,
    b2_max_kl: float = DEFAULT_KL_B2_MAX,
    b2_max_ppl: float = DEFAULT_PPL_B2_MAX,
    allow_b2_ext: bool = False,
    b2_hard_max_kl: float = DEFAULT_KL_B2_HARD_MAX,
) -> dict[str, Any]:
    """Classify a candidate into exact | B1 | B2 | B2_EXT | REJECT using KL and PPL ratio."""
    hard_cap = b2_hard_max_kl if allow_b2_ext else b2_max_kl
    floor_res = evaluate_kl_floor(metrics, max_kl_nats=hard_cap, max_ppl_ratio=b2_max_ppl)
    failures = list(floor_res["failures"])
    kl = floor_res["kl_nats"]
    ppl = floor_res["ppl_ratio"]
    thresholds = {
        "b1_max_kl": b1_max_kl,
        "b1_max_ppl": b1_max_ppl,
        "b2_max_kl": b2_max_kl,
        "b2_max_ppl": b2_max_ppl,
        "allow_b2_ext": allow_b2_ext,
        "b2_hard_max_kl": b2_hard_max_kl,
    }

    if not floor_res["passed"] or kl is None:
        bracket = "REJECT"
    elif metrics.get("bit_exact") is True or (kl == 0.0 and (ppl is None or ppl <= 1.0)):
        bracket = "exact"
    elif kl <= b1_max_kl and (ppl is None or ppl <= b1_max_ppl):
        bracket = "B1"
    elif kl <= b2_max_kl and (ppl is None or ppl <= b2_max_ppl):
        bracket = "B2"
    elif allow_b2_ext and kl <= b2_hard_max_kl and (ppl is None or ppl <= b2_max_ppl):
        bracket = "B2_EXT"
    else:
        bracket = "REJECT"
        failures.append(f"metrics outside allowed brackets (kl_nats={kl}, ppl_ratio={ppl})")

    return {
        "passed": bracket != "REJECT",
        "bracket": bracket,
        "kl_nats": kl,
        "ppl_ratio": ppl,
        "thresholds": thresholds,
        "failures": failures,
    }


def evaluate_stage1(
    measured: dict[str, float],
    thresholds: dict[str, float],
    max_regression_pct: float = 2.0,
) -> dict[str, Any]:
    """Compare measured metrics against champion thresholds allowing max_regression_pct."""
    cells: dict[str, Any] = {}
    all_ok = True
    for key, champ in thresholds.items():
        if champ <= 0:
            continue
        val = measured.get(key)
        if val is None:
            cells[key] = {
                "champion": champ,
                "candidate": None,
                "delta_pct": None,
                "passed": False,
                "reason": f"missing measured metric {key!r}",
            }
            all_ok = False
            continue
        delta_pct = ((val - champ) / champ) * 100.0
        min_allowed = champ * (1.0 - max_regression_pct / 100.0)
        passed = val >= min_allowed
        if not passed:
            all_ok = False
        cells[key] = {
            "champion": round(champ, 4),
            "candidate": round(val, 4),
            "min_allowed": round(min_allowed, 4),
            "delta_pct": round(delta_pct, 3),
            "passed": passed,
        }
    return {
        "passed": all_ok and len(cells) > 0,
        "max_regression_pct": max_regression_pct,
        "cells": cells,
    }


def evaluate_stage2_parity(
    candidate_outputs: dict[str, ParityValue],
    reference_outputs: dict[str, ParityValue],
    required_modes: tuple[str, ...] = ("spec_0", "spec_8"),
) -> dict[str, Any]:
    """Verify exact greedy parity across --spec 0 and --spec 8.

    Supports both structured integer token-ID arrays (list[int], preferred)
    and legacy decoded strings. Empty token arrays always fail.
    """
    checks: dict[str, Any] = {}
    all_ok = True
    for mode in required_modes:
        ref = reference_outputs.get(mode)
        cand = candidate_outputs.get(mode)
        if ref is None or cand is None:
            checks[mode] = {
                "passed": False,
                "reason": f"missing {'reference' if ref is None else 'candidate'} output for {mode}",
            }
            all_ok = False
            continue

        if _is_int_token_list(ref) or _is_int_token_list(cand):
            if not (_is_int_token_list(ref) and _is_int_token_list(cand)):
                checks[mode] = {
                    "passed": False,
                    "mode_type": "token_ids",
                    "reason": f"type mismatch between reference ({type(ref).__name__}) and candidate ({type(cand).__name__})",
                }
                all_ok = False
                continue
            ref_list = list(ref)
            cand_list = list(cand)
            if len(ref_list) == 0 or len(cand_list) == 0:
                checks[mode] = {
                    "passed": False,
                    "mode_type": "token_ids",
                    "reason": "empty token_ids sequence",
                    "ref_len": len(ref_list),
                    "cand_len": len(cand_list),
                }
                all_ok = False
                continue
            if cand_list == ref_list:
                checks[mode] = {
                    "passed": True,
                    "mode_type": "token_ids",
                    "matched_tokens": len(cand_list),
                }
            else:
                all_ok = False
                diff_idx = next(
                    (i for i, (a, b) in enumerate(zip(ref_list, cand_list)) if a != b),
                    min(len(ref_list), len(cand_list)),
                )
                checks[mode] = {
                    "passed": False,
                    "mode_type": "token_ids",
                    "first_diff_token_idx": diff_idx,
                    "first_diff_offset": diff_idx,
                    "ref_token_id": ref_list[diff_idx] if diff_idx < len(ref_list) else None,
                    "cand_token_id": cand_list[diff_idx] if diff_idx < len(cand_list) else None,
                    "ref_len": len(ref_list),
                    "cand_len": len(cand_list),
                }
            continue

        # Legacy string comparison
        ref_str = str(ref)
        cand_str = str(cand)
        if cand_str == ref_str:
            checks[mode] = {
                "passed": True,
                "mode_type": "text",
                "matched_chars": len(cand_str),
            }
        else:
            all_ok = False
            diff_pos = next(
                (i for i, (a, b) in enumerate(zip(ref_str, cand_str)) if a != b),
                min(len(ref_str), len(cand_str)),
            )
            checks[mode] = {
                "passed": False,
                "mode_type": "text",
                "first_diff_offset": diff_pos,
                "ref_len": len(ref_str),
                "cand_len": len(cand_str),
            }
    return {
        "passed": all_ok,
        "required_modes": list(required_modes),
        "checks": checks,
    }


def _run_json_cmd(cmd: str, timeout_s: float) -> dict[str, Any]:
    proc = subprocess.run(
        cmd,
        shell=True,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"command exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}")
    text = proc.stdout.strip()
    if not text:
        raise RuntimeError("command produced empty stdout; expected JSON")
    return json.loads(text)


def _extract_parity_payload(obj: dict[str, Any], key: str = "output") -> ParityValue:
    if "token_ids" in obj and key == "output":
        return obj["token_ids"]
    if "reference_token_ids" in obj and key == "reference":
        return obj["reference_token_ids"]
    if key in obj:
        return obj[key]
    return ""


def validate_parity_budget(
    parity_tokens: int | None,
    *,
    tier: int = 2,
    is_rc_stack: bool = False,
    allow_bloated_parity: bool = False,
) -> dict[str, Any]:
    """Deterministic parity-token budget check; ``blocked`` is True when the cap is exceeded w/o override."""
    if is_rc_stack:
        cap = COMPACT_PARITY_LIMITS["rc_qualify_max_tokens"]
    elif int(tier) == 1:
        cap = COMPACT_PARITY_LIMITS["tier1_max_tokens"]
    else:
        cap = COMPACT_PARITY_LIMITS["tier2_max_tokens"]
    rec = COMPACT_PARITY_LIMITS["recommended_tier12_tokens"]
    out: dict[str, Any] = {
        "parity_tokens": parity_tokens,
        "tier": int(tier),
        "is_rc_stack": bool(is_rc_stack),
        "cap_tokens": cap,
        "recommended_tokens": rec,
        "allow_bloated_parity": bool(allow_bloated_parity),
        "blocked": False,
    }
    if parity_tokens is None:
        out["status"] = "not_declared"
        return out
    if isinstance(parity_tokens, bool) or not isinstance(parity_tokens, int) or parity_tokens <= 0:
        raise ValueError(f"parity_tokens must be a positive int, got {parity_tokens!r}")
    if parity_tokens > cap:
        out["status"] = "over_cap_allowed" if allow_bloated_parity else "over_cap_blocked"
        out["blocked"] = not allow_bloated_parity
        out["message"] = (
            f"parity budget {parity_tokens} tok exceeds the {cap}-tok cap for "
            f"{'RC-stack qualify' if is_rc_stack else f'Tier-{int(tier)}'}"
            + ("" if allow_bloated_parity else " (pass --allow-bloated-parity to override)")
        )
    elif not is_rc_stack and parity_tokens > rec:
        out["status"] = "ok_above_recommended"
    else:
        out["status"] = "ok"
    return out


def _write_result(result: dict[str, Any], out_path: Path | None) -> None:
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def run_fast_gate(
    *,
    parent_binary: str | Path | None = None,
    candidate_binary: str | Path | None = None,
    cas_root: str | Path | None = None,
    allow_toolchain_mismatch: bool = False,
    out_path: Path | None = None,
    parity_tokens: int | None = None,
    is_rc_stack: bool = False,
    allow_bloated_parity: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run the fast gate; first refuse bloated parity budgets and mismatched CAS toolchains (unless overridden)."""
    parity_budget = None
    if parity_tokens is not None:
        parity_budget = validate_parity_budget(
            parity_tokens,
            tier=kwargs.get("tier", 2),
            is_rc_stack=is_rc_stack,
            allow_bloated_parity=allow_bloated_parity,
        )
        if parity_budget["blocked"]:
            result = {
                "schema": SCHEMA,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "candidate": kwargs.get("candidate"),
                "track": kwargs.get("track", "basalt"),
                "arch": kwargs.get("arch", "sm_120"),
                "tier": kwargs.get("tier", 2),
                "quality_mode": kwargs.get("quality_mode", "exact"),
                "dry_run": kwargs.get("dry_run", False),
                "status": "REFUSED",
                "failed_stage": "parity_budget",
                "unlocks_abba_sweep": False,
                "elapsed_s": 0.0,
                "error": parity_budget["message"],
                "parity_budget": parity_budget,
            }
            _write_result(result, out_path)
            return result
    tc_check = ct.check_ab_toolchains(
        parent_binary, candidate_binary, cas_root=cas_root, allow_mismatch=allow_toolchain_mismatch
    )
    if not tc_check["ok"]:
        result = {
            "schema": SCHEMA,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "candidate": kwargs.get("candidate"),
            "track": kwargs.get("track", "basalt"),
            "arch": kwargs.get("arch", "sm_120"),
            "tier": kwargs.get("tier", 2),
            "quality_mode": kwargs.get("quality_mode", "exact"),
            "dry_run": kwargs.get("dry_run", False),
            "status": "REFUSED",
            "failed_stage": "toolchain_check",
            "unlocks_abba_sweep": False,
            "elapsed_s": 0.0,
            "error": tc_check["message"],
            "toolchain_check": tc_check,
        }
        _write_result(result, out_path)
        return result
    result = _run_fast_gate_stages(out_path=out_path, **kwargs)
    dirty = False
    if tc_check["status"] != "skipped":
        result["toolchain_check"] = tc_check
        dirty = True
    if parity_budget is not None:
        result["parity_budget"] = parity_budget
        dirty = True
    if dirty:
        _write_result(result, out_path)
    return result


def _run_fast_gate_stages(
    *,
    candidate: str,
    track: str = "basalt",
    champion_c1: float = 100.0,
    champion_c8: float = 500.0,
    champion_prefill: float | None = None,
    max_regression_pct: float = 2.0,
    timeout_s: float | None = None,
    arch: str = "sm_120",
    tier: int = 2,
    parity_first: bool = False,
    quality_mode: str = "exact",
    kl_floor_max: float | None = None,
    kl_b1_max: float = DEFAULT_KL_B1_MAX,
    ppl_b1_max: float = DEFAULT_PPL_B1_MAX,
    kl_b2_max: float = DEFAULT_KL_B2_MAX,
    ppl_b2_max: float = DEFAULT_PPL_B2_MAX,
    allow_b2_ext: bool = False,
    warmup_cmd: str | None = None,
    dry_run: bool = False,
    perf_cmd: str | None = None,
    kl_cmd: str | None = None,
    combined_cmd: str | None = None,
    parity_cmd_spec0: str | None = None,
    parity_cmd_spec8: str | None = None,
    reference_spec0: ParityValue | None = None,
    reference_spec8: ParityValue | None = None,
    perf_runner: Callable[[], dict[str, float]] | None = None,
    kl_runner: Callable[[], dict[str, Any]] | None = None,
    combined_runner: Callable[[], dict[str, Any]] | None = None,
    parity_runner: Callable[[], tuple[dict[str, ParityValue], dict[str, ParityValue]]] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    if quality_mode not in VALID_QUALITY_MODES:
        raise ValueError(f"Unsupported quality_mode {quality_mode!r}; expected {VALID_QUALITY_MODES}")
    t0 = time.perf_counter()
    eff_timeout = timeout_s if timeout_s is not None else DEFAULT_TIMEOUT_BY_ARCH.get(arch, 30.0)
    thresholds: dict[str, float] = {"8k_c1_tok_s": champion_c1, "8k_c8_tok_s": champion_c8}
    if champion_prefill is not None and champion_prefill > 0:
        thresholds["8k_prefill_tok_s"] = float(champion_prefill)

    if warmup_cmd and not dry_run:
        subprocess.run(warmup_cmd, shell=True, check=True, timeout=eff_timeout)

    def _run_parity() -> dict[str, Any]:
        if parity_runner is not None:
            cand_out, ref_out = parity_runner()
        elif dry_run:
            sample_ids = [151644, 872, 198, 9707, 11, 1879, 0, 151645]
            cand_out = {"spec_0": sample_ids, "spec_8": list(sample_ids)}
            ref_out = {"spec_0": list(sample_ids), "spec_8": list(sample_ids)}
        elif parity_cmd_spec0 and parity_cmd_spec8:
            res0 = _run_json_cmd(parity_cmd_spec0, timeout_s=eff_timeout)
            res8 = _run_json_cmd(parity_cmd_spec8, timeout_s=eff_timeout)
            cand_out = {
                "spec_0": _extract_parity_payload(res0, "output"),
                "spec_8": _extract_parity_payload(res8, "output"),
            }
            ref0 = reference_spec0 if reference_spec0 is not None else _extract_parity_payload(res0, "reference")
            if ref0 == "" or ref0 == []:
                raise ValueError("Missing external parity reference for spec_0 (refusing self-comparison)")
            ref8 = reference_spec8 if reference_spec8 is not None else _extract_parity_payload(res8, "reference")
            if ref8 == "" or ref8 == []:
                raise ValueError("Missing external parity reference for spec_8 (refusing self-comparison)")
            ref_out = {"spec_0": ref0, "spec_8": ref8}
        else:
            raise ValueError("Provide --parity-cmd-spec0 and --parity-cmd-spec8, parity_runner, or --dry-run")
        return evaluate_stage2_parity(cand_out, ref_out)

    def _dry_lossy_payload() -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kl_nats": 0.006,
            "ppl_ratio": 1.008,
            "finite_logits": True,
            "non_empty": True,
            "degenerate_loop": False,
            "active_path_ok": True,
            "8k_c1_tok_s": round(champion_c1 * 1.03, 3),
            "8k_c8_tok_s": round(champion_c8 * 1.04, 3),
        }
        if "8k_prefill_tok_s" in thresholds:
            payload["8k_prefill_tok_s"] = round(thresholds["8k_prefill_tok_s"] * 1.02, 3)
        return payload

    def _run_kl_metrics() -> dict[str, Any]:
        if combined_runner is not None:
            return combined_runner()
        if combined_cmd:
            return _run_json_cmd(combined_cmd, timeout_s=eff_timeout)
        if kl_runner is not None:
            return kl_runner()
        if kl_cmd:
            return _run_json_cmd(kl_cmd, timeout_s=eff_timeout)
        if dry_run:
            return _dry_lossy_payload()
        raise ValueError("Provide --combined-cmd, --kl-cmd, combined_runner, kl_runner, or --dry-run")

    def _extract_perf(raw: dict[str, Any]) -> dict[str, float]:
        return {k: float(raw[k]) for k in thresholds if k in raw and raw[k] is not None}

    def _run_perf() -> dict[str, Any]:
        if perf_runner is not None:
            measured = perf_runner()
        elif dry_run:
            measured = {
                "8k_c1_tok_s": round(champion_c1 * 1.03, 3),
                "8k_c8_tok_s": round(champion_c8 * 1.04, 3),
            }
            if "8k_prefill_tok_s" in thresholds:
                measured["8k_prefill_tok_s"] = round(thresholds["8k_prefill_tok_s"] * 1.02, 3)
        elif perf_cmd:
            measured = _extract_perf(_run_json_cmd(perf_cmd, timeout_s=eff_timeout))
        else:
            raise ValueError("Provide --perf-cmd, perf_runner, or --dry-run")
        return evaluate_stage1(measured, thresholds, max_regression_pct=max_regression_pct)

    # --- Lossy / KL-bracket funnel (Tier 1 floor reject -> Tier 2 bracket + same-run decode/prefill) ---
    if quality_mode == "lossy":
        if tier == 1:
            kl_metrics = _run_kl_metrics()
            eff_floor = kl_floor_max if kl_floor_max is not None else (
                DEFAULT_KL_B2_HARD_MAX if allow_b2_ext else kl_b2_max
            )
            stage_kl_floor = evaluate_kl_floor(
                kl_metrics,
                max_kl_nats=eff_floor,
                max_ppl_ratio=ppl_b2_max,
            )
            elapsed = round(time.perf_counter() - t0, 4)
            passed = stage_kl_floor["passed"]
            result = {
                "schema": SCHEMA,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "candidate": candidate,
                "track": track,
                "arch": arch,
                "tier": 1,
                "quality_mode": "lossy",
                "dry_run": dry_run,
                "status": "PASS" if passed else "FAIL",
                "failed_stage": None if passed else "tier1_kl_floor",
                "unlocks_abba_sweep": False,
                "unlocks_tier2": passed,
                "elapsed_s": elapsed,
                "stage_kl_floor": stage_kl_floor,
                "stage1_perf": {"passed": True, "skipped": True, "reason": "tier1_kl_floor_smoke_only"},
            }
            _write_result(result, out_path)
            return result

        # Tier 2 lossy: prefer one combined run covering KL bracket + decode/prefill speed
        using_combined = combined_runner is not None or bool(combined_cmd) or (
            dry_run and kl_runner is None and not kl_cmd and perf_runner is None and not perf_cmd
        )
        if using_combined:
            combined_payload = _run_kl_metrics()
            bracket_res = classify_kl_bracket(
                combined_payload,
                b1_max_kl=kl_b1_max,
                b1_max_ppl=ppl_b1_max,
                b2_max_kl=kl_b2_max,
                b2_max_ppl=ppl_b2_max,
                allow_b2_ext=allow_b2_ext,
            )
            stage1 = evaluate_stage1(
                _extract_perf(combined_payload),
                thresholds,
                max_regression_pct=max_regression_pct,
            )
            failed_stage = None if (bracket_res["passed"] and stage1["passed"]) else (
                "tier2_kl_bracket" if not bracket_res["passed"] else "stage1_perf"
            )
        else:
            kl_metrics = _run_kl_metrics()
            bracket_res = classify_kl_bracket(
                kl_metrics,
                b1_max_kl=kl_b1_max,
                b1_max_ppl=ppl_b1_max,
                b2_max_kl=kl_b2_max,
                b2_max_ppl=ppl_b2_max,
                allow_b2_ext=allow_b2_ext,
            )
            if not bracket_res["passed"]:
                elapsed = round(time.perf_counter() - t0, 4)
                result = {
                    "schema": SCHEMA,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "candidate": candidate,
                    "track": track,
                    "arch": arch,
                    "tier": tier,
                    "quality_mode": "lossy",
                    "kl_bracket": bracket_res["bracket"],
                    "dry_run": dry_run,
                    "status": "FAIL",
                    "failed_stage": "tier2_kl_bracket",
                    "unlocks_tier3": False,
                    "unlocks_abba_sweep": False,
                    "elapsed_s": elapsed,
                    "stage_kl_bracket": bracket_res,
                    "stage1_perf": {"passed": False, "skipped": True, "reason": "fast-failed at tier2_kl_bracket"},
                }
                _write_result(result, out_path)
                return result
            stage1 = _run_perf()
            failed_stage = None if stage1["passed"] else "stage1_perf"

        elapsed = round(time.perf_counter() - t0, 4)
        passed = bracket_res["passed"] and stage1["passed"]
        result = {
            "schema": SCHEMA,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "candidate": candidate,
            "track": track,
            "arch": arch,
            "tier": tier,
            "quality_mode": "lossy",
            "kl_bracket": bracket_res["bracket"],
            "dry_run": dry_run,
            "status": "PASS" if passed else "FAIL",
            "failed_stage": failed_stage,
            "unlocks_tier3": passed,
            "unlocks_abba_sweep": passed,
            "elapsed_s": elapsed,
            "stage_kl_bracket": bracket_res,
            "stage1_perf": stage1,
        }
        _write_result(result, out_path)
        return result

    # --- Tier 1: Rapid parity-only smoke (no 8K c=8 throughput burn) ---
    if tier == 1:
        stage2 = _run_parity()
        elapsed = round(time.perf_counter() - t0, 4)
        passed = stage2["passed"]
        result = {
            "schema": SCHEMA,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "candidate": candidate,
            "track": track,
            "arch": arch,
            "tier": 1,
            "quality_mode": "exact",
            "parity_first": True,
            "dry_run": dry_run,
            "status": "PASS" if passed else "FAIL",
            "failed_stage": None if passed else "stage2_parity",
            "unlocks_abba_sweep": False,
            "unlocks_tier2": passed,
            "elapsed_s": elapsed,
            "stage1_perf": {"passed": True, "skipped": True, "reason": "tier1_parity_smoke_only"},
            "stage2_parity": stage2,
        }
        _write_result(result, out_path)
        return result

    # --- Tier 2 (parity_first=True): Parity BEFORE perf to save GPU minutes on broken builds ---
    if parity_first:
        stage2 = _run_parity()
        if not stage2["passed"]:
            elapsed = round(time.perf_counter() - t0, 4)
            result = {
                "schema": SCHEMA,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "candidate": candidate,
                "track": track,
                "arch": arch,
                "tier": tier,
                "quality_mode": "exact",
                "parity_first": True,
                "dry_run": dry_run,
                "status": "FAIL",
                "failed_stage": "stage2_parity",
                "unlocks_abba_sweep": False,
                "elapsed_s": elapsed,
                "stage1_perf": {"passed": False, "skipped": True, "reason": "fast-failed at stage2_parity (parity_first)"},
                "stage2_parity": stage2,
            }
            _write_result(result, out_path)
            return result
        stage1 = _run_perf()
        elapsed = round(time.perf_counter() - t0, 4)
        passed = stage1["passed"] and stage2["passed"]
        result = {
            "schema": SCHEMA,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "candidate": candidate,
            "track": track,
            "arch": arch,
            "tier": tier,
            "quality_mode": "exact",
            "parity_first": True,
            "dry_run": dry_run,
            "status": "PASS" if passed else "FAIL",
            "failed_stage": None if passed else "stage1_perf",
            "unlocks_abba_sweep": passed,
            "elapsed_s": elapsed,
            "stage1_perf": stage1,
            "stage2_parity": stage2,
        }
        _write_result(result, out_path)
        return result

    # --- Default legacy ordering: Stage 1 perf -> Stage 2 parity ---
    stage1 = _run_perf()
    if not stage1["passed"]:
        elapsed = round(time.perf_counter() - t0, 4)
        result = {
            "schema": SCHEMA,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "candidate": candidate,
            "track": track,
            "arch": arch,
            "tier": tier,
            "quality_mode": "exact",
            "parity_first": False,
            "dry_run": dry_run,
            "status": "FAIL",
            "failed_stage": "stage1_perf",
            "unlocks_abba_sweep": False,
            "elapsed_s": elapsed,
            "stage1_perf": stage1,
            "stage2_parity": {"passed": False, "skipped": True, "reason": "fast-failed at stage1_perf"},
        }
        _write_result(result, out_path)
        return result

    stage2 = _run_parity()
    elapsed = round(time.perf_counter() - t0, 4)
    passed = stage1["passed"] and stage2["passed"]
    result = {
        "schema": SCHEMA,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate,
        "track": track,
        "arch": arch,
        "tier": tier,
        "quality_mode": "exact",
        "parity_first": False,
        "dry_run": dry_run,
        "status": "PASS" if passed else "FAIL",
        "failed_stage": None if passed else "stage2_parity",
        "unlocks_abba_sweep": passed,
        "elapsed_s": elapsed,
        "stage1_perf": stage1,
        "stage2_parity": stage2,
    }
    _write_result(result, out_path)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fast-fail candidate gate before full ABBA speed_receipt.py sweeps.")
    p.add_argument("--candidate", required=True, help="Candidate identifier or commit SHA")
    p.add_argument("--track", default="basalt", choices=["basalt", "tensorfold"])
    p.add_argument("--arch", default="sm_120", choices=["sm_120", "sm_121"], help="Target GPU SM arch (sets default timeout)")
    p.add_argument("--tier", type=int, default=2, choices=[1, 2], help="1=fast reject smoke only; 2=bracket/parity+perf fast gate")
    p.add_argument("--parity-first", action="store_true", help="Run integer-ID parity BEFORE throughput sweep (exact mode)")
    p.add_argument("--quality-mode", default="exact", choices=list(VALID_QUALITY_MODES),
                   help="exact=greedy token-ID parity (default); lossy=KL floor/bracket gate")
    p.add_argument("--kl-floor", type=float, default=None, help="Tier-1 max allowed forward KL nats in lossy mode")
    p.add_argument("--kl-b1-max", type=float, default=DEFAULT_KL_B1_MAX, help="B1 bracket max forward KL nats")
    p.add_argument("--ppl-b1-max", type=float, default=DEFAULT_PPL_B1_MAX, help="B1 bracket max PPL ratio")
    p.add_argument("--kl-b2-max", type=float, default=DEFAULT_KL_B2_MAX, help="B2 bracket max forward KL nats")
    p.add_argument("--ppl-b2-max", type=float, default=DEFAULT_PPL_B2_MAX, help="B2/floor max PPL ratio")
    p.add_argument("--allow-b2-ext", action="store_true", help="Enable pre-declared B2_EXT bracket up to 0.050 nats")
    p.add_argument("--champion-c1", type=float, default=100.0, help="Champion 8K c=1 tok/s threshold")
    p.add_argument("--champion-c8", type=float, default=500.0, help="Champion 8K c=8 tok/s threshold")
    p.add_argument("--champion-prefill", type=float, default=None, help="Optional champion 8K prefill tok/s threshold")
    p.add_argument("--max-regression-pct", type=float, default=2.0, help="Max allowed regression percentage")
    p.add_argument("--timeout", type=float, default=None, help="Per-stage timeout in seconds (default: 30 sm_120 / 90 sm_121)")
    p.add_argument("--warmup-cmd", default=None, help="Optional warmup command before timed stages (e.g. elastic KV pre-warm)")
    p.add_argument("--perf-cmd", default=None, help="Shell command returning JSON {8k_c1_tok_s, 8k_c8_tok_s[, 8k_prefill_tok_s]}")
    p.add_argument("--kl-cmd", default=None, help="Shell command returning JSON {kl_nats, ppl_ratio?, ...} in lossy mode")
    p.add_argument("--combined-cmd", default=None,
                   help="Shell command returning BOTH KL metrics and decode/prefill speeds from one Tier-2 run")
    p.add_argument("--parity-cmd-spec0", default=None, help="Shell command returning JSON {token_ids|output, reference_token_ids|reference?}")
    p.add_argument("--parity-cmd-spec8", default=None, help="Shell command returning JSON {token_ids|output, reference_token_ids|reference?}")
    p.add_argument("--out", type=Path, default=None, help="Write structured gate_pass.json to this path")
    p.add_argument("--dry-run", action="store_true", help="Run CPU-only dry-run self-check without GPU/server")
    p.add_argument("--parent-binary", default=None,
                   help="Parent (A) arm binary / CAS entry dir / manifest.json / sha256 digest for the toolchain check")
    p.add_argument("--candidate-binary", default=None,
                   help="Candidate (B) arm binary / CAS entry dir / manifest.json / sha256 digest")
    p.add_argument("--cas-root", default=None, help="CAS root used to resolve bare sha256 digests")
    p.add_argument("--allow-toolchain-mismatch", action="store_true",
                   help="Opt-in: run even when parent/candidate CAS toolchains differ (default: REFUSE)")
    p.add_argument("--parity-tokens", type=int, default=None,
                   help="Declared greedy-parity token budget; capped at 1024 (Tier 1/2, 640 recommended) or 4096 (--rc-stack)")
    p.add_argument("--rc-stack", action="store_true", help="Consolidated RC-stack qualification (raises parity cap to 4096)")
    p.add_argument("--allow-bloated-parity", action="store_true", help="Run even when --parity-tokens exceeds the cap")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_fast_gate(
        candidate=args.candidate,
        track=args.track,
        arch=args.arch,
        tier=args.tier,
        parity_first=args.parity_first,
        quality_mode=args.quality_mode,
        kl_floor_max=args.kl_floor,
        kl_b1_max=args.kl_b1_max,
        ppl_b1_max=args.ppl_b1_max,
        kl_b2_max=args.kl_b2_max,
        ppl_b2_max=args.ppl_b2_max,
        allow_b2_ext=args.allow_b2_ext,
        champion_c1=args.champion_c1,
        champion_c8=args.champion_c8,
        champion_prefill=args.champion_prefill,
        max_regression_pct=args.max_regression_pct,
        timeout_s=args.timeout,
        warmup_cmd=args.warmup_cmd,
        dry_run=args.dry_run,
        perf_cmd=args.perf_cmd,
        kl_cmd=args.kl_cmd,
        combined_cmd=args.combined_cmd,
        parity_cmd_spec0=args.parity_cmd_spec0,
        parity_cmd_spec8=args.parity_cmd_spec8,
        out_path=args.out,
        parent_binary=args.parent_binary,
        candidate_binary=args.candidate_binary,
        cas_root=args.cas_root,
        allow_toolchain_mismatch=args.allow_toolchain_mismatch,
        parity_tokens=args.parity_tokens,
        is_rc_stack=args.rc_stack,
        allow_bloated_parity=args.allow_bloated_parity,
    )
    if result["status"] == "REFUSED":
        print(f"ERROR: {result['error']}", file=sys.stderr)
        print(json.dumps(result, indent=2))
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
