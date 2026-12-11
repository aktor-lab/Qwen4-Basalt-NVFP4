#!/usr/bin/env python3
"""Optional Looped Qwen4 adapter & LoopCD resolver/validator for Qwen4-Basalt-NVFP4.

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Upstream credit:
  - boernerpascal & woodsonl (jesdga95/basalt#1845) — shared looped adapter engine support
  - florian862-art (jesdga95/basalt#1427) — LoopCD-Hidden architecture
  - ronald337k (ashhart/TensorFold#6324 & #6582) — TensorFold looped adapter & LoopCD-Hidden
  - Jason Titus (sliderforthewin/Looped-Qwen4-35B-A3B, jasontitus/loopedqwen, MIT)
  - Alexey (@superalesha / alesha-pro/Looped-Qwen3.8-Flash-Next)
  - Apple (arXiv:2610.02185) & EMNLP 2026 (arXiv:2609.24196)
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_LOOP_PRESET = "alesha-v3"
DEFAULT_LOOP_PASSES = 2
DEFAULT_LOOP_CD_OMEGA = "0.0"
VALID_LOOP_PASSES = (1, 2, 3)
VALID_LOOP_CD_REFS = ("prev", "first")
VALID_LOOPCD_MODES = ("off", "wrap")

ALESHA_V3_REPO_ID = "sliderforthewin/Looped-Qwen4-35B-A3B"
ALESHA_V3_REVISION = "1574631bdf25566d969a65292cc41234da4228c8"
ALESHA_V3_FILENAME = "ckpt_best_alesha_v3.safetensors"
ALESHA_V3_SIDECAR = "ckpt_best_alesha_v3.json"
ALESHA_V3_SHA256 = "81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130"
ALESHA_V3_SIZE = 51253688
ALESHA_V3_SIDECAR_SHA256 = "a740d572cac82ce4b3f6e9fdbbdc339d77dbae97527adc29b222ba48a49f4de0"
ALESHA_V3_SIDECAR_SIZE = 1236

LOOP_PRESETS: dict[str, dict[str, Any]] = {
    "alesha-v3": {
        "repo_id": ALESHA_V3_REPO_ID,
        "revision": ALESHA_V3_REVISION,
        "filename": ALESHA_V3_FILENAME,
        "sidecar_filename": ALESHA_V3_SIDECAR,
        "sha256": ALESHA_V3_SHA256,
        "size_bytes": ALESHA_V3_SIZE,
        "sidecar_sha256": ALESHA_V3_SIDECAR_SHA256,
        "sidecar_size_bytes": ALESHA_V3_SIDECAR_SIZE,
        "license": "MIT",
        "author": "Jason Titus (sliderforthewin)",
        "default_passes": DEFAULT_LOOP_PASSES,
        "default_cd_omega": DEFAULT_LOOP_CD_OMEGA,
        "badge": "opt-in experimental",
        "summary": (
            "Opt-in MIT gated-workspace looped Qwen4-35B-A3B adapter by Jason Titus "
            "(sliderforthewin/Looped-Qwen4-35B-A3B); T=2 (omega=0.0) lifts AIME 2026 "
            "83.3% -> 90.0% at -18.1% completion tokens (0.79x per-token rate, 77.3% DFlash2 acceptance)"
        ),
    },
}

_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_MAX_SIDECAR_JSON_BYTES = 4 * 1024 * 1024
_BAD_TEXT_PREFIXES = (
    b"<!doctype",
    b"<html",
    b"<?xml",
    b"<head",
    b"<body",
    b"<title",
    b"version https://git-lfs.github.com/spec/",
)


class LoopSpecError(ValueError):
    """Invalid --loop-* / --loopcd-mode specification or incomplete/corrupt checkpoint."""


class LoopDownloadError(RuntimeError):
    """Failure locating hf/huggingface_hub or downloading/verifying loop adapter files."""


@dataclass(frozen=True)
class ParsedLoopAdapterSpec:
    kind: str  # "off" | "preset" | "hf_repo" | "local"
    raw: str
    target: str
    preset: str | None = None
    repo_id: str | None = None
    revision: str | None = None
    filename: str | None = None
    sidecar_filename: str | None = None
    sha256: str | None = None
    size_bytes: int | None = None
    sidecar_sha256: str | None = None
    sidecar_size_bytes: int | None = None


@dataclass(frozen=True)
class ResolvedLoopConfig:
    adapter_enabled: bool
    adapter_raw: str | None
    adapter_kind: str | None
    preset: str | None
    repo_id: str | None
    revision: str | None
    filename: str | None
    sidecar_filename: str | None
    adapter_path: str | None
    source: str | None  # "cached" | "downloaded" | "planned_download" | "missing_not_downloaded" | "local"
    passes: int | None
    cd_omega: str | None
    cd_omega_explicit: bool
    cd_ref: str | None
    json_omega_zero: bool
    loopcd_mode: str
    basalt_loop_args: list[str]
    basalt_loopcd_args: list[str]
    start_flags: list[str]


def _format_supported_adapter_specs() -> str:
    presets = ", ".join(LOOP_PRESETS.keys())
    return (
        f"built-in presets ({presets}), Hugging Face repo (<owner>/<repo>[:file.safetensors]), "
        "local .safetensors file or directory, or 'off'"
    )


def _looks_like_local_path(raw: str) -> bool:
    if raw in {".", "..", "~"}:
        return True
    if raw.startswith(("/", "./", "../", "~/")):
        return True
    if "\\" in raw:
        return True
    if len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":":
        return True
    if raw.lower().endswith(".safetensors") and ":" not in raw:
        return True
    return Path(raw).expanduser().exists()


def _sidecar_for_safetensors(rel_file: str) -> str:
    return rel_file[: -len(".safetensors")] + ".json"


def parse_loop_adapter_spec(raw: str) -> ParsedLoopAdapterSpec:
    """Parse --loop-adapter specification into preset, HF repo[:file], local path, or off."""
    if not raw or not raw.strip():
        raise LoopSpecError(f"empty --loop-adapter specification; expected {_format_supported_adapter_specs()}")
    if raw != raw.strip():
        raise LoopSpecError(f"invalid --loop-adapter value {raw!r}: unexpected leading/trailing whitespace")

    lowered = raw.lower()
    if lowered in {"off", "none"} and "/" not in raw and "\\" not in raw and ":" not in raw:
        return ParsedLoopAdapterSpec(kind="off", raw=raw, target="")

    if _looks_like_local_path(raw):
        return ParsedLoopAdapterSpec(kind="local", raw=raw, target=raw)

    if "/" not in raw and "\\" not in raw and ":" not in raw:
        preset_info = LOOP_PRESETS.get(lowered)
        if preset_info is None:
            raise LoopSpecError(
                f"unknown loop adapter preset {raw!r}; expected {_format_supported_adapter_specs()}"
            )
        return ParsedLoopAdapterSpec(
            kind="preset",
            raw=raw,
            target=lowered,
            preset=lowered,
            repo_id=str(preset_info["repo_id"]),
            revision=str(preset_info["revision"]),
            filename=str(preset_info["filename"]),
            sidecar_filename=str(preset_info["sidecar_filename"]),
            sha256=str(preset_info["sha256"]),
            size_bytes=int(preset_info["size_bytes"]),
            sidecar_sha256=str(preset_info["sidecar_sha256"]),
            sidecar_size_bytes=int(preset_info["sidecar_size_bytes"]),
        )

    if ":" in raw:
        repo_part, file_part = raw.split(":", 1)
    else:
        repo_part, file_part = raw, ""

    if not _HF_REPO_RE.fullmatch(repo_part):
        raise LoopSpecError(
            f"unrecognized --loop-adapter value {raw!r}; expected {_format_supported_adapter_specs()}"
        )
    owner, repo = repo_part.split("/", 1)
    if owner in {".", ".."} or repo in {".", ".."}:
        raise LoopSpecError(f"invalid Hugging Face repo ID {repo_part!r}")

    if ":" in raw:
        if (
            not file_part
            or file_part != file_part.strip()
            or any(ch.isspace() for ch in file_part)
            or file_part.startswith(("/", "\\"))
            or "\\" in file_part
        ):
            raise LoopSpecError(
                f"invalid Hugging Face file path {file_part!r} in {raw!r}; "
                "expected relative <file>.safetensors path"
            )
        parts = file_part.split("/")
        if any(p in {"", ".", ".."} for p in parts):
            raise LoopSpecError(f"invalid relative path {file_part!r} in {raw!r}")
        if (
            not file_part.lower().endswith(".safetensors")
            or len(Path(file_part).name) <= len(".safetensors")
        ):
            raise LoopSpecError(
                f"invalid Hugging Face weights filename {file_part!r} in {raw!r}; expected *.safetensors"
            )
        filename = file_part
    else:
        filename = ALESHA_V3_FILENAME if repo_part == ALESHA_V3_REPO_ID else "ckpt_best.safetensors"

    return ParsedLoopAdapterSpec(
        kind="hf_repo",
        raw=raw,
        target=raw,
        repo_id=repo_part,
        filename=filename,
        sidecar_filename=_sidecar_for_safetensors(filename),
    )


def parse_loop_passes(raw: str) -> int:
    """Parse --loop-passes strictly as 1, 2, or 3."""
    if not raw or raw != raw.strip() or not (raw.isascii() and raw.isdigit()):
        raise LoopSpecError(f"invalid --loop-passes {raw!r}; expected 1, 2, or 3")
    val = int(raw)
    if val not in VALID_LOOP_PASSES:
        raise LoopSpecError(f"invalid --loop-passes {raw!r}; expected 1, 2, or 3")
    return val


def parse_loop_cd_omega(raw: str) -> str:
    """Parse --loop-cd-omega as a finite float string."""
    if not raw or raw != raw.strip() or not _FLOAT_RE.fullmatch(raw):
        raise LoopSpecError(f"invalid --loop-cd-omega {raw!r}; expected a finite number (default: 0.0)")
    try:
        val = float(raw)
    except ValueError as exc:
        raise LoopSpecError(f"invalid --loop-cd-omega {raw!r}; expected a finite number") from exc
    if not math.isfinite(val):
        raise LoopSpecError(f"invalid --loop-cd-omega {raw!r}; expected a finite number")
    return raw


def parse_loop_cd_ref(raw: str) -> str:
    """Parse --loop-cd-ref strictly as prev or first."""
    if not raw or raw != raw.strip() or raw.lower() not in VALID_LOOP_CD_REFS:
        raise LoopSpecError(f"invalid --loop-cd-ref {raw!r}; expected 'prev' or 'first'")
    return raw.lower()


def parse_loopcd_mode(raw: str) -> str:
    """Parse --loopcd-mode strictly as off or wrap."""
    if not raw or raw != raw.strip() or raw.lower() not in VALID_LOOPCD_MODES:
        raise LoopSpecError(f"invalid --loopcd-mode {raw!r}; expected 'off' or 'wrap'")
    return raw.lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_safetensors_file(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[bool, str]:
    """Validate non-empty binary .safetensors structure, rejecting HTML/LFS pointers and truncation."""
    if not path.is_file():
        return False, f"missing safetensors file: {path}"
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        return False, f"cannot stat {path}: {exc}"
    if file_size <= 8:
        return False, f"safetensors file is empty or truncated ({file_size} bytes): {path}"

    try:
        with path.open("rb") as fh:
            prefix = fh.read(256)
            prefix_l = prefix.lstrip().lower()
            if prefix_l.startswith(_BAD_TEXT_PREFIXES):
                return False, f"file is HTML/XML or a Git LFS pointer instead of weights: {path}"
            if len(prefix) < 8:
                return False, f"truncated safetensors header in {path}"
            header_len = struct.unpack("<Q", prefix[:8])[0]
            if header_len < 2 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
                return False, f"invalid safetensors header length ({header_len}) in {path} ({file_size} bytes)"
            fh.seek(8)
            header_bytes = fh.read(header_len)
    except OSError as exc:
        return False, f"cannot read safetensors file {path}: {exc}"

    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"corrupt safetensors JSON header in {path}: {exc}"

    if not isinstance(header, dict):
        return False, f"invalid safetensors header type in {path}"

    tensor_items = [(k, v) for k, v in header.items() if k != "__metadata__"]
    if not tensor_items:
        return False, f"safetensors file contains zero tensors: {path}"

    for name, meta in tensor_items:
        if not isinstance(meta, dict):
            return False, f"malformed tensor metadata for {name!r} in {path}"
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        ):
            return False, f"invalid data_offsets for tensor {name!r} in {path}"
        begin, end = offsets
        if begin < 0 or end < begin or 8 + header_len + end > file_size:
            return False, (
                f"truncated safetensors payload for {name!r} in {path} "
                f"(needs {8 + header_len + end} bytes, have {file_size})"
            )

    if expected_size is not None and file_size != expected_size:
        return False, f"size mismatch for {path}: got {file_size} bytes, expected {expected_size}"

    if expected_sha256 is not None:
        actual_sha = _sha256_file(path)
        if actual_sha != expected_sha256.lower():
            return False, f"SHA-256 mismatch for {path}: got {actual_sha}, expected {expected_sha256.lower()}"

    return True, "ok"


def validate_loop_json_file(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate companion loop adapter JSON metadata file."""
    if not path.is_file():
        return False, f"missing loop adapter metadata JSON: {path}", None
    try:
        file_size = path.stat().st_size
    except OSError as exc:
        return False, f"cannot stat {path}: {exc}", None
    if file_size == 0 or file_size > _MAX_SIDECAR_JSON_BYTES:
        return False, f"invalid loop JSON size ({file_size} bytes): {path}", None

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return False, f"cannot read {path}: {exc}", None

    prefix_l = raw_bytes[:256].lstrip().lower()
    if prefix_l.startswith(_BAD_TEXT_PREFIXES):
        return False, f"loop JSON is HTML/XML or an LFS pointer instead of JSON: {path}", None

    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"invalid JSON in {path}: {exc}", None

    if not isinstance(data, dict) or not isinstance(data.get("loop_config"), dict):
        return False, f"loop adapter JSON missing 'loop_config' object: {path}", None

    if expected_size is not None and file_size != expected_size:
        return False, f"size mismatch for {path}: got {file_size} bytes, expected {expected_size}", None

    if expected_sha256 is not None:
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha256.lower():
            return False, f"SHA-256 mismatch for {path}: got {actual_sha}, expected {expected_sha256.lower()}", None

    return True, "ok", data


def validate_loop_checkpoint(
    path: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    expected_sidecar_size: int | None = None,
    expected_sidecar_sha256: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Validate a loop adapter .safetensors + sibling .json, or a directory with 1 .json + >=1 .safetensors."""
    if path.is_dir():
        try:
            entries = sorted(path.iterdir(), key=lambda p: p.name)
        except OSError as exc:
            return False, f"cannot list directory {path}: {exc}", None
        jsons = [p for p in entries if p.is_file() and p.suffix == ".json"]
        tensors = [p for p in entries if p.is_file() and p.suffix == ".safetensors"]
        if len(jsons) != 1 or not tensors:
            return (
                False,
                f"loop adapter directory {path} must hold exactly one .json and at least one .safetensors file",
                None,
            )
        ok_j, msg_j, jdata = validate_loop_json_file(
            jsons[0], expected_size=expected_sidecar_size, expected_sha256=expected_sidecar_sha256
        )
        if not ok_j:
            return False, msg_j, None
        for st_path in tensors:
            ok_s, msg_s = validate_safetensors_file(
                st_path, expected_size=expected_size, expected_sha256=expected_sha256
            )
            if not ok_s:
                return False, msg_s, None
        return True, "ok", jdata

    if not path.is_file():
        return False, f"loop adapter file not found: {path}", None
    if path.suffix != ".safetensors":
        return False, f"loop adapter must be a .safetensors file or directory: {path}", None

    ok_s, msg_s = validate_safetensors_file(path, expected_size=expected_size, expected_sha256=expected_sha256)
    if not ok_s:
        return False, msg_s, None

    sidecar = path.with_suffix(".json")
    ok_j, msg_j, jdata = validate_loop_json_file(
        sidecar, expected_size=expected_sidecar_size, expected_sha256=expected_sidecar_sha256
    )
    if not ok_j:
        return False, msg_j, None
    return True, "ok", jdata


def _dedupe_paths(candidates: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for cand in candidates:
        key = os.path.abspath(os.path.expanduser(str(cand)))
        if key not in seen:
            seen.add(key)
            unique.append(Path(key))
    return unique


def _hf_hub_snapshot_candidates(repo_cache_dir: Path, *, preferred_rev: str | None = None) -> list[Path]:
    snapshots_dir = repo_cache_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return []

    ordered: list[Path] = []
    seen_names: set[str] = set()
    if preferred_rev:
        pinned_snap = snapshots_dir / preferred_rev
        if pinned_snap.is_dir():
            ordered.append(pinned_snap)
            seen_names.add(pinned_snap.name)

    ref_main = repo_cache_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            rev = ref_main.read_text(encoding="utf-8").strip()
        except OSError:
            rev = ""
        if rev and rev not in seen_names:
            main_snap = snapshots_dir / rev
            if main_snap.is_dir():
                ordered.append(main_snap)
                seen_names.add(main_snap.name)

    try:
        rest = [p for p in snapshots_dir.iterdir() if p.is_dir() and p.name not in seen_names]
    except OSError:
        rest = []

    def _mtime_ns(p: Path) -> int:
        try:
            return p.stat().st_mtime_ns
        except OSError:
            return 0

    rest.sort(key=lambda p: (_mtime_ns(p), p.name), reverse=True)
    ordered.extend(rest)
    return ordered


def _hf_hub_roots_from_env() -> list[Path]:
    roots: list[Path] = []
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache:
        roots.append(Path(hf_hub_cache).expanduser())
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        roots.append(Path(xdg_cache).expanduser() / "huggingface" / "hub")
    home_dir = os.environ.get("HOME", "").strip()
    base_home = Path(home_dir).expanduser() if home_dir else Path.home()
    roots.append(base_home / ".cache" / "huggingface" / "hub")
    return _dedupe_paths(roots)


def _user_loop_roots_from_env() -> list[Path]:
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    home_dir = os.environ.get("HOME", "").strip()
    base_home = Path(home_dir).expanduser() if home_dir else Path.home()
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else base_home / ".cache"
    return _dedupe_paths(
        [
            cache_base / "qwen4-basalt" / "loops",
            base_home / "models" / "loops",
            base_home / "models",
        ]
    )


def _real_model_dir(model_path: str | None) -> Path | None:
    if not model_path:
        return None
    if model_path.startswith("<") and model_path.endswith(">"):
        return None
    p = Path(model_path).expanduser()
    return Path(os.path.abspath(str(p))).parent


def find_cached_loop_adapter(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    expected_sidecar_size: int | None = None,
    expected_sidecar_sha256: str | None = None,
    loop_cache_dir: str | None = None,
    weights_dir: str | None = None,
    model_path: str | None = None,
    repo_root: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Search local staging dirs and HF Hub snapshot caches for a verified loop adapter."""
    owner, repo = repo_id.split("/", 1)
    slug = f"{owner}--{repo}"
    hub_dir_name = f"models--{owner}--{repo}"

    direct_candidates: list[Path] = []
    hub_candidates: list[Path] = []

    env_loop_cache = os.environ.get("QWEN4_LOOP_CACHE_DIR", "").strip()
    cache_dir_eff = loop_cache_dir if loop_cache_dir else env_loop_cache
    if cache_dir_eff:
        cd = Path(cache_dir_eff).expanduser()
        direct_candidates.extend([cd / slug, cd / repo])
        hub_candidates.append(cd / hub_dir_name)

    if weights_dir:
        wd = Path(weights_dir).expanduser()
        direct_candidates.extend([wd / "loops" / slug, wd / slug, wd / "loops" / repo, wd / repo])

    override_roots = os.environ.get("QWEN4_DISCOVERY_ROOTS", "").strip()
    if override_roots:
        for raw_root in override_roots.split(os.pathsep):
            if not raw_root:
                continue
            r = Path(raw_root).expanduser()
            direct_candidates.extend([r / "loops" / slug, r / slug, r / "loops" / repo, r / repo, r / owner / repo])
            hub_candidates.append(r / hub_dir_name)
    else:
        model_dir = _real_model_dir(model_path)
        if model_dir is not None:
            direct_candidates.extend(
                [
                    model_dir / "loops" / slug,
                    model_dir / slug,
                    model_dir.parent / "loops" / slug,
                    model_dir.parent / slug,
                ]
            )
        if repo_root:
            rr = Path(repo_root).expanduser()
            direct_candidates.extend(
                [
                    rr / "weights" / "loops" / slug,
                    rr / "weights" / slug,
                    rr / "models" / "loops" / slug,
                    rr / "models" / slug,
                ]
            )
        for ur in _user_loop_roots_from_env():
            direct_candidates.extend([ur / slug, ur / repo])
        for hub_root in _hf_hub_roots_from_env():
            hub_candidates.append(hub_root / hub_dir_name)

    for cand_dir in _dedupe_paths(direct_candidates):
        cand_file = cand_dir / filename
        ok, _, jdata = validate_loop_checkpoint(
            cand_file,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            expected_sidecar_size=expected_sidecar_size,
            expected_sidecar_sha256=expected_sidecar_sha256,
        )
        if ok:
            return Path(os.path.abspath(str(cand_file))), jdata

    for hub_repo_dir in _dedupe_paths(hub_candidates):
        for snap in _hf_hub_snapshot_candidates(hub_repo_dir, preferred_rev=revision):
            cand_file = snap / filename
            ok, _, jdata = validate_loop_checkpoint(
                cand_file,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                expected_sidecar_size=expected_sidecar_size,
                expected_sidecar_sha256=expected_sidecar_sha256,
            )
            if ok:
                return Path(os.path.abspath(str(cand_file))), jdata

    return None, None


def default_staging_dir(
    repo_id: str,
    *,
    loop_cache_dir: str | None = None,
    weights_dir: str | None = None,
    model_path: str | None = None,
    repo_root: str | None = None,
) -> Path:
    owner, repo = repo_id.split("/", 1)
    slug = f"{owner}--{repo}"

    env_loop_cache = os.environ.get("QWEN4_LOOP_CACHE_DIR", "").strip()
    cache_dir_eff = loop_cache_dir if loop_cache_dir else env_loop_cache
    if cache_dir_eff:
        return Path(os.path.abspath(str(Path(cache_dir_eff).expanduser() / slug)))

    if weights_dir:
        return Path(os.path.abspath(str(Path(weights_dir).expanduser() / "loops" / slug)))

    if repo_root:
        rw = Path(os.path.abspath(str(Path(repo_root).expanduser() / "weights")))
        if rw.is_dir() and os.access(rw, os.W_OK):
            return rw / "loops" / slug

    model_dir = _real_model_dir(model_path)
    if model_dir is not None and model_dir.is_dir() and os.access(model_dir, os.W_OK):
        return model_dir / "loops" / slug

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    home_dir = os.environ.get("HOME", "").strip()
    base_home = Path(home_dir).expanduser() if home_dir else Path.home()
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else base_home / ".cache"
    return Path(os.path.abspath(str(cache_base / "qwen4-basalt" / "loops" / slug)))


def _candidate_venvs(
    *,
    basalt_bin: str | None = None,
    repo_root: str | None = None,
    target_dir: str | None = None,
) -> list[Path]:
    venvs: list[Path] = []
    if target_dir:
        venvs.append(Path(target_dir).expanduser() / ".venv")
    if basalt_bin:
        bp = Path(basalt_bin).expanduser()
        bdir = Path(os.path.abspath(str(bp))).parent
        venvs.append(bdir / ".venv")
        if bdir.name == "bin":
            venvs.append(bdir.parent / ".venv")
    if repo_root:
        venvs.append(Path(repo_root).expanduser() / "basalt" / ".venv")
    return _dedupe_paths(venvs)


def find_hf_cli(
    *,
    basalt_bin: str | None = None,
    repo_root: str | None = None,
    target_dir: str | None = None,
) -> str | None:
    override = os.environ.get("QWEN4_HF_CLI", "").strip()
    if override:
        return override
    for name in ("hf", "huggingface-cli"):
        found = shutil.which(name)
        if found:
            return found
    for venv in _candidate_venvs(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir):
        for name in ("hf", "huggingface-cli"):
            cand = venv / "bin" / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def _download_via_python_hf_hub(
    repo_id: str,
    files: tuple[str, str],
    dest_dir: Path,
    *,
    revision: str | None = None,
    basalt_bin: str | None = None,
    repo_root: str | None = None,
    target_dir: str | None = None,
) -> bool:
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except ImportError:
        hf_hub_download = None

    if hf_hub_download is not None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {"repo_id": repo_id, "local_dir": str(dest_dir)}
        if revision:
            kwargs["revision"] = revision
        with contextlib.redirect_stdout(sys.stderr):
            for fname in files:
                hf_hub_download(filename=fname, **kwargs)
        return True

    script = (
        "import sys; from huggingface_hub import hf_hub_download; "
        "repo, dest, rev, f1, f2 = sys.argv[1:6]; "
        "kw = {'repo_id': repo, 'local_dir': dest}; "
        "kw.update({'revision': rev} if rev else {}); "
        "[hf_hub_download(filename=f, **kw) for f in (f1, f2)]"
    )
    for venv in _candidate_venvs(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir):
        py = venv / "bin" / "python"
        if py.is_file() and os.access(py, os.X_OK):
            dest_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [str(py), "-c", script, repo_id, str(dest_dir), revision or "", files[0], files[1]],
                stdout=sys.stderr,
                check=False,
            )
            if proc.returncode == 0:
                return True
    return False


def download_hf_loop_adapter(
    parsed: ParsedLoopAdapterSpec,
    dest_dir: Path,
    *,
    basalt_bin: str | None = None,
    repo_root: str | None = None,
    target_dir: str | None = None,
) -> dict[str, Any] | None:
    assert parsed.repo_id is not None and parsed.filename is not None and parsed.sidecar_filename is not None
    files = (parsed.filename, parsed.sidecar_filename)
    hf_cli = find_hf_cli(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir)
    if hf_cli is not None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        cmd = [hf_cli, "download", parsed.repo_id, *files]
        if parsed.revision:
            cmd.extend(["--revision", parsed.revision])
        cmd.extend(["--local-dir", str(dest_dir)])
        print(f"[loop] Downloading {parsed.repo_id} -> {dest_dir}", file=sys.stderr)
        proc = subprocess.run(cmd, stdout=sys.stderr, check=False)
        if proc.returncode != 0:
            raise LoopDownloadError(
                f"Failed to download loop adapter {parsed.repo_id} via {hf_cli} (exit {proc.returncode})."
            )
    else:
        ok = _download_via_python_hf_hub(
            parsed.repo_id,
            files,
            dest_dir,
            revision=parsed.revision,
            basalt_bin=basalt_bin,
            repo_root=repo_root,
            target_dir=target_dir,
        )
        if not ok:
            rev_hint = f"--revision {parsed.revision} " if parsed.revision else ""
            raise LoopDownloadError(
                f"Cannot download loop adapter {parsed.repo_id}: 'hf' / 'huggingface-cli' and python "
                "'huggingface_hub' were not found. Install huggingface_hub or download manually:\n"
                f"  hf download {parsed.repo_id} {files[0]} {files[1]} {rev_hint}--local-dir {dest_dir}"
            )

    ckpt_path = dest_dir / parsed.filename
    ok, err, jdata = validate_loop_checkpoint(
        ckpt_path,
        expected_size=parsed.size_bytes,
        expected_sha256=parsed.sha256,
        expected_sidecar_size=parsed.sidecar_size_bytes,
        expected_sidecar_sha256=parsed.sidecar_sha256,
    )
    if not ok:
        raise LoopDownloadError(f"Downloaded loop adapter failed verification: {err}")
    return jdata


def _is_json_omega_zero(jdata: dict[str, Any] | None) -> bool:
    if not isinstance(jdata, dict):
        return False
    lc = jdata.get("loop_config")
    if not isinstance(lc, dict):
        return False
    val = lc.get("loop_cd_omega")
    return isinstance(val, (int, float)) and not isinstance(val, bool) and float(val) == 0.0


def _build_start_flags(
    parsed: ParsedLoopAdapterSpec | None,
    resolved_path: str | None,
    passes: int | None,
    cd_omega: str | None,
    cd_omega_explicit: bool,
    cd_ref: str | None,
    loopcd_mode: str,
) -> list[str]:
    flags: list[str] = []
    if parsed is not None and parsed.kind != "off":
        if parsed.kind == "preset" and parsed.preset == DEFAULT_LOOP_PRESET:
            flags.append("--looped")
        elif parsed.kind == "local":
            flags.extend(["--loop-adapter", resolved_path or os.path.abspath(os.path.expanduser(parsed.target))])
        else:
            flags.extend(["--loop-adapter", parsed.target])
        if passes is not None and passes != DEFAULT_LOOP_PASSES:
            flags.extend(["--loop-passes", str(passes)])
        if cd_omega is not None and (cd_omega_explicit or float(cd_omega) != 0.0):
            flags.extend(["--loop-cd-omega", cd_omega])
        if cd_ref is not None:
            flags.extend(["--loop-cd-ref", cd_ref])
    if loopcd_mode != "off":
        flags.extend(["--loopcd-mode", loopcd_mode])
    return flags


def resolve_loop_config(
    *,
    looped: bool = False,
    adapter_spec: str | None = None,
    passes_raw: str | None = None,
    cd_omega_raw: str | None = None,
    cd_ref_raw: str | None = None,
    loopcd_mode_raw: str | None = None,
    mode: str = "start",
    repo_root: str | None = None,
    model_path: str | None = None,
    weights_dir: str | None = None,
    target_dir: str | None = None,
    basalt_bin: str | None = None,
    loop_cache_dir: str | None = None,
    download: bool = False,
    dry_run: bool = False,
    quiet: bool = False,
) -> ResolvedLoopConfig:
    """Parse, validate, and resolve optional looped adapter and LoopCD settings."""
    loopcd_mode = parse_loopcd_mode(loopcd_mode_raw) if loopcd_mode_raw is not None and loopcd_mode_raw != "" else "off"

    effective_raw = adapter_spec
    if (effective_raw is None or effective_raw == "") and looped:
        effective_raw = DEFAULT_LOOP_PRESET

    parsed: ParsedLoopAdapterSpec | None = None
    if effective_raw is not None and effective_raw != "":
        parsed = parse_loop_adapter_spec(effective_raw)

    adapter_enabled = parsed is not None and parsed.kind != "off"
    if not adapter_enabled:
        if passes_raw is not None and passes_raw != "":
            raise LoopSpecError("--loop-passes requires --looped or --loop-adapter")
        if cd_omega_raw is not None and cd_omega_raw != "":
            raise LoopSpecError("--loop-cd-omega requires --looped or --loop-adapter")
        if cd_ref_raw is not None and cd_ref_raw != "":
            raise LoopSpecError("--loop-cd-ref requires --looped or --loop-adapter")
        basalt_loopcd_args = ["--loopcd-mode", loopcd_mode] if loopcd_mode != "off" else []
        start_flags = _build_start_flags(None, None, None, None, False, None, loopcd_mode)
        return ResolvedLoopConfig(
            adapter_enabled=False,
            adapter_raw=effective_raw,
            adapter_kind="off" if parsed is not None else None,
            preset=None,
            repo_id=None,
            revision=None,
            filename=None,
            sidecar_filename=None,
            adapter_path=None,
            source=None,
            passes=None,
            cd_omega=None,
            cd_omega_explicit=False,
            cd_ref=None,
            json_omega_zero=False,
            loopcd_mode=loopcd_mode,
            basalt_loop_args=[],
            basalt_loopcd_args=basalt_loopcd_args,
            start_flags=start_flags,
        )

    assert parsed is not None
    passes = (
        parse_loop_passes(passes_raw)
        if passes_raw is not None and passes_raw != ""
        else DEFAULT_LOOP_PASSES
    )
    cd_omega_explicit = cd_omega_raw is not None and cd_omega_raw != ""
    cd_omega = parse_loop_cd_omega(cd_omega_raw) if cd_omega_explicit else DEFAULT_LOOP_CD_OMEGA
    cd_ref = parse_loop_cd_ref(cd_ref_raw) if cd_ref_raw is not None and cd_ref_raw != "" else None

    if float(cd_omega) != 0.0 and not quiet:
        print(
            f"[loop] WARNING: --loop-cd-omega={cd_omega} is non-zero; untrained non-zero omega regresses "
            "adversarial flaw-checking (Proofs25: 44% -> 24% at omega=0.15). Default 0.0 (OFF) is the safe setting.",
            file=sys.stderr,
        )

    basalt_loopcd_args = ["--loopcd-mode", loopcd_mode] if loopcd_mode != "off" else []

    if parsed.kind == "local":
        abs_path = Path(os.path.abspath(str(Path(parsed.target).expanduser())))
        ok, err, jdata = validate_loop_checkpoint(abs_path)
        if not ok:
            if dry_run:
                if not quiet:
                    print(f"[loop] (dry-run) local checkpoint incomplete or missing yet: {err}", file=sys.stderr)
            else:
                raise LoopSpecError(err)
        elif not quiet:
            print(f"[loop] {parsed.raw} -> local {abs_path} (T={passes}, omega={cd_omega})", file=sys.stderr)

        basalt_loop_args = [
            "--loop-adapter",
            str(abs_path),
            "--loop-passes",
            str(passes),
            "--loop-cd-omega",
            cd_omega,
        ]
        if cd_ref is not None:
            basalt_loop_args.extend(["--loop-cd-ref", cd_ref])

        start_flags = _build_start_flags(
            parsed, str(abs_path), passes, cd_omega, cd_omega_explicit, cd_ref, loopcd_mode
        )
        return ResolvedLoopConfig(
            adapter_enabled=True,
            adapter_raw=parsed.raw,
            adapter_kind=parsed.kind,
            preset=None,
            repo_id=None,
            revision=None,
            filename=None,
            sidecar_filename=None,
            adapter_path=str(abs_path),
            source="local",
            passes=passes,
            cd_omega=cd_omega,
            cd_omega_explicit=cd_omega_explicit,
            cd_ref=cd_ref,
            json_omega_zero=_is_json_omega_zero(jdata),
            loopcd_mode=loopcd_mode,
            basalt_loop_args=basalt_loop_args,
            basalt_loopcd_args=basalt_loopcd_args,
            start_flags=start_flags,
        )

    assert parsed.repo_id is not None and parsed.filename is not None and parsed.sidecar_filename is not None
    label = f"{parsed.preset} ({parsed.repo_id})" if parsed.preset else f"{parsed.repo_id}:{parsed.filename}"
    cached_path, jdata = find_cached_loop_adapter(
        parsed.repo_id,
        parsed.filename,
        revision=parsed.revision,
        expected_size=parsed.size_bytes,
        expected_sha256=parsed.sha256,
        expected_sidecar_size=parsed.sidecar_size_bytes,
        expected_sidecar_sha256=parsed.sidecar_sha256,
        loop_cache_dir=loop_cache_dir,
        weights_dir=weights_dir,
        model_path=model_path,
        repo_root=repo_root,
    )

    if cached_path is not None:
        if not quiet:
            print(f"[loop] {label} -> cached {cached_path} (T={passes}, omega={cd_omega})", file=sys.stderr)
        resolved_path = str(cached_path)
        source = "cached"
    else:
        staging_dir = default_staging_dir(
            parsed.repo_id,
            loop_cache_dir=loop_cache_dir,
            weights_dir=weights_dir,
            model_path=model_path,
            repo_root=repo_root,
        )
        ckpt_dest = staging_dir / parsed.filename
        resolved_path = str(ckpt_dest)
        if download:
            if dry_run:
                hf_disp = find_hf_cli(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir) or "hf"
                rev_arg = f"--revision {parsed.revision} " if parsed.revision else ""
                if not quiet:
                    print(
                        f"[loop] {label} -> not cached; would run: {hf_disp} download {parsed.repo_id} "
                        f"{parsed.filename} {parsed.sidecar_filename} {rev_arg}--local-dir {staging_dir} "
                        f"(T={passes}, omega={cd_omega})",
                        file=sys.stderr,
                    )
                source = "planned_download"
                jdata = None
            else:
                jdata = download_hf_loop_adapter(
                    parsed,
                    staging_dir,
                    basalt_bin=basalt_bin,
                    repo_root=repo_root,
                    target_dir=target_dir,
                )
                source = "downloaded"
        else:
            rev_arg = f"--revision {parsed.revision} " if parsed.revision else ""
            if not quiet:
                print(f"[loop] {label} -> not cached locally ({mode} mode).", file=sys.stderr)
                print(
                    f"[loop]   Download now: hf download {parsed.repo_id} "
                    f"{parsed.filename} {parsed.sidecar_filename} {rev_arg}--local-dir {staging_dir}",
                    file=sys.stderr,
                )
                print("[loop]   (or tools/start.sh --looped will auto-download on launch)", file=sys.stderr)
            source = "missing_not_downloaded"
            jdata = None

    basalt_loop_args = [
        "--loop-adapter",
        resolved_path,
        "--loop-passes",
        str(passes),
        "--loop-cd-omega",
        cd_omega,
    ]
    if cd_ref is not None:
        basalt_loop_args.extend(["--loop-cd-ref", cd_ref])

    start_flags = _build_start_flags(
        parsed, resolved_path, passes, cd_omega, cd_omega_explicit, cd_ref, loopcd_mode
    )
    return ResolvedLoopConfig(
        adapter_enabled=True,
        adapter_raw=parsed.raw,
        adapter_kind=parsed.kind,
        preset=parsed.preset,
        repo_id=parsed.repo_id,
        revision=parsed.revision,
        filename=parsed.filename,
        sidecar_filename=parsed.sidecar_filename,
        adapter_path=resolved_path,
        source=source,
        passes=passes,
        cd_omega=cd_omega,
        cd_omega_explicit=cd_omega_explicit,
        cd_ref=cd_ref,
        json_omega_zero=_is_json_omega_zero(jdata),
        loopcd_mode=loopcd_mode,
        basalt_loop_args=basalt_loop_args,
        basalt_loopcd_args=basalt_loopcd_args,
        start_flags=start_flags,
    )


def format_shell_assignments(cfg: ResolvedLoopConfig) -> str:
    loop_expr = " ".join(shlex.quote(tok) for tok in cfg.basalt_loop_args)
    loopcd_expr = " ".join(shlex.quote(tok) for tok in cfg.basalt_loopcd_args)
    start_expr = " ".join(shlex.quote(tok) for tok in cfg.start_flags)
    return (
        f"RESOLVED_LOOP_ARGS=({loop_expr})\n"
        f"RESOLVED_LOOPCD_ARGS=({loopcd_expr})\n"
        f"RESOLVED_LOOP_START_FLAGS=({start_expr})\n"
        f"RESOLVED_LOOP_CD_OMEGA_EXPLICIT={'1' if cfg.cd_omega_explicit else '0'}\n"
        f"RESOLVED_LOOP_JSON_OMEGA_ZERO={'1' if cfg.json_omega_zero else '0'}\n"
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Resolve optional Looped Qwen4 adapter presets, HF repos, local checkpoints, and LoopCD flags."
    )
    ap.add_argument("--mode", choices=("start", "install"), default="start")
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--target-dir", default=None)
    ap.add_argument("--basalt-bin", default=None)
    ap.add_argument("--loop-cache-dir", default=None)
    ap.add_argument("--looped", action="store_true")
    ap.add_argument("--loop-adapter", default=None)
    ap.add_argument("--loop-passes", default=None)
    ap.add_argument("--loop-cd-omega", default=None)
    ap.add_argument("--loop-cd-ref", default=None)
    ap.add_argument("--loopcd-mode", default=None)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", action="store_true", help="Emit bash array assignments")
    ap.add_argument("--json", action="store_true", help="Emit resolved config as JSON")
    ap.add_argument("--list-presets", action="store_true", help="List built-in loop adapter presets and exit")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.list_presets:
        if args.json:
            print(json.dumps(LOOP_PRESETS, indent=2))
        else:
            for name, info in LOOP_PRESETS.items():
                print(
                    f"{name:10s} ({info['badge']}, {info['license']}) -> "
                    f"{info['repo_id']}@{info['revision'][:10]} ({info['filename']}) | {info['summary']}"
                )
        return 0

    try:
        cfg = resolve_loop_config(
            looped=args.looped,
            adapter_spec=args.loop_adapter,
            passes_raw=args.loop_passes,
            cd_omega_raw=args.loop_cd_omega,
            cd_ref_raw=args.loop_cd_ref,
            loopcd_mode_raw=args.loopcd_mode,
            mode=args.mode,
            repo_root=args.repo_root,
            model_path=args.model,
            weights_dir=args.weights_dir,
            target_dir=args.target_dir,
            basalt_bin=args.basalt_bin,
            loop_cache_dir=args.loop_cache_dir,
            download=args.download,
            dry_run=args.dry_run,
            quiet=args.quiet,
        )
    except LoopSpecError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LoopDownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.shell:
        sys.stdout.write(format_shell_assignments(cfg))
    elif args.json:
        print(json.dumps(asdict(cfg), indent=2))
    else:
        for tok in [*cfg.basalt_loop_args, *cfg.basalt_loopcd_args]:
            print(tok)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
