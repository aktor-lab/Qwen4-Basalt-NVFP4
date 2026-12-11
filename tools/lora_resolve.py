#!/usr/bin/env python3
"""Optional harness LoRA preset/cache resolver and PEFT downloader for Qwen4-Basalt-NVFP4.

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REQUIRED_PEFT_FILES = ("adapter_config.json", "adapter_model.safetensors")

LORA_PRESETS: dict[str, dict[str, str]] = {
    "omp": {
        "repo_id": "wolfiesch/Qwen4-35B-A3B-omp-v3-lora",
        "author": "wolfiesch",
        "default_scale": "1.0",
        "badge": "opt-in experimental",
        "summary": (
            "Opt-in OMP (oh-my-pi) coding-agent adapter by wolfiesch: verified +16.67 pp accuracy lift "
            "and 2.02x speedup inside OMP (Q6_K->Q8_0 load merge, 0% decode overhead)"
        ),
    },
    "hermes": {
        "repo_id": "harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview",
        "author": "harness-hub",
        "default_scale": "1.0",
        "badge": "opt-in experimental",
        "summary": (
            "Opt-in Hermes Agent adaptation / latency-reduction adapter by harness-hub "
            "(Q6_K->Q8_0 load merge, 0% decode overhead)"
        ),
    },
}

_FLOAT_SCALE_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


class LoraSpecError(ValueError):
    """Invalid --lora specification or incomplete local PEFT adapter directory."""


class LoraDownloadError(RuntimeError):
    """Failure locating hf/huggingface_hub or downloading adapter files."""


@dataclass(frozen=True)
class ParsedLoraSpec:
    kind: str  # "off" | "preset" | "hf_repo" | "local"
    raw: str
    target: str
    scale: str
    preset: str | None = None
    repo_id: str | None = None


@dataclass(frozen=True)
class ResolvedLoraEntry:
    raw: str
    kind: str
    target: str
    scale: str
    preset: str | None
    repo_id: str | None
    adapter_dir: str | None
    source: str  # "cached" | "downloaded" | "planned_download" | "missing_not_downloaded" | "local"
    basalt_arg: str | None
    start_flag_value: str | None


def is_valid_peft_dir(path: Path) -> bool:
    """Return True only if path is a directory containing both PEFT adapter files."""
    if not path.is_dir():
        return False
    return all((path / fname).is_file() for fname in REQUIRED_PEFT_FILES)


def missing_peft_files(path: Path) -> list[str]:
    return [fname for fname in REQUIRED_PEFT_FILES if not (path / fname).is_file()]


def _is_valid_scale_text(scale_str: str) -> bool:
    if not scale_str or scale_str != scale_str.strip():
        return False
    if not _FLOAT_SCALE_RE.fullmatch(scale_str):
        return False
    try:
        value = float(scale_str)
    except ValueError:
        return False
    return math.isfinite(value)


def _looks_like_local_path(target: str) -> bool:
    if target in {".", "..", "~"}:
        return True
    if target.startswith(("/", "./", "../", "~/")):
        return True
    if "\\" in target or ":" in target:
        return True
    return Path(target).expanduser().exists()


def _format_supported_specs() -> str:
    presets = ", ".join(LORA_PRESETS.keys())
    return (
        f"built-in presets ({presets}), Hugging Face repo (<owner>/<repo>[:scale]), "
        "local PEFT dir (<dir>[:scale]), or 'off'"
    )


def parse_lora_spec(raw: str) -> ParsedLoraSpec:
    """Parse a single --lora specification into preset, HF repo, local path, or off."""
    if not raw or not raw.strip():
        raise LoraSpecError(f"empty --lora specification; expected {_format_supported_specs()}")

    stripped = raw.strip()
    if stripped.lower() in {"off", "none"} and "/" not in raw and "\\" not in raw and ":" not in raw:
        return ParsedLoraSpec(kind="off", raw=raw, target="", scale="1.0")

    colon = raw.rfind(":")
    target = raw
    scale = "1.0"
    if colon != -1:
        if colon == 0:
            raise LoraSpecError(f"empty adapter target before ':' in {raw!r}")
        after = raw[colon + 1 :]
        slash_after = "/" in after or "\\" in after
        bare_drive = colon == 1 and len(raw) == 2 and raw[0].isalpha()
        if not slash_after and not bare_drive:
            if not after:
                raise LoraSpecError(f"empty scale after ':' in {raw!r} (expected TARGET[:SCALE])")
            if _is_valid_scale_text(after):
                target = raw[:colon]
                scale = after
            elif Path(raw).expanduser().exists():
                target = raw
                scale = "1.0"
            else:
                raise LoraSpecError(
                    f"invalid scale {after!r} in {raw!r}; expected finite number after ':'"
                )

    if not target or not target.strip() or target != target.strip():
        raise LoraSpecError(f"invalid adapter target in {raw!r}; expected {_format_supported_specs()}")

    if not _looks_like_local_path(target) and "/" not in target and "\\" not in target:
        preset_key = target.lower()
        if preset_key in LORA_PRESETS:
            preset_info = LORA_PRESETS[preset_key]
            final_scale = scale if colon != -1 and target != raw else preset_info["default_scale"]
            return ParsedLoraSpec(
                kind="preset",
                raw=raw,
                target=preset_key,
                scale=final_scale,
                preset=preset_key,
                repo_id=preset_info["repo_id"],
            )
        raise LoraSpecError(f"unknown LoRA preset {target!r}; expected {_format_supported_specs()}")

    if _looks_like_local_path(target):
        return ParsedLoraSpec(kind="local", raw=raw, target=target, scale=scale)

    if _HF_REPO_RE.fullmatch(target):
        owner, repo = target.split("/", 1)
        if owner in {".", ".."} or repo in {".", ".."}:
            raise LoraSpecError(f"invalid Hugging Face repo ID {target!r}")
        return ParsedLoraSpec(kind="hf_repo", raw=raw, target=target, scale=scale, repo_id=target)

    raise LoraSpecError(f"unrecognized --lora value {raw!r}; expected {_format_supported_specs()}")


def _dedupe_paths(candidates: list[Path]) -> list[Path]:
    seen: set[str] = set()
    unique: list[Path] = []
    for cand in candidates:
        key = os.path.abspath(os.path.expanduser(str(cand)))
        if key not in seen:
            seen.add(key)
            unique.append(Path(key))
    return unique


def _hf_hub_snapshot_candidates(repo_cache_dir: Path) -> list[Path]:
    snapshots_dir = repo_cache_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return []

    ordered: list[Path] = []
    seen_names: set[str] = set()
    ref_main = repo_cache_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            rev = ref_main.read_text(encoding="utf-8").strip()
        except OSError:
            rev = ""
        if rev:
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


def _user_lora_roots_from_env() -> list[Path]:
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    home_dir = os.environ.get("HOME", "").strip()
    base_home = Path(home_dir).expanduser() if home_dir else Path.home()
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else base_home / ".cache"
    return _dedupe_paths(
        [
            cache_base / "qwen4-basalt" / "loras",
            base_home / "models" / "loras",
            base_home / "models",
        ]
    )


def _real_model_dir(model_path: str | None) -> Path | None:
    if not model_path:
        return None
    if model_path.startswith("<") and model_path.endswith(">"):
        return None
    p = Path(model_path).expanduser()
    parent = Path(os.path.abspath(str(p))).parent
    return parent


def find_cached_hf_adapter(
    repo_id: str,
    *,
    lora_cache_dir: str | None = None,
    weights_dir: str | None = None,
    model_path: str | None = None,
    repo_root: str | None = None,
) -> Path | None:
    """Search local staging dirs and HF Hub snapshot caches for a complete PEFT adapter."""
    owner, repo = repo_id.split("/", 1)
    slug = f"{owner}--{repo}"
    hub_dir_name = f"models--{owner}--{repo}"

    direct_candidates: list[Path] = []
    hub_candidates: list[Path] = []

    env_lora_cache = os.environ.get("QWEN4_LORA_CACHE_DIR", "").strip()
    cache_dir_eff = lora_cache_dir if lora_cache_dir else env_lora_cache
    if cache_dir_eff:
        cd = Path(cache_dir_eff).expanduser()
        direct_candidates.extend([cd / slug, cd / repo])
        hub_candidates.append(cd / hub_dir_name)

    if weights_dir:
        wd = Path(weights_dir).expanduser()
        direct_candidates.extend([wd / "loras" / slug, wd / slug, wd / "loras" / repo, wd / repo])

    override_roots = os.environ.get("QWEN4_DISCOVERY_ROOTS", "").strip()
    if override_roots:
        for raw_root in override_roots.split(os.pathsep):
            if not raw_root:
                continue
            r = Path(raw_root).expanduser()
            direct_candidates.extend([r / "loras" / slug, r / slug, r / "loras" / repo, r / repo, r / owner / repo])
            hub_candidates.append(r / hub_dir_name)
    else:
        model_dir = _real_model_dir(model_path)
        if model_dir is not None:
            direct_candidates.extend(
                [
                    model_dir / "loras" / slug,
                    model_dir / slug,
                    model_dir.parent / "loras" / slug,
                    model_dir.parent / slug,
                ]
            )
        if repo_root:
            rr = Path(repo_root).expanduser()
            direct_candidates.extend(
                [
                    rr / "weights" / "loras" / slug,
                    rr / "weights" / slug,
                    rr / "models" / "loras" / slug,
                    rr / "models" / slug,
                ]
            )
        for ur in _user_lora_roots_from_env():
            direct_candidates.extend([ur / slug, ur / repo])
        for hub_root in _hf_hub_roots_from_env():
            hub_candidates.append(hub_root / hub_dir_name)

    for cand in _dedupe_paths(direct_candidates):
        if is_valid_peft_dir(cand):
            return Path(os.path.abspath(str(cand)))

    for hub_repo_dir in _dedupe_paths(hub_candidates):
        for snap in _hf_hub_snapshot_candidates(hub_repo_dir):
            if is_valid_peft_dir(snap):
                return Path(os.path.abspath(str(snap)))

    return None


def default_staging_dir(
    repo_id: str,
    *,
    lora_cache_dir: str | None = None,
    weights_dir: str | None = None,
    model_path: str | None = None,
    repo_root: str | None = None,
) -> Path:
    owner, repo = repo_id.split("/", 1)
    slug = f"{owner}--{repo}"

    env_lora_cache = os.environ.get("QWEN4_LORA_CACHE_DIR", "").strip()
    cache_dir_eff = lora_cache_dir if lora_cache_dir else env_lora_cache
    if cache_dir_eff:
        return Path(os.path.abspath(str(Path(cache_dir_eff).expanduser() / slug)))

    if weights_dir:
        return Path(os.path.abspath(str(Path(weights_dir).expanduser() / "loras" / slug)))

    if repo_root:
        rw = Path(os.path.abspath(str(Path(repo_root).expanduser() / "weights")))
        if rw.is_dir() and os.access(rw, os.W_OK):
            return rw / "loras" / slug

    model_dir = _real_model_dir(model_path)
    if model_dir is not None and model_dir.is_dir() and os.access(model_dir, os.W_OK):
        return model_dir / "loras" / slug

    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    home_dir = os.environ.get("HOME", "").strip()
    base_home = Path(home_dir).expanduser() if home_dir else Path.home()
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else base_home / ".cache"
    return Path(os.path.abspath(str(cache_base / "qwen4-basalt" / "loras" / slug)))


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
    dest_dir: Path,
    *,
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
        with contextlib.redirect_stdout(sys.stderr):
            for fname in REQUIRED_PEFT_FILES:
                hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(dest_dir))
        return True

    script = (
        "import sys; from huggingface_hub import hf_hub_download; "
        "repo, dest = sys.argv[1], sys.argv[2]; "
        "[hf_hub_download(repo_id=repo, filename=f, local_dir=dest) "
        "for f in ('adapter_config.json', 'adapter_model.safetensors')]"
    )
    for venv in _candidate_venvs(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir):
        py = venv / "bin" / "python"
        if py.is_file() and os.access(py, os.X_OK):
            dest_dir.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run([str(py), "-c", script, repo_id, str(dest_dir)], stdout=sys.stderr, check=False)
            if proc.returncode == 0 and is_valid_peft_dir(dest_dir):
                return True
    return False


def download_hf_adapter(
    repo_id: str,
    dest_dir: Path,
    *,
    basalt_bin: str | None = None,
    repo_root: str | None = None,
    target_dir: str | None = None,
) -> None:
    hf_cli = find_hf_cli(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir)
    if hf_cli is not None:
        dest_dir.mkdir(parents=True, exist_ok=True)
        cmd = [hf_cli, "download", repo_id, *REQUIRED_PEFT_FILES, "--local-dir", str(dest_dir)]
        print(f"[lora] Downloading {repo_id} -> {dest_dir}", file=sys.stderr)
        proc = subprocess.run(cmd, stdout=sys.stderr, check=False)
        if proc.returncode != 0:
            raise LoraDownloadError(
                f"Failed to download LoRA adapter {repo_id} via {hf_cli} (exit {proc.returncode})."
            )
    else:
        ok = _download_via_python_hf_hub(
            repo_id,
            dest_dir,
            basalt_bin=basalt_bin,
            repo_root=repo_root,
            target_dir=target_dir,
        )
        if not ok:
            raise LoraDownloadError(
                f"Cannot download LoRA adapter {repo_id}: 'hf' / 'huggingface-cli' and python "
                "'huggingface_hub' were not found. Install huggingface_hub or download manually:\n"
                f"  hf download {repo_id} adapter_config.json adapter_model.safetensors --local-dir {dest_dir}"
            )

    missing = missing_peft_files(dest_dir)
    if missing:
        raise LoraDownloadError(
            f"Downloaded LoRA directory {dest_dir} for {repo_id} is incomplete (missing: {', '.join(missing)})."
        )


def _start_flag_value(parsed: ParsedLoraSpec, resolved_dir: str | None) -> str:
    if parsed.kind in {"preset", "hf_repo"}:
        base = parsed.preset if parsed.kind == "preset" and parsed.preset else parsed.target
    else:
        base = resolved_dir if resolved_dir is not None else os.path.abspath(os.path.expanduser(parsed.target))
    if parsed.scale == "1.0" and ":" not in parsed.raw:
        return base
    return f"{base}:{parsed.scale}"


def resolve_lora_specs(
    raw_specs: list[str],
    *,
    mode: str = "start",
    repo_root: str | None = None,
    model_path: str | None = None,
    weights_dir: str | None = None,
    target_dir: str | None = None,
    basalt_bin: str | None = None,
    lora_cache_dir: str | None = None,
    download: bool = False,
    dry_run: bool = False,
    quiet: bool = False,
) -> list[ResolvedLoraEntry]:
    """Parse and resolve repeatable --lora specs in order, honoring 'off'/'none' resets."""
    parsed_list: list[ParsedLoraSpec] = []
    for raw in raw_specs:
        parsed = parse_lora_spec(raw)
        if parsed.kind == "off":
            parsed_list.clear()
            continue
        parsed_list.append(parsed)

    resolved: list[ResolvedLoraEntry] = []
    for parsed in parsed_list:
        if parsed.kind == "local":
            abs_dir = Path(os.path.abspath(str(Path(parsed.target).expanduser())))
            missing = missing_peft_files(abs_dir)
            if missing:
                if dry_run:
                    if not quiet:
                        print(
                            f"[lora] (dry-run) local adapter directory not found or incomplete yet: "
                            f"{abs_dir} (needs {', '.join(missing)})",
                            file=sys.stderr,
                        )
                else:
                    raise LoraSpecError(
                        f"local LoRA directory {abs_dir} is missing required PEFT file(s): {', '.join(missing)}"
                    )
            else:
                if not quiet:
                    print(f"[lora] {parsed.raw} -> local {abs_dir} (scale {parsed.scale})", file=sys.stderr)
            resolved.append(
                ResolvedLoraEntry(
                    raw=parsed.raw,
                    kind=parsed.kind,
                    target=parsed.target,
                    scale=parsed.scale,
                    preset=None,
                    repo_id=None,
                    adapter_dir=str(abs_dir),
                    source="local",
                    basalt_arg=f"{abs_dir}:{parsed.scale}",
                    start_flag_value=_start_flag_value(parsed, str(abs_dir)),
                )
            )
            continue

        assert parsed.repo_id is not None
        label = f"{parsed.preset} ({parsed.repo_id})" if parsed.preset else parsed.repo_id
        cached = find_cached_hf_adapter(
            parsed.repo_id,
            lora_cache_dir=lora_cache_dir,
            weights_dir=weights_dir,
            model_path=model_path,
            repo_root=repo_root,
        )
        if cached is not None:
            if not quiet:
                print(f"[lora] {label} -> cached {cached} (scale {parsed.scale})", file=sys.stderr)
            resolved.append(
                ResolvedLoraEntry(
                    raw=parsed.raw,
                    kind=parsed.kind,
                    target=parsed.target,
                    scale=parsed.scale,
                    preset=parsed.preset,
                    repo_id=parsed.repo_id,
                    adapter_dir=str(cached),
                    source="cached",
                    basalt_arg=f"{cached}:{parsed.scale}",
                    start_flag_value=_start_flag_value(parsed, str(cached)),
                )
            )
            continue

        staging_dir = default_staging_dir(
            parsed.repo_id,
            lora_cache_dir=lora_cache_dir,
            weights_dir=weights_dir,
            model_path=model_path,
            repo_root=repo_root,
        )
        if download:
            if dry_run:
                hf_disp = (
                    find_hf_cli(basalt_bin=basalt_bin, repo_root=repo_root, target_dir=target_dir) or "hf"
                )
                if not quiet:
                    print(
                        f"[lora] {label} -> not cached; would run: {hf_disp} download {parsed.repo_id} "
                        f"adapter_config.json adapter_model.safetensors --local-dir {staging_dir} "
                        f"(scale {parsed.scale})",
                        file=sys.stderr,
                    )
                resolved.append(
                    ResolvedLoraEntry(
                        raw=parsed.raw,
                        kind=parsed.kind,
                        target=parsed.target,
                        scale=parsed.scale,
                        preset=parsed.preset,
                        repo_id=parsed.repo_id,
                        adapter_dir=str(staging_dir),
                        source="planned_download",
                        basalt_arg=f"{staging_dir}:{parsed.scale}",
                        start_flag_value=_start_flag_value(parsed, str(staging_dir)),
                    )
                )
            else:
                download_hf_adapter(
                    parsed.repo_id,
                    staging_dir,
                    basalt_bin=basalt_bin,
                    repo_root=repo_root,
                    target_dir=target_dir,
                )
                resolved.append(
                    ResolvedLoraEntry(
                        raw=parsed.raw,
                        kind=parsed.kind,
                        target=parsed.target,
                        scale=parsed.scale,
                        preset=parsed.preset,
                        repo_id=parsed.repo_id,
                        adapter_dir=str(staging_dir),
                        source="downloaded",
                        basalt_arg=f"{staging_dir}:{parsed.scale}",
                        start_flag_value=_start_flag_value(parsed, str(staging_dir)),
                    )
                )
        else:
            if not quiet:
                print(
                    f"[lora] {label} -> not cached locally ({mode} mode).",
                    file=sys.stderr,
                )
                print(
                    f"[lora]   Download now: hf download {parsed.repo_id} "
                    f"adapter_config.json adapter_model.safetensors --local-dir {staging_dir}",
                    file=sys.stderr,
                )
                print(
                    "[lora]   (or tools/start.sh --lora ... will auto-download on launch)",
                    file=sys.stderr,
                )
            resolved.append(
                ResolvedLoraEntry(
                    raw=parsed.raw,
                    kind=parsed.kind,
                    target=parsed.target,
                    scale=parsed.scale,
                    preset=parsed.preset,
                    repo_id=parsed.repo_id,
                    adapter_dir=str(staging_dir),
                    source="missing_not_downloaded",
                    basalt_arg=f"{staging_dir}:{parsed.scale}",
                    start_flag_value=_start_flag_value(parsed, str(staging_dir)),
                )
            )

    return resolved


def format_shell_assignments(entries: list[ResolvedLoraEntry]) -> str:
    basalt_tokens: list[str] = []
    start_tokens: list[str] = []
    for entry in entries:
        if entry.basalt_arg:
            basalt_tokens.extend(["--lora", entry.basalt_arg])
        if entry.start_flag_value:
            start_tokens.extend(["--lora", entry.start_flag_value])
    basalt_expr = " ".join(shlex.quote(tok) for tok in basalt_tokens)
    start_expr = " ".join(shlex.quote(tok) for tok in start_tokens)
    return f"RESOLVED_LORA_ARGS=({basalt_expr})\nRESOLVED_LORA_START_FLAGS=({start_expr})\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Resolve optional Qwen4 harness LoRA presets, HF repos, and local PEFT dirs."
    )
    ap.add_argument("--mode", choices=("start", "install"), default="start")
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--target-dir", default=None)
    ap.add_argument("--basalt-bin", default=None)
    ap.add_argument("--lora-cache-dir", default=None)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shell", action="store_true", help="Emit bash array assignments")
    ap.add_argument("--json", action="store_true", help="Emit resolved entries as JSON")
    ap.add_argument("--list-presets", action="store_true", help="List built-in LoRA presets and exit")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("specs", nargs="*", help="LoRA specs to resolve")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.list_presets:
        if args.json:
            print(json.dumps(LORA_PRESETS, indent=2))
        else:
            for name, info in LORA_PRESETS.items():
                print(f"{name:8s} ({info['badge']}) -> {info['repo_id']}  |  {info['summary']}")
        return 0

    try:
        entries = resolve_lora_specs(
            args.specs,
            mode=args.mode,
            repo_root=args.repo_root,
            model_path=args.model,
            weights_dir=args.weights_dir,
            target_dir=args.target_dir,
            basalt_bin=args.basalt_bin,
            lora_cache_dir=args.lora_cache_dir,
            download=args.download,
            dry_run=args.dry_run,
            quiet=args.quiet,
        )
    except LoraSpecError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except LoraDownloadError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.shell:
        sys.stdout.write(format_shell_assignments(entries))
    elif args.json:
        print(json.dumps([asdict(e) for e in entries], indent=2))
    else:
        for e in entries:
            if e.basalt_arg:
                print(e.basalt_arg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
