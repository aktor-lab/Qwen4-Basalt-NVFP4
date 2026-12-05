#!/usr/bin/env python3
"""CAS toolchain provenance: record nvcc / host C++ / SM arch per CAS entry and refuse mismatched A/B arms.

Internal run lesson: an sm_120a A/B of 87f04e88 vs parent 20031013 was only valid once the parent was
rebuilt with the candidate's exact toolchain (CUDA 13.4.92 + g++-15). CUDA 13.0/GCC 13 vs CUDA 13.4/GCC 15
arms measure the compiler, not the commit. This module:

  * detect_toolchain()        probes nvcc + host C++ (from CMakeCache.txt when a build dir is given)
  * load_cas_toolchain()      reads the `toolchain` block of a CAS manifest for a binary / dir / manifest / digest
  * compare_toolchains()      field-by-field comparison
  * check_ab_toolchains()     parent vs candidate verdict; refuses mismatches unless allow_mismatch=True

Standalone (non-CAS) binaries without a manifest or without a toolchain block are never refused
(status "unknown"), so legacy paths stay backward-compatible.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

TOOLCHAIN_SCHEMA = "qwen4-cas-toolchain/1"
COMPARE_FIELDS = ("cuda_version", "cxx_id", "cxx_version", "sm_arch")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_RE_NVCC = re.compile(r"release\s+(\d+\.\d+),\s*V(\d+(?:\.\d+)+)", re.IGNORECASE)
_RE_VER = re.compile(r"(\d+(?:\.\d+)+)")

# run_fn(cmd) -> (returncode, stdout)
RunFn = Callable[[list[str]], "tuple[int, str]"]


class ToolchainMismatchError(RuntimeError):
    """Raised when parent/candidate CAS arms were built with different toolchains."""


def _default_run(cmd: list[str]) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=False)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def read_cmake_cache(build_dir: Path | str | None) -> dict[str, str]:
    """Parse <build_dir>/CMakeCache.txt into {VAR: value} (types stripped); missing -> {}."""
    if not build_dir:
        return {}
    cache = Path(build_dir) / "CMakeCache.txt"
    try:
        text = cache.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key, val = line.split("=", 1)
        out[key.split(":", 1)[0].strip()] = val.strip()
    return out


def parse_nvcc_version(text: str) -> dict[str, str | None]:
    m = _RE_NVCC.search(text or "")
    if not m:
        return {"cuda_release": None, "cuda_version": None}
    return {"cuda_release": m.group(1), "cuda_version": m.group(2)}


def parse_cxx_version(version_text: str, dump_version: str = "") -> dict[str, str | None]:
    first = (version_text or "").strip().splitlines()[0] if (version_text or "").strip() else ""
    low = first.lower()
    if "clang" in low:
        cxx_id = "Clang"
    elif first:
        cxx_id = "GNU"
    else:
        cxx_id = None
    ver = None
    dm = _RE_VER.search((dump_version or "").strip())
    if dm:
        ver = dm.group(1)
    else:
        vm = None
        for vm in _RE_VER.finditer(first):
            pass
        ver = vm.group(1) if vm else None
    return {"cxx_id": cxx_id, "cxx_version": ver, "cxx_major": ver.split(".")[0] if ver else None}


def detect_toolchain(
    sm_arch: str | None,
    *,
    build_dir: Path | str | None = None,
    nvcc: str | None = None,
    cxx: str | None = None,
    run_fn: RunFn | None = None,
) -> dict[str, Any]:
    """Probe nvcc + host C++ versions. Compilers come from CMakeCache.txt when build_dir is configured."""
    run = run_fn or _default_run
    cache = read_cmake_cache(build_dir)
    source = "cmake-cache" if cache else "env"
    nvcc_path = (
        nvcc
        or cache.get("CMAKE_CUDA_COMPILER")
        or os.environ.get("CUDACXX")
        or shutil.which("nvcc")
        or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else None)
    )
    cxx_path = (
        cxx
        or cache.get("CMAKE_CUDA_HOST_COMPILER")
        or cache.get("CMAKE_CXX_COMPILER")
        or os.environ.get("CUDAHOSTCXX")
        or os.environ.get("CXX")
        or shutil.which("g++")
        or shutil.which("c++")
    )
    nv: dict[str, str | None] = {"cuda_release": None, "cuda_version": None}
    if nvcc_path:
        rc, out = run([nvcc_path, "--version"])
        if rc == 0:
            nv = parse_nvcc_version(out)
    cx: dict[str, str | None] = {"cxx_id": None, "cxx_version": None, "cxx_major": None}
    if cxx_path:
        rc, out = run([cxx_path, "--version"])
        rc2, dump = run([cxx_path, "-dumpfullversion", "-dumpversion"])
        if rc == 0:
            cx = parse_cxx_version(out, dump if rc2 == 0 else "")
    return {
        "schema": TOOLCHAIN_SCHEMA,
        "source": source,
        "nvcc": nvcc_path,
        "cuda_release": nv["cuda_release"],
        "cuda_version": nv["cuda_version"],
        "cxx": cxx_path,
        "cxx_id": cx["cxx_id"],
        "cxx_version": cx["cxx_version"],
        "cxx_major": cx["cxx_major"],
        "sm_arch": sm_arch,
    }


def _manifest_path_for(ref: str | Path, cas_root: Path | str | None = None) -> Path | None:
    raw = str(ref).strip()
    if not raw:
        return None
    if _HEX64.match(raw.lower()) and cas_root:
        cand = Path(cas_root) / raw.lower() / "manifest.json"
        return cand if cand.is_file() else None
    path = Path(raw).expanduser()
    if path.name == "manifest.json" and path.is_file():
        return path
    if path.is_dir():
        cand = path / "manifest.json"
        return cand if cand.is_file() else None
    if path.exists():
        # CAS layout: <cas_root>/<sha256>/{manifest.json,<binary>}; follow symlinks into CAS too.
        cand = path.parent / "manifest.json"
        if cand.is_file():
            return cand
        real = path.resolve()
        cand = real.parent / "manifest.json"
        if cand.is_file():
            return cand
    return None


def load_cas_manifest(ref: str | Path | None, cas_root: Path | str | None = None) -> dict[str, Any] | None:
    if ref is None:
        return None
    mpath = _manifest_path_for(ref, cas_root)
    if mpath is None:
        return None
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("manifest_path", str(mpath))
    return data


def load_cas_toolchain(ref: str | Path | None, cas_root: Path | str | None = None) -> dict[str, Any] | None:
    """Toolchain block of the CAS manifest behind ref (binary / entry dir / manifest / digest); None if absent."""
    manifest = load_cas_manifest(ref, cas_root)
    if not manifest or not isinstance(manifest.get("toolchain"), dict):
        return None
    tc = dict(manifest["toolchain"])
    if not tc.get("sm_arch") and manifest.get("sm_arch"):
        tc["sm_arch"] = manifest["sm_arch"]
    tc["manifest_path"] = manifest.get("manifest_path")
    return tc


def compare_toolchains(parent: dict[str, Any], candidate: dict[str, Any]) -> list[dict[str, Any]]:
    """Fields present on BOTH sides that differ (cuda_version falls back to cuda_release)."""
    diffs: list[dict[str, Any]] = []
    for field in COMPARE_FIELDS:
        a, b = parent.get(field), candidate.get(field)
        if field == "cuda_version" and (a is None or b is None):
            field, a, b = "cuda_release", parent.get("cuda_release"), candidate.get("cuda_release")
        if a is None or b is None:
            continue
        if str(a) != str(b):
            diffs.append({"field": field, "parent": a, "candidate": b})
    return diffs


def _describe(tc: dict[str, Any]) -> str:
    cuda = tc.get("cuda_version") or tc.get("cuda_release") or "?"
    cxx = f"{tc.get('cxx_id') or 'C++'} {tc.get('cxx_version') or '?'}"
    return f"CUDA {cuda} / {cxx} / {tc.get('sm_arch') or '?'}"


def check_ab_toolchains(
    parent_ref: str | Path | None,
    candidate_ref: str | Path | None,
    *,
    cas_root: Path | str | None = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Compare CAS toolchains of the parent vs candidate arm.

    status: "skipped" (no refs), "unknown" (one/both arms lack CAS toolchain metadata -> not refused),
            "match", "mismatch_allowed" (override), or "mismatch" (refused: ok=False).
    """
    res: dict[str, Any] = {
        "parent_ref": str(parent_ref) if parent_ref is not None else None,
        "candidate_ref": str(candidate_ref) if candidate_ref is not None else None,
        "allow_mismatch": bool(allow_mismatch),
        "parent_toolchain": None,
        "candidate_toolchain": None,
        "diffs": [],
        "ok": True,
    }
    if parent_ref is None or candidate_ref is None:
        res["status"] = "skipped"
        return res
    ptc = load_cas_toolchain(parent_ref, cas_root)
    ctc = load_cas_toolchain(candidate_ref, cas_root)
    res["parent_toolchain"], res["candidate_toolchain"] = ptc, ctc
    if ptc is None or ctc is None:
        res["status"] = "unknown"
        missing = [n for n, tc in (("parent", ptc), ("candidate", ctc)) if tc is None]
        res["message"] = f"No CAS toolchain metadata for {', '.join(missing)} arm; toolchain check not enforced"
        return res
    diffs = compare_toolchains(ptc, ctc)
    res["diffs"] = diffs
    if not diffs:
        res["status"] = "match"
        return res
    detail = "; ".join(f"{d['field']}: parent={d['parent']} candidate={d['candidate']}" for d in diffs)
    msg = (
        f"CAS toolchain mismatch between A/B arms: parent [{_describe(ptc)}] vs candidate [{_describe(ctc)}] "
        f"({detail}). Rebuild the parent with the candidate's toolchain (same nvcc, host C++ and SM arch, e.g. "
        f"tools/basalt_build.sh --force with the matching CUDA/CXX on PATH) and re-stage it into CAS, or pass "
        f"--allow-toolchain-mismatch to override deliberately."
    )
    res["message"] = msg
    if allow_mismatch:
        res["status"] = "mismatch_allowed"
        return res
    res["status"] = "mismatch"
    res["ok"] = False
    return res


def require_ab_toolchains(
    parent_ref: str | Path | None,
    candidate_ref: str | Path | None,
    *,
    cas_root: Path | str | None = None,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """check_ab_toolchains() that raises ToolchainMismatchError on a refused mismatch."""
    res = check_ab_toolchains(parent_ref, candidate_ref, cas_root=cas_root, allow_mismatch=allow_mismatch)
    if not res["ok"]:
        raise ToolchainMismatchError(res["message"])
    return res
