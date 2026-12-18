#!/usr/bin/env python3
"""Unit and dry-run integration tests for optional --looped / --loop-adapter & --loopcd-mode flags.

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Runs hermetically without GPU access, network calls, or mutating real user caches.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
START_SH = REPO_ROOT / "tools" / "start.sh"
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"

sys.path.insert(0, str(TOOLS_DIR))
import loop_resolve  # noqa: E402

ALESHA_REPO = "sliderforthewin/Looped-Qwen4-35B-A3B"
ALESHA_REV = "1574631bdf25566d969a65292cc41234da4228c8"
ALESHA_FILE = "ckpt_best_alesha_v3.safetensors"
ALESHA_JSON = "ckpt_best_alesha_v3.json"
ALESHA_SHA = "81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130"
ALESHA_SIZE = 51253688
ALESHA_JSON_SHA = "a740d572cac82ce4b3f6e9fdbbdc339d77dbae97527adc29b222ba48a49f4de0"
ALESHA_JSON_SIZE = 1236


def _build_valid_safetensors_bytes(payload_len: int = 16) -> bytes:
    header = json.dumps({"w": {"dtype": "F16", "shape": [payload_len // 2], "data_offsets": [0, payload_len]}}).encode(
        "utf-8"
    )
    return struct.pack("<Q", len(header)) + header + (b"\x01" * payload_len)


def _make_loop_sidecar_bytes(*, omega: float = 0.0) -> bytes:
    obj = {
        "version": 3,
        "T_max": 3,
        "loop_config": {
            "mode": "gated_workspace",
            "core_start": 12,
            "core_end": 28,
            "num_passes": 3,
            "max_trained_passes": 3,
            "loop_cd_omega": omega,
            "loop_cd_ref": "first",
        },
    }
    return (json.dumps(obj) + "\n").encode("utf-8")


def _write_valid_loop_pair(
    directory: Path,
    stem: str = "ckpt_best",
    *,
    omega: float = 0.0,
    write_weights: bool = True,
    write_json: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    st_path = directory / f"{stem}.safetensors"
    js_path = directory / f"{stem}.json"
    if write_weights:
        st_path.write_bytes(_build_valid_safetensors_bytes())
    if write_json:
        js_path.write_bytes(_make_loop_sidecar_bytes(omega=omega))
    return st_path


def _make_hf_loop_snapshot(
    hub_root: Path,
    repo_id: str,
    rev: str,
    filename: str = ALESHA_FILE,
    *,
    st_bytes: bytes | None = None,
    js_bytes: bytes | None = None,
    write_ref_main: bool = False,
) -> Path:
    owner, repo = repo_id.split("/", 1)
    repo_dir = hub_root / f"models--{owner}--{repo}"
    blobs_dir = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / rev
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    if st_bytes is not None:
        st_target = snap_dir / filename
        st_target.parent.mkdir(parents=True, exist_ok=True)
        blob = blobs_dir / f"st-{rev}"
        blob.write_bytes(st_bytes)
        st_target.symlink_to(os.path.relpath(blob, st_target.parent))
    if js_bytes is not None:
        js_rel = Path(filename).with_suffix(".json").as_posix()
        js_target = snap_dir / js_rel
        js_target.parent.mkdir(parents=True, exist_ok=True)
        blob = blobs_dir / f"js-{rev}"
        blob.write_bytes(js_bytes)
        js_target.symlink_to(os.path.relpath(blob, js_target.parent))

    if write_ref_main:
        refs_dir = repo_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        (refs_dir / "main").write_text(rev, encoding="utf-8")
    return snap_dir


def _extract_cmd_tokens(stdout: str) -> list[str]:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        if line.startswith("CUDA_DEVICE_ORDER="):
            tokens = shlex.split(line)
            return [
                t
                for t in tokens
                if not t.startswith("CUDA_DEVICE_ORDER=") and not t.startswith("CUDA_VISIBLE_DEVICES=")
            ]
    raise AssertionError(f"Could not find dry-run command line in stdout:\n{stdout}")


def _flag_values(tokens: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == flag:
            assert i + 1 < len(tokens), f"Dangling {flag} in {tokens}"
            out.append(tokens[i + 1])
            i += 2
        else:
            i += 1
    return out


class TestLoopResolveUnit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._old_env = os.environ.copy()
        self.home_dir = self.tmp / "home"
        self.home_dir.mkdir()
        os.environ["HOME"] = str(self.home_dir)
        os.environ["HF_HOME"] = str(self.tmp / "hf_home")
        os.environ["HF_HUB_CACHE"] = str(self.tmp / "hf_home" / "hub")
        os.environ["XDG_CACHE_HOME"] = str(self.tmp / "xdg_cache")
        os.environ.pop("QWEN4_LOOP_CACHE_DIR", None)
        os.environ.pop("QWEN4_DISCOVERY_ROOTS", None)
        os.environ.pop("QWEN4_HF_CLI", None)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._old_env)
        self._tmp.cleanup()

    def test_alesha_v3_preset_pin_constants(self) -> None:
        preset = loop_resolve.LOOP_PRESETS["alesha-v3"]
        self.assertEqual(preset["repo_id"], ALESHA_REPO)
        self.assertEqual(preset["revision"], ALESHA_REV)
        self.assertEqual(preset["filename"], ALESHA_FILE)
        self.assertEqual(preset["sidecar_filename"], ALESHA_JSON)
        self.assertEqual(preset["sha256"], ALESHA_SHA)
        self.assertEqual(preset["size_bytes"], ALESHA_SIZE)
        self.assertEqual(preset["sidecar_sha256"], ALESHA_JSON_SHA)
        self.assertEqual(preset["sidecar_size_bytes"], ALESHA_JSON_SIZE)
        self.assertEqual(preset["license"], "MIT")
        self.assertEqual(preset["default_passes"], 2)
        self.assertEqual(preset["default_cd_omega"], "0.0")

    def test_parse_adapter_specs_and_flags(self) -> None:
        p = loop_resolve.parse_loop_adapter_spec("alesha-v3")
        self.assertEqual(p.kind, "preset")
        self.assertEqual(p.repo_id, ALESHA_REPO)
        self.assertEqual(p.revision, ALESHA_REV)
        self.assertEqual(p.filename, ALESHA_FILE)
        self.assertEqual(p.sidecar_filename, ALESHA_JSON)

        p_upper = loop_resolve.parse_loop_adapter_spec("ALESHA-V3")
        self.assertEqual(p_upper.kind, "preset")

        p_hf_default = loop_resolve.parse_loop_adapter_spec("acme/looped-qwen4")
        self.assertEqual(p_hf_default.kind, "hf_repo")
        self.assertEqual(p_hf_default.filename, "ckpt_best.safetensors")
        self.assertEqual(p_hf_default.sidecar_filename, "ckpt_best.json")

        p_hf_sub = loop_resolve.parse_loop_adapter_spec("acme/looped-qwen4:v1_step40/custom_ckpt.safetensors")
        self.assertEqual(p_hf_sub.kind, "hf_repo")
        self.assertEqual(p_hf_sub.filename, "v1_step40/custom_ckpt.safetensors")
        self.assertEqual(p_hf_sub.sidecar_filename, "v1_step40/custom_ckpt.json")

        p_hf_alesha = loop_resolve.parse_loop_adapter_spec(ALESHA_REPO)
        self.assertEqual(p_hf_alesha.kind, "hf_repo")
        self.assertEqual(p_hf_alesha.filename, ALESHA_FILE)
        self.assertEqual(p_hf_alesha.sidecar_filename, ALESHA_JSON)

        self.assertEqual(loop_resolve.parse_loop_adapter_spec("./my-loop/ckpt.safetensors").kind, "local")
        self.assertEqual(loop_resolve.parse_loop_adapter_spec("ckpt.safetensors").kind, "local")
        self.assertEqual(loop_resolve.parse_loop_adapter_spec("off").kind, "off")
        self.assertEqual(loop_resolve.parse_loop_adapter_spec("none").kind, "off")

        for p_val in ("1", "2", "3"):
            self.assertEqual(loop_resolve.parse_loop_passes(p_val), int(p_val))
        for w_val in ("0.0", "0", "-0.1", "0.15", "1e-2"):
            self.assertEqual(loop_resolve.parse_loop_cd_omega(w_val), w_val)
        self.assertEqual(loop_resolve.parse_loop_cd_ref("PREV"), "prev")
        self.assertEqual(loop_resolve.parse_loop_cd_ref("first"), "first")
        self.assertEqual(loop_resolve.parse_loopcd_mode("OFF"), "off")
        self.assertEqual(loop_resolve.parse_loopcd_mode("WRAP"), "wrap")

    def test_parse_invalid_specs_rejected(self) -> None:
        for bad in (
            "",
            "  ",
            "unknown-preset",
            "alesha-v3 ",
            "a/b/c",
            "owner/repo:",
            "owner/repo:/abs.safetensors",
            "owner/repo:../escape.safetensors",
            "owner/repo:bad.bin",
            "owner/repo:.safetensors",
            "owner/repo:has space.safetensors",
        ):
            with self.assertRaises(loop_resolve.LoopSpecError, msg=bad):
                loop_resolve.parse_loop_adapter_spec(bad)

        for bad_passes in ("", "0", "4", "2.0", "+2", " 2", "two"):
            with self.assertRaises(loop_resolve.LoopSpecError, msg=bad_passes):
                loop_resolve.parse_loop_passes(bad_passes)

        for bad_omega in ("", "nan", "inf", "-inf", "abc", "0.1_5", " 0.0"):
            with self.assertRaises(loop_resolve.LoopSpecError, msg=bad_omega):
                loop_resolve.parse_loop_cd_omega(bad_omega)

        for bad_ref in ("", "last", "prev "):
            with self.assertRaises(loop_resolve.LoopSpecError, msg=bad_ref):
                loop_resolve.parse_loop_cd_ref(bad_ref)

        for bad_mode in ("", "reflect", "stop", "detect", "wrap "):
            with self.assertRaises(loop_resolve.LoopSpecError, msg=bad_mode):
                loop_resolve.parse_loopcd_mode(bad_mode)

        with self.assertRaises(loop_resolve.LoopSpecError):
            loop_resolve.resolve_loop_config(passes_raw="2", quiet=True)
        with self.assertRaises(loop_resolve.LoopSpecError):
            loop_resolve.resolve_loop_config(cd_omega_raw="0.1", quiet=True)
        with self.assertRaises(loop_resolve.LoopSpecError):
            loop_resolve.resolve_loop_config(cd_ref_raw="prev", quiet=True)

    def test_strict_safetensors_and_sidecar_validation(self) -> None:
        good_dir = self.tmp / "good"
        good_st = _write_valid_loop_pair(good_dir, "ckpt_best")
        ok, msg, jdata = loop_resolve.validate_loop_checkpoint(good_st)
        self.assertTrue(ok, msg)
        self.assertIsNotNone(jdata)
        ok_dir, msg_dir, _ = loop_resolve.validate_loop_checkpoint(good_dir)
        self.assertTrue(ok_dir, msg_dir)

        # 0-byte weights file
        empty_st = _write_valid_loop_pair(self.tmp / "empty", "ckpt")
        empty_st.write_bytes(b"")
        self.assertFalse(loop_resolve.validate_loop_checkpoint(empty_st)[0])

        # HTML error page masquerading as .safetensors
        html_st = _write_valid_loop_pair(self.tmp / "html", "ckpt")
        html_st.write_bytes(b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>")
        ok_h, msg_h, _ = loop_resolve.validate_loop_checkpoint(html_st)
        self.assertFalse(ok_h)
        self.assertIn("HTML", msg_h)

        # Git LFS pointer masquerading as .safetensors
        lfs_st = _write_valid_loop_pair(self.tmp / "lfs", "ckpt")
        lfs_st.write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:000\nsize 51253688\n")
        ok_l, msg_l, _ = loop_resolve.validate_loop_checkpoint(lfs_st)
        self.assertFalse(ok_l)
        self.assertIn("Git LFS", msg_l)

        # Truncated safetensors payload (header claims 16 bytes, truncate 4 bytes)
        trunc_st = _write_valid_loop_pair(self.tmp / "trunc", "ckpt")
        trunc_st.write_bytes(_build_valid_safetensors_bytes(16)[:-4])
        ok_t, msg_t, _ = loop_resolve.validate_loop_checkpoint(trunc_st)
        self.assertFalse(ok_t)
        self.assertIn("truncated", msg_t)

        # Missing companion .json sidecar
        no_json_st = _write_valid_loop_pair(self.tmp / "no_json", "ckpt", write_json=False)
        ok_nj, msg_nj, _ = loop_resolve.validate_loop_checkpoint(no_json_st)
        self.assertFalse(ok_nj)
        self.assertIn("metadata JSON", msg_nj)

        # Malformed JSON or HTML JSON sidecar
        bad_json_st = _write_valid_loop_pair(self.tmp / "bad_json", "ckpt")
        bad_json_st.with_suffix(".json").write_bytes(b"<html>404</html>")
        self.assertFalse(loop_resolve.validate_loop_checkpoint(bad_json_st)[0])

        bad_cfg_st = _write_valid_loop_pair(self.tmp / "no_loop_cfg", "ckpt")
        bad_cfg_st.with_suffix(".json").write_text('{"version": 3}\n', encoding="utf-8")
        self.assertFalse(loop_resolve.validate_loop_checkpoint(bad_cfg_st)[0])

    def test_hf_cache_prefers_pinned_rev_and_rejects_corrupt_or_mismatched_sha(self) -> None:
        hub_root = Path(os.environ["HF_HUB_CACHE"])
        valid_st = _build_valid_safetensors_bytes(32)
        valid_js = _make_loop_sidecar_bytes(omega=0.0)
        st_sha = hashlib.sha256(valid_st).hexdigest()
        js_sha = hashlib.sha256(valid_js).hexdigest()

        # Without expected_sha matching, real alesha-v3 check rejects bogus bytes even if valid safetensors
        _make_hf_loop_snapshot(
            hub_root, ALESHA_REPO, ALESHA_REV, ALESHA_FILE, st_bytes=valid_st, js_bytes=valid_js, write_ref_main=False
        )
        miss_path, _ = loop_resolve.find_cached_loop_adapter(
            ALESHA_REPO,
            ALESHA_FILE,
            revision=ALESHA_REV,
            expected_size=ALESHA_SIZE,
            expected_sha256=ALESHA_SHA,
            expected_sidecar_size=ALESHA_JSON_SIZE,
            expected_sidecar_sha256=ALESHA_JSON_SHA,
        )
        self.assertIsNone(miss_path)

        # Corrupt HTML snapshot on refs/main ignored while valid pinned revision snapshot wins
        _make_hf_loop_snapshot(
            hub_root,
            "acme/looped",
            "other_main_rev",
            "ckpt_best.safetensors",
            st_bytes=b"<html>corrupt</html>",
            js_bytes=valid_js,
            write_ref_main=True,
        )
        time.sleep(0.02)
        pinned_snap = _make_hf_loop_snapshot(
            hub_root,
            "acme/looped",
            "pinned_rev_123",
            "ckpt_best.safetensors",
            st_bytes=valid_st,
            js_bytes=valid_js,
            write_ref_main=False,
        )
        found, jdata = loop_resolve.find_cached_loop_adapter(
            "acme/looped",
            "ckpt_best.safetensors",
            revision="pinned_rev_123",
            expected_size=len(valid_st),
            expected_sha256=st_sha,
            expected_sidecar_size=len(valid_js),
            expected_sidecar_sha256=js_sha,
        )
        self.assertEqual(found, pinned_snap / "ckpt_best.safetensors")
        self.assertIsNotNone(jdata)

        # Also check resolve_loop_config with patched alesha-v3 digest
        patched_preset = dict(loop_resolve.LOOP_PRESETS["alesha-v3"])
        patched_preset.update(
            {
                "repo_id": "acme/looped",
                "revision": "pinned_rev_123",
                "filename": "ckpt_best.safetensors",
                "sidecar_filename": "ckpt_best.json",
                "sha256": st_sha,
                "size_bytes": len(valid_st),
                "sidecar_sha256": js_sha,
                "sidecar_size_bytes": len(valid_js),
            }
        )
        with mock.patch.dict(loop_resolve.LOOP_PRESETS, {"alesha-v3": patched_preset}):
            cfg = loop_resolve.resolve_loop_config(looped=True, quiet=True)
            self.assertEqual(cfg.source, "cached")
            self.assertEqual(cfg.adapter_path, str(pinned_snap / "ckpt_best.safetensors"))
            self.assertEqual(cfg.passes, 2)
            self.assertEqual(cfg.cd_omega, "0.0")
            self.assertTrue(cfg.json_omega_zero)


class TestStartAndInstallLoopCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.home_dir = self.tmp / "home"
        self.home_dir.mkdir()
        self.hf_hub = self.tmp / "hf_home" / "hub"
        self.hf_hub.mkdir(parents=True)
        self.xdg_cache = self.tmp / "xdg_cache"
        self.xdg_cache.mkdir()
        self.weights_dir = self.tmp / "weights"
        self.weights_dir.mkdir()
        self.model_file = self.weights_dir / "Qwen4-35B-A3B-NVFP4.basalt"
        self.model_file.write_bytes(b"mock-basalt-pack")

        self.env = os.environ.copy()
        self.env["HOME"] = str(self.home_dir)
        self.env["HF_HOME"] = str(self.tmp / "hf_home")
        self.env["HF_HUB_CACHE"] = str(self.hf_hub)
        self.env["XDG_CACHE_HOME"] = str(self.xdg_cache)
        self.env["QWEN4_HOST_MEM_KIB"] = str(32 * 1024 * 1024)
        self.env["QWEN4_DISCOVERY_ROOTS"] = str(self.weights_dir)
        for var in (
            "QWEN4_LORA",
            "QWEN4_LORA_CACHE_DIR",
            "QWEN4_LOOPED",
            "QWEN4_LOOP_ADAPTER",
            "QWEN4_LOOP_PASSES",
            "QWEN4_LOOP_CD_OMEGA",
            "QWEN4_LOOP_CD_REF",
            "QWEN4_LOOPCD_MODE",
            "QWEN4_LOOP_CACHE_DIR",
            "QWEN4_HF_CLI",
        ):
            self.env.pop(var, None)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_start(
        self, args: list[str], *, env_extra: dict[str, str] | None = None, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["bash", str(START_SH), *args],
            cwd=str(cwd or REPO_ROOT),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def _run_install(
        self, args: list[str], *, env_extra: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if env_extra:
            env.update(env_extra)
        return subprocess.run(
            ["bash", str(INSTALL_SH), *args],
            cwd=str(REPO_ROOT),
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_start_default_off_across_all_tiers(self) -> None:
        df2_dir = self.tmp / "RadixArk--Qwen4-35B-A3B-Dflash2"
        df2_dir.mkdir()
        for tier in ("32gb-5090", "32gb-pro4500", "96gb", "spark", "16gb"):
            extra = ["--dflash2", str(df2_dir)] if tier == "16gb" else []
            res = self._run_start(["--tier", tier, "--model", str(self.model_file), *extra, "--dry-run"])
            self.assertEqual(res.returncode, 0, res.stderr)
            tokens = _extract_cmd_tokens(res.stdout)
            for flag in ("--loop-adapter", "--loop-passes", "--loop-cd-omega", "--loop-cd-ref", "--loopcd-mode"):
                self.assertEqual(_flag_values(tokens, flag), [], f"unexpected {flag} on default tier {tier}")

    def test_start_looped_defaults_and_loopcd_wrap_modes(self) -> None:
        # --looped alone -> alesha-v3 at T=2, omega=0.0, pinned rev in planned hf download
        res = self._run_start(["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--looped"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(ALESHA_REPO, res.stderr)
        self.assertIn(f"--revision {ALESHA_REV}", res.stderr)
        self.assertIn(f"{ALESHA_FILE} {ALESHA_JSON}", res.stderr)
        tokens = _extract_cmd_tokens(res.stdout)
        expected_ckpt = self.weights_dir / "loops" / "sliderforthewin--Looped-Qwen4-35B-A3B" / ALESHA_FILE
        self.assertEqual(_flag_values(tokens, "--loop-adapter"), [str(expected_ckpt)])
        self.assertEqual(_flag_values(tokens, "--loop-passes"), ["2"])
        self.assertEqual(_flag_values(tokens, "--loop-cd-omega"), ["0.0"])
        self.assertEqual(_flag_values(tokens, "--loop-cd-ref"), [])
        self.assertEqual(_flag_values(tokens, "--loopcd-mode"), [])

        # --looped --loopcd-mode wrap paired + --loop-passes=3
        res_paired = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--looped",
                "--loop-passes=3",
                "--loopcd-mode",
                "wrap",
            ]
        )
        self.assertEqual(res_paired.returncode, 0, res_paired.stderr)
        toks_paired = _extract_cmd_tokens(res_paired.stdout)
        self.assertEqual(_flag_values(toks_paired, "--loop-adapter"), [str(expected_ckpt)])
        self.assertEqual(_flag_values(toks_paired, "--loop-passes"), ["3"])
        self.assertEqual(_flag_values(toks_paired, "--loop-cd-omega"), ["0.0"])
        self.assertEqual(_flag_values(toks_paired, "--loopcd-mode"), ["wrap"])

        # Standalone --loopcd-mode wrap (no looped adapter)
        res_standalone = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--loopcd-mode=wrap"]
        )
        self.assertEqual(res_standalone.returncode, 0, res_standalone.stderr)
        toks_standalone = _extract_cmd_tokens(res_standalone.stdout)
        self.assertEqual(_flag_values(toks_standalone, "--loop-adapter"), [])
        self.assertEqual(_flag_values(toks_standalone, "--loopcd-mode"), ["wrap"])

        # Combined with --lora omp
        res_combo = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--lora",
                "omp",
                "--looped",
                "--loopcd-mode",
                "wrap",
            ]
        )
        self.assertEqual(res_combo.returncode, 0, res_combo.stderr)
        toks_combo = _extract_cmd_tokens(res_combo.stdout)
        self.assertEqual(len(_flag_values(toks_combo, "--lora")), 1)
        self.assertEqual(_flag_values(toks_combo, "--loop-adapter"), [str(expected_ckpt)])
        self.assertEqual(_flag_values(toks_combo, "--loopcd-mode"), ["wrap"])

    def test_start_nonzero_omega_warning_negative_omega_and_ref(self) -> None:
        res_warn = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--looped",
                "--loop-cd-omega",
                "0.15",
                "--loop-cd-ref",
                "prev",
            ]
        )
        self.assertEqual(res_warn.returncode, 0, res_warn.stderr)
        self.assertIn("Proofs25", res_warn.stderr)
        self.assertIn("44% -> 24%", res_warn.stderr)
        toks_warn = _extract_cmd_tokens(res_warn.stdout)
        self.assertEqual(_flag_values(toks_warn, "--loop-cd-omega"), ["0.15"])
        self.assertEqual(_flag_values(toks_warn, "--loop-cd-ref"), ["prev"])

        res_neg = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--looped",
                "--loop-cd-omega",
                "-0.1",
            ]
        )
        self.assertEqual(res_neg.returncode, 0, res_neg.stderr)
        self.assertEqual(_flag_values(_extract_cmd_tokens(res_neg.stdout), "--loop-cd-omega"), ["-0.1"])

    def test_start_local_spaces_env_override_and_raw_passthrough(self) -> None:
        work = self.tmp / "work"
        ckpt = _write_valid_loop_pair(work / "my loop dir", "ckpt_custom")
        rel_arg = "./my loop dir/ckpt_custom.safetensors"
        res_rel = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--loop-adapter", rel_arg],
            cwd=work,
        )
        self.assertEqual(res_rel.returncode, 0, res_rel.stderr)
        self.assertEqual(_flag_values(_extract_cmd_tokens(res_rel.stdout), "--loop-adapter"), [str(ckpt)])

        # Env defaults work when CLI omitted, and --no-looped / --loopcd-mode off override them
        res_env = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run"],
            env_extra={"QWEN4_LOOPED": "1", "QWEN4_LOOP_PASSES": "3", "QWEN4_LOOPCD_MODE": "wrap"},
        )
        self.assertEqual(res_env.returncode, 0, res_env.stderr)
        toks_env = _extract_cmd_tokens(res_env.stdout)
        self.assertEqual(_flag_values(toks_env, "--loop-passes"), ["3"])
        self.assertEqual(_flag_values(toks_env, "--loopcd-mode"), ["wrap"])

        res_override = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--no-looped",
                "--loopcd-mode",
                "off",
            ],
            env_extra={"QWEN4_LOOPED": "1", "QWEN4_LOOPCD_MODE": "wrap"},
        )
        self.assertEqual(res_override.returncode, 0, res_override.stderr)
        toks_ov = _extract_cmd_tokens(res_override.stdout)
        self.assertEqual(_flag_values(toks_ov, "--loop-adapter"), [])
        self.assertEqual(_flag_values(toks_ov, "--loopcd-mode"), [])

        # Raw passthrough without collision
        res_raw = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--",
                "--loop-adapter",
                "/raw/ckpt.safetensors",
                "--loop-passes",
                "2",
                "--loopcd-mode",
                "wrap",
            ]
        )
        self.assertEqual(res_raw.returncode, 0, res_raw.stderr)
        toks_raw = _extract_cmd_tokens(res_raw.stdout)
        self.assertEqual(_flag_values(toks_raw, "--loop-adapter"), ["/raw/ckpt.safetensors"])
        self.assertEqual(_flag_values(toks_raw, "--loop-passes"), ["2"])
        self.assertEqual(_flag_values(toks_raw, "--loopcd-mode"), ["wrap"])

    def test_start_error_exits(self) -> None:
        missing_sidecar = _write_valid_loop_pair(self.tmp / "missing_json", "ckpt", write_json=False)
        for bad_args in (
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--loop-adapter"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--loop-adapter", "--dry-run"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--loop-adapter="],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--loop-adapter", "bogus"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--looped", "--loop-passes", "4"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--loop-passes", "2"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--looped", "--loop-cd-omega", "nan"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--looped", "--loop-cd-ref", "last"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--loopcd-mode", "reflect"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--loop-adapter", str(missing_sidecar)],
        ):
            res = self._run_start(bad_args)
            self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_args}, got {res.returncode}: {res.stderr}")

    def test_start_live_mock_hf_and_basalt_capability_guards(self) -> None:
        mock_bin = self.tmp / "mock_bin"
        mock_bin.mkdir()
        hf_log = self.tmp / "hf_calls.log"
        basalt_argv = self.tmp / "basalt_argv.json"
        st_bytes = _build_valid_safetensors_bytes(24)
        js_bytes = _make_loop_sidecar_bytes(omega=0.0)

        mock_hf = mock_bin / "hf"
        mock_hf.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "with open(os.environ['MOCK_HF_LOG'], 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "args = sys.argv[1:]\n"
            "local_dir = pathlib.Path(args[args.index('--local-dir') + 1])\n"
            "local_dir.mkdir(parents=True, exist_ok=True)\n"
            "mode = os.environ.get('MOCK_HF_MODE', 'valid')\n"
            "f_st = local_dir / args[2]\n"
            "f_js = local_dir / args[3]\n"
            "f_st.parent.mkdir(parents=True, exist_ok=True)\n"
            "f_js.parent.mkdir(parents=True, exist_ok=True)\n"
            "if mode == 'html':\n"
            "    f_st.write_bytes(b'<!DOCTYPE html><html>error</html>')\n"
            "    f_js.write_bytes(bytes.fromhex(os.environ['MOCK_JS_HEX']))\n"
            "else:\n"
            "    f_st.write_bytes(bytes.fromhex(os.environ['MOCK_ST_HEX']))\n"
            "    f_js.write_bytes(bytes.fromhex(os.environ['MOCK_JS_HEX']))\n",
            encoding="utf-8",
        )
        mock_hf.chmod(mock_hf.stat().st_mode | stat.S_IXUSR)

        def make_mock_basalt(name: str, *, list_flags: list[str], serve_help_has_loopcd: bool) -> Path:
            p = mock_bin / name
            flags_str = "\\n".join(list_flags)
            help_loopcd = "  --loopcd-mode {off,wrap}\\n" if serve_help_has_loopcd else ""
            p.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, pathlib, sys\n"
                "if sys.argv[1:] == ['--list-flags']:\n"
                f"    print('{flags_str}')\n"
                "    raise SystemExit(0)\n"
                "if sys.argv[1:] == ['serve', '--help']:\n"
                f"    print('usage: basalt serve --model PATH --host HOST --port PORT\\n{help_loopcd}')\n"
                "    raise SystemExit(0)\n"
                "pathlib.Path(os.environ['MOCK_BASALT_ARGV']).write_text(json.dumps(sys.argv[1:]))\n",
                encoding="utf-8",
            )
            p.chmod(p.stat().st_mode | stat.S_IXUSR)
            return p

        track_b_basalt = make_mock_basalt(
            "basalt_track_b",
            list_flags=["--model", "--spec", "--lora", "--loop-adapter", "--loop-passes", "--loop-cd-omega", "--loop-cd-ref"],
            serve_help_has_loopcd=True,
        )
        no_loop_basalt = make_mock_basalt(
            "basalt_no_loop",
            list_flags=["--model", "--spec", "--lora"],
            serve_help_has_loopcd=False,
        )
        pr1845_basalt = make_mock_basalt(
            "basalt_pr1845",
            list_flags=["--model", "--spec", "--loop-adapter", "--loop-passes"],
            serve_help_has_loopcd=False,
        )

        env_extra = {
            "QWEN4_HF_CLI": str(mock_hf),
            "MOCK_HF_LOG": str(hf_log),
            "MOCK_BASALT_ARGV": str(basalt_argv),
            "MOCK_ST_HEX": st_bytes.hex(),
            "MOCK_JS_HEX": js_bytes.hex(),
        }

        # 1. Track B live download + cache reuse + capability pass
        res1 = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(track_b_basalt),
                "--model",
                str(self.model_file),
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
                "--loopcd-mode",
                "wrap",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)
        calls = [json.loads(ln) for ln in hf_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls[0][:4],
            ["download", "acme/looped-qwen4", "sub/my_ckpt.safetensors", "sub/my_ckpt.json"],
        )
        argv1 = json.loads(basalt_argv.read_text(encoding="utf-8"))
        expected_ckpt = self.weights_dir / "loops" / "acme--looped-qwen4" / "sub" / "my_ckpt.safetensors"
        self.assertEqual(_flag_values(argv1, "--loop-adapter"), [str(expected_ckpt)])
        self.assertEqual(_flag_values(argv1, "--loop-passes"), ["2"])
        self.assertEqual(_flag_values(argv1, "--loop-cd-omega"), ["0.0"])
        self.assertEqual(_flag_values(argv1, "--loopcd-mode"), ["wrap"])

        # 2. Second launch reuses cached file without calling hf again
        res2 = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(track_b_basalt),
                "--model",
                str(self.model_file),
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
                "--loop-passes",
                "3",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        calls2 = [json.loads(ln) for ln in hf_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(calls2), 1)
        argv2 = json.loads(basalt_argv.read_text(encoding="utf-8"))
        self.assertEqual(_flag_values(argv2, "--loop-passes"), ["3"])

        # 3. Unpatched binary without --loop-adapter fails fast (exit 2)
        res_no_loop = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(no_loop_basalt),
                "--model",
                str(self.model_file),
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res_no_loop.returncode, 2)
        self.assertIn("--list-flags", res_no_loop.stderr)

        # 4. Unpatched binary without --loopcd-mode in serve --help fails fast (exit 2)
        res_no_loopcd = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(no_loop_basalt),
                "--model",
                str(self.model_file),
                "--loopcd-mode",
                "wrap",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res_no_loopcd.returncode, 2)
        self.assertIn("serve --help", res_no_loopcd.stderr)

        # 5. PR #1845 binary (no --loop-cd-omega): implicit omega=0.0 matching JSON omits flag cleanly,
        # while explicit --loop-cd-omega or --loop-cd-ref fails fast (exit 2)
        basalt_argv.unlink(missing_ok=True)
        res_pr1845_ok = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(pr1845_basalt),
                "--model",
                str(self.model_file),
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res_pr1845_ok.returncode, 0, res_pr1845_ok.stderr)
        self.assertIn("omitting implicit --loop-cd-omega 0.0", res_pr1845_ok.stderr)
        argv_pr = json.loads(basalt_argv.read_text(encoding="utf-8"))
        self.assertEqual(_flag_values(argv_pr, "--loop-cd-omega"), [])

        res_pr1845_exp = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(pr1845_basalt),
                "--model",
                str(self.model_file),
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
                "--loop-cd-omega",
                "0.15",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res_pr1845_exp.returncode, 2)
        self.assertIn("does not support --loop-cd-omega", res_pr1845_exp.stderr)

        # 6. HTML payload downloaded for --looped fails closed (exit 1)
        res_html = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(track_b_basalt),
                "--model",
                str(self.model_file),
                "--looped",
            ],
            env_extra={**env_extra, "MOCK_HF_MODE": "html"},
        )
        self.assertEqual(res_html.returncode, 1)
        self.assertIn("HTML", res_html.stderr)

    def test_uncached_hf_stdout_noise_does_not_break_shell_eval_or_loop_start(self) -> None:
        mock_bin = self.tmp / "mock_noisy_loop_bin"
        mock_bin.mkdir()
        basalt_argv = self.tmp / "noisy_loop_basalt_argv.json"
        st_bytes = _build_valid_safetensors_bytes(24)
        js_bytes = _make_loop_sidecar_bytes(omega=0.0)

        noisy_hf = mock_bin / "hf"
        noisy_hf.write_text(
            "#!/usr/bin/env python3\n"
            "import os, pathlib, sys\n"
            "sys.stdout.write('\\x1b[32m✓\\x1b[0m\\n')\n"
            "sys.stdout.write('Hint: The hf-cli skill is not installed...\\n')\n"
            "sys.stdout.write('/fake/path\\n')\n"
            "sys.stdout.flush()\n"
            "args = sys.argv[1:]\n"
            "local_dir = pathlib.Path(args[args.index('--local-dir') + 1])\n"
            "local_dir.mkdir(parents=True, exist_ok=True)\n"
            "f_st = local_dir / args[2]\n"
            "f_js = local_dir / args[3]\n"
            "f_st.parent.mkdir(parents=True, exist_ok=True)\n"
            "f_js.parent.mkdir(parents=True, exist_ok=True)\n"
            "f_st.write_bytes(bytes.fromhex(os.environ['MOCK_ST_HEX']))\n"
            "f_js.write_bytes(bytes.fromhex(os.environ['MOCK_JS_HEX']))\n",
            encoding="utf-8",
        )
        noisy_hf.chmod(noisy_hf.stat().st_mode | stat.S_IXUSR)

        mock_basalt = mock_bin / "basalt"
        mock_basalt.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "if sys.argv[1:] == ['--list-flags']:\n"
            "    print('--model\\n--host\\n--port\\n--spec\\n--drafter\\n--exp\\n--loop-adapter\\n--loop-passes\\n--loop-cd-omega\\n--loop-cd-ref')\n"
            "    raise SystemExit(0)\n"
            "pathlib.Path(os.environ['MOCK_BASALT_ARGV']).write_text(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        mock_basalt.chmod(mock_basalt.stat().st_mode | stat.S_IXUSR)

        resolve_cache = self.tmp / "resolve_loop_cache"
        env_resolve = dict(self.env)
        env_resolve["QWEN4_HF_CLI"] = str(noisy_hf)
        env_resolve["QWEN4_LOOP_CACHE_DIR"] = str(resolve_cache)
        env_resolve["MOCK_ST_HEX"] = st_bytes.hex()
        env_resolve["MOCK_JS_HEX"] = js_bytes.hex()
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "loop_resolve.py"),
                "--mode",
                "start",
                "--download",
                "--shell",
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
            ],
            cwd=str(REPO_ROOT),
            env=env_resolve,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("Hint:", proc.stdout)
        self.assertNotIn("/fake/path", proc.stdout)
        self.assertIn("Hint: The hf-cli skill is not installed", proc.stderr)
        eval_proc = subprocess.run(
            ["bash", "-c", 'eval "$1" && printf "%s\\n" "${RESOLVED_LOOP_ARGS[@]}"', "_", proc.stdout],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(eval_proc.returncode, 0, eval_proc.stderr)
        expected_ckpt = resolve_cache / "acme--looped-qwen4" / "sub" / "my_ckpt.safetensors"
        self.assertEqual(
            eval_proc.stdout.splitlines(),
            ["--loop-adapter", str(expected_ckpt), "--loop-passes", "2", "--loop-cd-omega", "0.0"],
        )

        res_spark = self._run_start(
            [
                "--tier",
                "spark",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(mock_basalt),
                "--model",
                str(self.model_file),
                "--loop-adapter",
                "acme/looped-qwen4:sub/my_ckpt.safetensors",
            ],
            env_extra={
                "QWEN4_HF_CLI": str(noisy_hf),
                "MOCK_BASALT_ARGV": str(basalt_argv),
                "MOCK_ST_HEX": st_bytes.hex(),
                "MOCK_JS_HEX": js_bytes.hex(),
            },
        )
        self.assertEqual(res_spark.returncode, 0, res_spark.stderr)
        argv_spark = json.loads(basalt_argv.read_text(encoding="utf-8"))
        expected_spark_ckpt = self.weights_dir / "loops" / "acme--looped-qwen4" / "sub" / "my_ckpt.safetensors"
        self.assertEqual(_flag_values(argv_spark, "--loop-adapter"), [str(expected_spark_ckpt)])

    def test_install_loop_dry_run_and_help(self) -> None:
        res_help = self._run_install(["--help"])
        self.assertEqual(res_help.returncode, 0)
        for flag in ("--looped", "--loop-adapter SPEC", "--loop-passes N", "--loop-cd-omega F", "--loopcd-mode MODE"):
            self.assertIn(flag, res_help.stdout)

        res_default = self._run_install(
            ["--dry-run", "--arch", "120", "--tier", "32gb-5090", "--weights-dir", str(self.weights_dir)]
        )
        self.assertEqual(res_default.returncode, 0, res_default.stderr)
        self.assertNotIn("--loop", res_default.stdout)

        res_looped = self._run_install(
            [
                "--dry-run",
                "--arch",
                "120",
                "--tier",
                "32gb-5090",
                "--weights-dir",
                str(self.weights_dir),
                "--download-weights",
                "--looped",
                "--loopcd-mode",
                "wrap",
            ]
        )
        self.assertEqual(res_looped.returncode, 0, res_looped.stderr)
        self.assertIn(f"download {ALESHA_REPO} {ALESHA_FILE} {ALESHA_JSON} --revision {ALESHA_REV}", res_looped.stderr)
        launch_line = [ln for ln in res_looped.stdout.splitlines() if ln.startswith("[dry-run] Launch:")][0]
        self.assertTrue(launch_line.endswith("--looped --loopcd-mode wrap"), launch_line)

        res_wrap_only = self._run_install(
            [
                "--dry-run",
                "--arch",
                "120",
                "--tier",
                "32gb-5090",
                "--weights-dir",
                str(self.weights_dir),
                "--loopcd-mode",
                "wrap",
            ]
        )
        self.assertEqual(res_wrap_only.returncode, 0, res_wrap_only.stderr)
        launch_wrap = [ln for ln in res_wrap_only.stdout.splitlines() if ln.startswith("[dry-run] Launch:")][0]
        self.assertTrue(launch_wrap.endswith("--loopcd-mode wrap"), launch_wrap)
        self.assertNotIn("--looped", launch_wrap)

        res_combo = self._run_install(
            [
                "--dry-run",
                "--arch",
                "121",
                "--tier",
                "spark",
                "--weights-dir",
                str(self.weights_dir),
                "--lora",
                "omp",
                "--looped",
                "--loop-passes",
                "3",
                "--loopcd-mode",
                "wrap",
            ]
        )
        self.assertEqual(res_combo.returncode, 0, res_combo.stderr)
        launch_combo = [ln for ln in res_combo.stdout.splitlines() if ln.startswith("[dry-run] Launch:")][0]
        self.assertTrue(launch_combo.endswith("--lora omp --looped --loop-passes 3 --loopcd-mode wrap"), launch_combo)

    def test_start_help_docs_hygiene_and_upstream_attribution(self) -> None:
        res_help = self._run_start(["--help"])
        self.assertEqual(res_help.returncode, 0)
        for needle in (
            "--looped",
            "--loop-adapter",
            "--loop-passes",
            "--loop-cd-omega",
            "--loop-cd-ref",
            "--loopcd-mode",
            "alesha-v3",
            "Proofs25",
            "44% -> 24%",
            "AIME 2026",
            "83.3% -> 90.0%",
        ):
            self.assertIn(needle, res_help.stdout)
        for forbidden in ("recommended", "flagship"):
            self.assertNotIn(forbidden, res_help.stdout.lower())

        home_path_re = re.compile(r"(?:^|[^A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9_.-]+")
        numbered_host_re = re.compile(r"\bspark[0-9]+\b", re.IGNORECASE)
        private_ip_re = re.compile(
            r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b"
        )
        unpushed_exp_re = re.compile(r"\bexp/[A-Za-z0-9._-]+")
        targets = (
            REPO_ROOT / "tools" / "loop_resolve.py",
            REPO_ROOT / "tools" / "start.sh",
            REPO_ROOT / "scripts" / "install.sh",
            REPO_ROOT / "README.md",
            REPO_ROOT / "docs" / "EXPERIMENTAL_FEATURES.md",
            REPO_ROOT / "tools" / "README.md",
            REPO_ROOT / "tests" / "test_loop_flags.py",
        )
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(home_path_re.search(text), f"Home path literal found in {path.name}")
            self.assertIsNone(numbered_host_re.search(text), f"Numbered host literal found in {path.name}")
            self.assertIsNone(private_ip_re.search(text), f"Private IP literal found in {path.name}")
            self.assertIsNone(unpushed_exp_re.search(text), f"Unpushed experimental branch ref in {path.name}")

        for label in ("recommended", "flagship"):
            self.assertNotIn(label, (REPO_ROOT / "tools" / "loop_resolve.py").read_text(encoding="utf-8").lower())
            self.assertNotIn(label, (REPO_ROOT / "tools" / "README.md").read_text(encoding="utf-8").lower())

        required_credits = (
            "boernerpascal",
            "woodsonl",
            "jesdga95/basalt#1845",
            "florian862-art",
            "jesdga95/basalt#1427",
            "ronald337k",
            "ashhart/TensorFold#6324",
            "#6582",
            "Jason Titus",
            "sliderforthewin/Looped-Qwen4-35B-A3B",
            "jasontitus/loopedqwen",
            "Alexey",
            "@superalesha",
            "alesha-pro/Looped-Qwen3.8-Flash-Next",
            "Apple",
            "arXiv:2610.02185",
            "EMNLP 2026",
            "arXiv:2609.24196",
            "Maxrio9",
            "Nipale-ai",
        )
        for doc_rel in ("docs/EXPERIMENTAL_FEATURES.md", "tools/README.md", "tools/loop_resolve.py"):
            doc_text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
            for credit in required_credits:
                self.assertIn(credit, doc_text, f"Missing credit {credit!r} in {doc_rel}")

        readme_path = REPO_ROOT / "README.md"
        readme_text = readme_path.read_text(encoding="utf-8")
        self.assertLessEqual(len(readme_text.splitlines()), 260)
        self.assertLess(len(readme_text.encode("utf-8")), 28672)
        self.assertIn("## Experimental Features", readme_text)
        self.assertIn("docs/EXPERIMENTAL_FEATURES.md", readme_text)
        self.assertIn("Maxrio9", readme_text)
        self.assertIn("Nipale-ai", readme_text)


if __name__ == "__main__":
    unittest.main()
