#!/usr/bin/env python3
"""Unit and dry-run integration tests for optional harness --lora flags.

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Runs hermetically without GPU access, network calls, or mutating real user caches.
"""

from __future__ import annotations

import json
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
START_SH = REPO_ROOT / "tools" / "start.sh"
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"

sys.path.insert(0, str(TOOLS_DIR))
import lora_resolve  # noqa: E402

HERMES_REPO = "harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview"
OMP_REPO = "wolfiesch/Qwen4-35B-A3B-omp-v3-lora"


def _make_peft_dir(path: Path, *, config: bool = True, weights: bool = True) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if config:
        (path / "adapter_config.json").write_text('{"peft_type":"LORA","r":16,"lora_alpha":32}\n', encoding="utf-8")
    if weights:
        (path / "adapter_model.safetensors").write_bytes(b"mock-safetensors")
    return path


def _make_hf_hub_snapshot(
    hub_root: Path,
    repo_id: str,
    rev: str,
    *,
    config: bool = True,
    weights: bool = True,
    readme: bool = True,
    write_ref_main: bool = False,
) -> Path:
    owner, repo = repo_id.split("/", 1)
    repo_dir = hub_root / f"models--{owner}--{repo}"
    blobs_dir = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / rev
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    if readme:
        blob = blobs_dir / f"readme-{rev}"
        blob.write_text("# mock adapter\n", encoding="utf-8")
        (snap_dir / "README.md").symlink_to(os.path.relpath(blob, snap_dir))
    if config:
        blob = blobs_dir / f"cfg-{rev}"
        blob.write_text('{"peft_type":"LORA","r":16,"lora_alpha":32}\n', encoding="utf-8")
        (snap_dir / "adapter_config.json").symlink_to(os.path.relpath(blob, snap_dir))
    if weights:
        blob = blobs_dir / f"st-{rev}"
        blob.write_bytes(b"mock-safetensors")
        (snap_dir / "adapter_model.safetensors").symlink_to(os.path.relpath(blob, snap_dir))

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
            return [t for t in tokens if not t.startswith("CUDA_DEVICE_ORDER=") and not t.startswith("CUDA_VISIBLE_DEVICES=")]
    raise AssertionError(f"Could not find dry-run command line in stdout:\n{stdout}")


def _extract_lora_args(tokens: list[str]) -> list[str]:
    values: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == "--lora":
            assert i + 1 < len(tokens), f"Dangling --lora in {tokens}"
            values.append(tokens[i + 1])
            i += 2
        else:
            i += 1
    return values


class TestLoraResolveUnit(unittest.TestCase):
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
        os.environ.pop("QWEN4_LORA_CACHE_DIR", None)
        os.environ.pop("QWEN4_DISCOVERY_ROOTS", None)
        os.environ.pop("QWEN4_HF_CLI", None)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._old_env)
        self._tmp.cleanup()

    def test_parse_presets_and_scales(self) -> None:
        for raw, expected_preset, expected_repo, expected_scale in (
            ("hermes", "hermes", HERMES_REPO, "1.0"),
            ("HERMES", "hermes", HERMES_REPO, "1.0"),
            ("hermes:1.0", "hermes", HERMES_REPO, "1.0"),
            ("hermes:0.8", "hermes", HERMES_REPO, "0.8"),
            ("omp", "omp", OMP_REPO, "1.0"),
            ("omp:0.8", "omp", OMP_REPO, "0.8"),
            ("omp:0.0", "omp", OMP_REPO, "0.0"),
            ("omp:-0.5", "omp", OMP_REPO, "-0.5"),
        ):
            parsed = lora_resolve.parse_lora_spec(raw)
            self.assertEqual(parsed.kind, "preset", raw)
            self.assertEqual(parsed.preset, expected_preset, raw)
            self.assertEqual(parsed.repo_id, expected_repo, raw)
            self.assertEqual(parsed.scale, expected_scale, raw)

    def test_parse_hf_repo_and_local_paths(self) -> None:
        repo = lora_resolve.parse_lora_spec("acme/qwen4-adapter:0.75")
        self.assertEqual(repo.kind, "hf_repo")
        self.assertEqual(repo.repo_id, "acme/qwen4-adapter")
        self.assertEqual(repo.scale, "0.75")

        rel = lora_resolve.parse_lora_spec("./my-lora:0.6")
        self.assertEqual(rel.kind, "local")
        self.assertEqual(rel.target, "./my-lora")
        self.assertEqual(rel.scale, "0.6")

        home_rel = lora_resolve.parse_lora_spec("~/loras/custom")
        self.assertEqual(home_rel.kind, "local")
        self.assertEqual(home_rel.target, "~/loras/custom")
        self.assertEqual(home_rel.scale, "1.0")

        colon_dir = _make_peft_dir(self.tmp / "adapter:v1")
        parsed_colon = lora_resolve.parse_lora_spec(str(colon_dir))
        self.assertEqual(parsed_colon.kind, "local")
        self.assertEqual(parsed_colon.target, str(colon_dir))
        self.assertEqual(parsed_colon.scale, "1.0")

    def test_parse_off_and_reset(self) -> None:
        self.assertEqual(lora_resolve.parse_lora_spec("off").kind, "off")
        self.assertEqual(lora_resolve.parse_lora_spec("none").kind, "off")
        entries = lora_resolve.resolve_lora_specs(["hermes", "off"], dry_run=True, quiet=True)
        self.assertEqual(entries, [])

    def test_parse_invalid_specs_rejected(self) -> None:
        for bad in (
            "",
            "   ",
            "hermes:",
            ":1.0",
            "hermes:nan",
            "hermes:inf",
            "hermes:-inf",
            "hermes:abc",
            "hermes: 1.0",
            "hermes:1_0",
            "unknown-preset",
            "a/b/c",
        ):
            with self.assertRaises(lora_resolve.LoraSpecError, msg=f"expected failure for {bad!r}"):
                lora_resolve.parse_lora_spec(bad)

    def test_cache_rejects_partial_hf_snapshot_readme_only(self) -> None:
        hub_root = Path(os.environ["HF_HUB_CACHE"])
        _make_hf_hub_snapshot(hub_root, HERMES_REPO, "rev_readme_only", config=False, weights=False, readme=True)
        _make_hf_hub_snapshot(hub_root, OMP_REPO, "rev_no_weights", config=True, weights=False, readme=True)
        self.assertIsNone(lora_resolve.find_cached_hf_adapter(HERMES_REPO))
        self.assertIsNone(lora_resolve.find_cached_hf_adapter(OMP_REPO))

    def test_cache_accepts_complete_symlinked_hf_snapshot_and_prefers_refs_main(self) -> None:
        hub_root = Path(os.environ["HF_HUB_CACHE"])
        snap_main = _make_hf_hub_snapshot(hub_root, HERMES_REPO, "rev_main_111", write_ref_main=True)
        time.sleep(0.02)
        _make_hf_hub_snapshot(hub_root, HERMES_REPO, "rev_other_222", write_ref_main=False)

        found = lora_resolve.find_cached_hf_adapter(HERMES_REPO)
        self.assertIsNotNone(found)
        self.assertEqual(found, snap_main)
        self.assertIn("snapshots", str(found))
        self.assertNotIn("blobs", str(found))

    def test_cache_staging_dir_hit_and_incomplete_miss(self) -> None:
        weights_dir = self.tmp / "weights"
        partial = _make_peft_dir(weights_dir / "loras" / "harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview", weights=False)
        self.assertTrue(partial.is_dir())
        self.assertIsNone(lora_resolve.find_cached_hf_adapter(HERMES_REPO, weights_dir=str(weights_dir)))

        complete = _make_peft_dir(weights_dir / "loras" / "harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview")
        found = lora_resolve.find_cached_hf_adapter(HERMES_REPO, weights_dir=str(weights_dir))
        self.assertEqual(found, complete)

    def test_local_dir_missing_files_fails_closed(self) -> None:
        incomplete = _make_peft_dir(self.tmp / "bad_local", weights=False)
        with self.assertRaises(lora_resolve.LoraSpecError) as ctx:
            lora_resolve.resolve_lora_specs([str(incomplete)], dry_run=False, quiet=True)
        self.assertIn("adapter_model.safetensors", str(ctx.exception))


class TestStartAndInstallLoraCli(unittest.TestCase):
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
        self.env.pop("QWEN4_LORA", None)
        self.env.pop("QWEN4_LORA_CACHE_DIR", None)
        self.env.pop("QWEN4_HF_CLI", None)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_start(self, args: list[str], *, env_extra: dict[str, str] | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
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

    def _run_install(self, args: list[str], *, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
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
            self.assertEqual(_extract_lora_args(tokens), [], f"unexpected --lora for default tier {tier}")

    def test_start_hermes_uncached_and_cached_dry_run(self) -> None:
        # Uncached (with partial README-only HF snapshot that must be ignored)
        _make_hf_hub_snapshot(self.hf_hub, HERMES_REPO, "partial_rev", config=False, weights=False, readme=True)
        res = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora", "hermes"],
            env_extra={"QWEN4_DISCOVERY_ROOTS": ""},
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("not cached; would run:", res.stderr)
        self.assertIn(HERMES_REPO, res.stderr)
        tokens = _extract_cmd_tokens(res.stdout)
        expected_dir = self.weights_dir / "loras" / "harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview"
        self.assertEqual(_extract_lora_args(tokens), [f"{expected_dir}:1.0"])

        # Complete HF Hub snapshot cache hit
        snap = _make_hf_hub_snapshot(self.hf_hub, HERMES_REPO, "good_rev", write_ref_main=True)
        res_cached = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora", "hermes"],
            env_extra={"QWEN4_DISCOVERY_ROOTS": ""},
        )
        self.assertEqual(res_cached.returncode, 0, res_cached.stderr)
        self.assertIn(f"-> cached {snap}", res_cached.stderr)
        tokens_cached = _extract_cmd_tokens(res_cached.stdout)
        self.assertEqual(_extract_lora_args(tokens_cached), [f"{snap}:1.0"])

    def test_start_omp_scales_and_equals_form(self) -> None:
        snap = _make_hf_hub_snapshot(self.hf_hub, OMP_REPO, "omp_rev", write_ref_main=True)
        res1 = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora", "omp"],
            env_extra={"QWEN4_DISCOVERY_ROOTS": ""},
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)
        self.assertEqual(_extract_lora_args(_extract_cmd_tokens(res1.stdout)), [f"{snap}:1.0"])

        res2 = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora=omp:0.8"],
            env_extra={"QWEN4_DISCOVERY_ROOTS": ""},
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        self.assertEqual(_extract_lora_args(_extract_cmd_tokens(res2.stdout)), [f"{snap}:0.8"])

    def test_start_custom_hf_repo_local_dir_and_spaces(self) -> None:
        rel_parent = self.tmp / "work"
        rel_parent.mkdir()
        rel_adapter = _make_peft_dir(rel_parent / "my adapter")

        res = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--lora",
                "./my adapter:0.6",
                "--lora",
                "org/custom-lora:0.75",
            ],
            cwd=rel_parent,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        loras = _extract_lora_args(_extract_cmd_tokens(res.stdout))
        expected_custom = self.weights_dir / "loras" / "org--custom-lora"
        self.assertEqual(loras, [f"{rel_adapter}:0.6", f"{expected_custom}:0.75"])

    def test_start_repeatable_stacking_and_env_override(self) -> None:
        custom_dir = _make_peft_dir(self.tmp / "custom_local")
        res = self._run_start(
            [
                "--tier",
                "96gb",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--lora",
                "hermes",
                "--lora",
                "omp:0.5",
                "--lora",
                f"{custom_dir}:0.25",
            ]
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        loras = _extract_lora_args(_extract_cmd_tokens(res.stdout))
        self.assertEqual(
            loras,
            [
                f"{self.weights_dir / 'loras' / 'harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview'}:1.0",
                f"{self.weights_dir / 'loras' / 'wolfiesch--Qwen4-35B-A3B-omp-v3-lora'}:0.5",
                f"{custom_dir}:0.25",
            ],
        )

        # Env default used when no --lora CLI flag passed
        res_env = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run"],
            env_extra={"QWEN4_LORA": "hermes"},
        )
        self.assertEqual(res_env.returncode, 0, res_env.stderr)
        self.assertEqual(
            _extract_lora_args(_extract_cmd_tokens(res_env.stdout)),
            [f"{self.weights_dir / 'loras' / 'harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview'}:1.0"],
        )

        # CLI --lora off overrides QWEN4_LORA
        res_off = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora", "off"],
            env_extra={"QWEN4_LORA": "hermes"},
        )
        self.assertEqual(res_off.returncode, 0, res_off.stderr)
        self.assertEqual(_extract_lora_args(_extract_cmd_tokens(res_off.stdout)), [])

    def test_start_raw_passthrough_no_collision(self) -> None:
        res_only_raw = self._run_start(
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--", "--lora", "/raw/dir:0.4"]
        )
        self.assertEqual(res_only_raw.returncode, 0, res_only_raw.stderr)
        self.assertEqual(_extract_lora_args(_extract_cmd_tokens(res_only_raw.stdout)), ["/raw/dir:0.4"])

        res_both = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--lora",
                "hermes",
                "--",
                "--lora",
                "/raw/dir:0.4",
            ]
        )
        self.assertEqual(res_both.returncode, 0, res_both.stderr)
        self.assertEqual(
            _extract_lora_args(_extract_cmd_tokens(res_both.stdout)),
            [
                f"{self.weights_dir / 'loras' / 'harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview'}:1.0",
                "/raw/dir:0.4",
            ],
        )

    def test_start_error_exits(self) -> None:
        incomplete = _make_peft_dir(self.tmp / "incomplete", weights=False)
        for bad_args in (
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--lora"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--lora", "--dry-run"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--lora="],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora", "bogus"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--dry-run", "--lora", "hermes:nan"],
            ["--tier", "32gb-5090", "--model", str(self.model_file), "--lora", str(incomplete)],
        ):
            res = self._run_start(bad_args)
            self.assertEqual(res.returncode, 2, f"expected exit 2 for {bad_args}, got {res.returncode}: {res.stderr}")

    def test_start_live_mock_hf_download_cache_reuse_and_basalt_check(self) -> None:
        mock_bin = self.tmp / "mock_bin"
        mock_bin.mkdir()
        hf_log = self.tmp / "hf_calls.log"
        basalt_argv = self.tmp / "basalt_argv.json"

        mock_hf = mock_bin / "hf"
        mock_hf.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "log_path = pathlib.Path(os.environ['MOCK_HF_LOG'])\n"
            "with log_path.open('a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "args = sys.argv[1:]\n"
            "local_dir = pathlib.Path(args[args.index('--local-dir') + 1])\n"
            "local_dir.mkdir(parents=True, exist_ok=True)\n"
            "(local_dir / 'adapter_config.json').write_text('{\"peft_type\":\"LORA\",\"r\":16,\"lora_alpha\":32}\\n')\n"
            "(local_dir / 'adapter_model.safetensors').write_bytes(b'mock')\n",
            encoding="utf-8",
        )
        mock_hf.chmod(mock_hf.stat().st_mode | stat.S_IXUSR)

        mock_basalt = mock_bin / "basalt"
        mock_basalt.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "if sys.argv[1:] == ['--list-flags']:\n"
            "    print('--model\\n--host\\n--port\\n--lora\\n--spec')\n"
            "    raise SystemExit(0)\n"
            "pathlib.Path(os.environ['MOCK_BASALT_ARGV']).write_text(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        mock_basalt.chmod(mock_basalt.stat().st_mode | stat.S_IXUSR)

        env_extra = {
            "QWEN4_HF_CLI": str(mock_hf),
            "MOCK_HF_LOG": str(hf_log),
            "MOCK_BASALT_ARGV": str(basalt_argv),
        }

        # Run 1: auto-downloads via mock hf, passes cached dir:1.0 to mock basalt
        res1 = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(mock_basalt),
                "--model",
                str(self.model_file),
                "--lora",
                "hermes",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res1.returncode, 0, res1.stderr)
        calls = [json.loads(line) for line in hf_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:4], ["download", HERMES_REPO, "adapter_config.json", "adapter_model.safetensors"])
        argv1 = json.loads(basalt_argv.read_text(encoding="utf-8"))
        expected_dir = self.weights_dir / "loras" / "harness-hub--Qwen4-35B-A3B-hermes-adapted-xhigh-preview"
        self.assertEqual(_extract_lora_args(argv1), [f"{expected_dir}:1.0"])

        # Run 2: reuses staged cache without invoking mock hf again
        res2 = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(mock_basalt),
                "--model",
                str(self.model_file),
                "--lora",
                "hermes:0.9",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res2.returncode, 0, res2.stderr)
        calls2 = [json.loads(line) for line in hf_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(calls2), 1)
        argv2 = json.loads(basalt_argv.read_text(encoding="utf-8"))
        self.assertEqual(_extract_lora_args(argv2), [f"{expected_dir}:0.9"])

        # Mock basalt without --lora in --list-flags fails fast with exit 2
        old_basalt = mock_bin / "basalt_no_lora"
        old_basalt.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if sys.argv[1:] == ['--list-flags']:\n"
            "    print('--model\\n--host\\n--port\\n--spec')\n"
            "    raise SystemExit(0)\n"
            "raise AssertionError('should not be executed')\n",
            encoding="utf-8",
        )
        old_basalt.chmod(old_basalt.stat().st_mode | stat.S_IXUSR)
        res_old = self._run_start(
            [
                "--tier",
                "32gb-5090",
                "--pack-kind",
                "bundled",
                "--basalt-bin",
                str(old_basalt),
                "--model",
                str(self.model_file),
                "--lora",
                "hermes",
            ],
            env_extra=env_extra,
        )
        self.assertEqual(res_old.returncode, 2)
        self.assertIn("does not support load-time --lora", res_old.stderr)
        self.assertIn("--list-flags", res_old.stderr)

    def test_start_help_documents_presets_and_tradeoffs(self) -> None:
        res = self._run_start(["--help"])
        self.assertEqual(res.returncode, 0)
        for needle in (
            "--lora",
            "default: off",
            "opt-in experimental",
            "omp",
            "wolfiesch",
            OMP_REPO,
            "+16.67 pp",
            "2.02x",
            "hermes",
            "harness-hub",
            HERMES_REPO,
            "repeatable",
        ):
            self.assertIn(needle, res.stdout)
        kv_lines = [ln for ln in res.stdout.splitlines() if "--kv <fmt>" in ln]
        self.assertEqual(len(kv_lines), 1, f"expected one --kv <fmt> help line, got: {kv_lines}")
        self.assertIn("nvfp4", kv_lines[0])
        for forbidden in ("recommended", "flagship"):
            self.assertNotIn(forbidden, res.stdout.lower())

    def test_uncached_hf_stdout_noise_does_not_break_shell_eval_or_spark_start(self) -> None:
        mock_bin = self.tmp / "mock_noisy_bin"
        mock_bin.mkdir()
        basalt_argv = self.tmp / "noisy_basalt_argv.json"

        noisy_hf = mock_bin / "hf"
        noisy_hf.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "sys.stdout.write('\\x1b[32m✓\\x1b[0m\\n')\n"
            "sys.stdout.write('Hint: The hf-cli skill is not installed...\\n')\n"
            "sys.stdout.write('/fake/path\\n')\n"
            "sys.stdout.flush()\n"
            "args = sys.argv[1:]\n"
            "local_dir = pathlib.Path(args[args.index('--local-dir') + 1])\n"
            "local_dir.mkdir(parents=True, exist_ok=True)\n"
            "(local_dir / 'adapter_config.json').write_text('{\"peft_type\":\"LORA\",\"r\":16,\"lora_alpha\":32}\\n')\n"
            "(local_dir / 'adapter_model.safetensors').write_bytes(b'mock')\n",
            encoding="utf-8",
        )
        noisy_hf.chmod(noisy_hf.stat().st_mode | stat.S_IXUSR)

        mock_basalt = mock_bin / "basalt"
        mock_basalt.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, pathlib, sys\n"
            "if sys.argv[1:] == ['--list-flags']:\n"
            "    print('--model\\n--host\\n--port\\n--lora\\n--spec\\n--drafter\\n--exp')\n"
            "    raise SystemExit(0)\n"
            "pathlib.Path(os.environ['MOCK_BASALT_ARGV']).write_text(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        mock_basalt.chmod(mock_basalt.stat().st_mode | stat.S_IXUSR)

        # 1) Direct lora_resolve.py --mode start --download --shell produces valid shell assignments only
        resolve_cache = self.tmp / "resolve_cache"
        env_resolve = dict(self.env)
        env_resolve["QWEN4_HF_CLI"] = str(noisy_hf)
        env_resolve["QWEN4_LORA_CACHE_DIR"] = str(resolve_cache)
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "lora_resolve.py"),
                "--mode",
                "start",
                "--download",
                "--shell",
                "--",
                "omp",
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
            ["bash", "-c", 'eval "$1" && printf "%s\\n" "${RESOLVED_LORA_ARGS[@]}"', "_", proc.stdout],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(eval_proc.returncode, 0, eval_proc.stderr)
        expected_resolve_dir = resolve_cache / "wolfiesch--Qwen4-35B-A3B-omp-v3-lora"
        self.assertEqual(eval_proc.stdout.splitlines(), ["--lora", f"{expected_resolve_dir}:1.0"])

        # 2) End-to-end tools/start.sh --tier spark --lora omp without --dry-run on uncached staging dir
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
                "--lora",
                "omp",
            ],
            env_extra={
                "QWEN4_HF_CLI": str(noisy_hf),
                "MOCK_BASALT_ARGV": str(basalt_argv),
            },
        )
        self.assertEqual(res_spark.returncode, 0, res_spark.stderr)
        argv_spark = json.loads(basalt_argv.read_text(encoding="utf-8"))
        expected_spark_dir = self.weights_dir / "loras" / "wolfiesch--Qwen4-35B-A3B-omp-v3-lora"
        self.assertEqual(_extract_lora_args(argv_spark), [f"{expected_spark_dir}:1.0"])

    def test_start_spark_merges_passthrough_exp_flags(self) -> None:
        def _extract_exp_args(tokens: list[str]) -> list[str]:
            vals: list[str] = []
            i = 0
            while i < len(tokens):
                if tokens[i] == "--exp":
                    self.assertLess(i + 1, len(tokens))
                    vals.append(tokens[i + 1])
                    i += 2
                elif tokens[i].startswith("--exp="):
                    vals.append(tokens[i].split("=", 1)[1])
                    i += 1
                else:
                    i += 1
            return vals

        res_merge = self._run_start(
            [
                "--tier",
                "spark",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--",
                "--exp",
                "prefill_p2=1",
            ]
        )
        self.assertEqual(res_merge.returncode, 0, res_merge.stderr)
        self.assertEqual(
            _extract_exp_args(_extract_cmd_tokens(res_merge.stdout)),
            ["q80p_2048=1,prefill_p2=1"],
        )

        res_override = self._run_start(
            [
                "--tier",
                "spark",
                "--model",
                str(self.model_file),
                "--dry-run",
                "--",
                "--exp",
                "q80p_2048=0,prefill_p2=1",
            ]
        )
        self.assertEqual(res_override.returncode, 0, res_override.stderr)
        self.assertEqual(
            _extract_exp_args(_extract_cmd_tokens(res_override.stdout)),
            ["q80p_2048=0,prefill_p2=1"],
        )

    def test_public_safety_hygiene(self) -> None:
        import re

        home_path_re = re.compile(r"(?:^|[^A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9_.-]+")
        numbered_host_re = re.compile(r"\bspark[0-9]+\b", re.IGNORECASE)
        private_ip_re = re.compile(
            r"\b(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)\b"
        )
        unpushed_exp_re = re.compile(r"\bexp/[A-Za-z0-9._-]+")
        targets = (
            REPO_ROOT / "tools" / "lora_resolve.py",
            REPO_ROOT / "tools" / "start.sh",
            REPO_ROOT / "scripts" / "install.sh",
            REPO_ROOT / "README.md",
            REPO_ROOT / "tools" / "README.md",
        )
        for path in targets:
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(home_path_re.search(text), f"Home path literal found in {path.name}")
            self.assertIsNone(numbered_host_re.search(text), f"Numbered host literal found in {path.name}")
            self.assertIsNone(private_ip_re.search(text), f"Private IP literal found in {path.name}")
            self.assertIsNone(unpushed_exp_re.search(text), f"Unpushed experimental branch ref in {path.name}")

        for label in ("recommended", "flagship"):
            self.assertNotIn(label, (REPO_ROOT / "tools" / "lora_resolve.py").read_text(encoding="utf-8").lower())
            self.assertNotIn(label, (REPO_ROOT / "tools" / "README.md").read_text(encoding="utf-8").lower())

    def test_install_lora_dry_run_and_help(self) -> None:
        res_help = self._run_install(["--help"])
        self.assertEqual(res_help.returncode, 0)
        self.assertIn("--lora SPEC", res_help.stdout)

        res_default = self._run_install(
            ["--dry-run", "--arch", "120", "--tier", "32gb-5090", "--weights-dir", str(self.weights_dir)]
        )
        self.assertEqual(res_default.returncode, 0, res_default.stderr)
        self.assertNotIn("--lora", res_default.stdout)

        res_hermes = self._run_install(
            [
                "--dry-run",
                "--arch",
                "120",
                "--tier",
                "32gb-5090",
                "--weights-dir",
                str(self.weights_dir),
                "--download-weights",
                "--lora",
                "hermes",
            ]
        )
        self.assertEqual(res_hermes.returncode, 0, res_hermes.stderr)
        self.assertIn(f"download {HERMES_REPO} adapter_config.json adapter_model.safetensors", res_hermes.stderr)
        self.assertIn("[dry-run] Launch:", res_hermes.stdout)
        launch_line = [ln for ln in res_hermes.stdout.splitlines() if ln.startswith("[dry-run] Launch:")][0]
        self.assertTrue(launch_line.endswith("--lora hermes"), launch_line)

        res_spark = self._run_install(
            [
                "--dry-run",
                "--arch",
                "121",
                "--tier",
                "spark",
                "--weights-dir",
                str(self.weights_dir),
                "--lora",
                "omp:0.8",
                "--lora",
                "hermes",
            ]
        )
        self.assertEqual(res_spark.returncode, 0, res_spark.stderr)
        launch_spark = [ln for ln in res_spark.stdout.splitlines() if ln.startswith("[dry-run] Launch:")][0]
        self.assertIn("--lora omp:0.8 --lora hermes", launch_spark)

    def test_pro6000_prefill_p1_flags(self) -> None:
        def _exp_values(tokens: list[str]) -> list[str]:
            vals: list[str] = []
            i = 0
            while i < len(tokens):
                if tokens[i] == "--exp":
                    vals.append(tokens[i + 1])
                    i += 2
                else:
                    i += 1
            return vals

        for mode, expect_p1 in (("dflash2", True), ("plain", True), ("mtp", False)):
            res = subprocess.run(
                [
                    str(START_SH),
                    "--tier",
                    "96gb",
                    "--mode",
                    mode,
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"mode={mode}: {res.stderr}")
            tokens = _extract_cmd_tokens(res.stdout)
            exp_vals = _exp_values(tokens)
            self.assertEqual(len(exp_vals), 1, f"mode={mode}: expected single --exp, got {exp_vals}")
            parts = exp_vals[0].split(",")
            if expect_p1:
                self.assertIn("prefill_p1=1", parts, f"mode={mode}: missing prefill_p1=1 in {exp_vals[0]}")
            else:
                self.assertNotIn("prefill_p1=1", parts, f"mode={mode}: unexpected prefill_p1=1 in {exp_vals[0]}")

        res_merge = subprocess.run(
            [
                str(START_SH),
                "--tier",
                "96gb",
                "--dry-run",
                "--",
                "--exp",
                "custom_flag=1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_merge.returncode, 0, res_merge.stderr)
        tokens_merge = _extract_cmd_tokens(res_merge.stdout)
        exp_merge = _exp_values(tokens_merge)
        self.assertEqual(len(exp_merge), 1, f"expected merged --exp, got {exp_merge}")
        merged_parts = exp_merge[0].split(",")
        self.assertIn("prefill_p1=1", merged_parts)
        self.assertIn("custom_flag=1", merged_parts)


if __name__ == "__main__":
    unittest.main()
