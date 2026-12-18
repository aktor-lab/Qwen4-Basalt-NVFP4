"""Unit tests for DFly2-QSA as the default low-VRAM (16 GB, 64K) launcher config."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import check_engine

START_SH = REPO_ROOT / "tools" / "start.sh"
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"
ENGINE_PIN = REPO_ROOT / "ENGINE_PIN.json"

DFLY2_PIN_SHA = "6be1702950d5f15266829e9bed8e71fb13ae7411"
DFLY2_REPO = "aktor-lab/DFly2-QSA-Qwen4-35B-A3B"
DFLY2_REV = "2e61637d692b"
DFLY2_SHA256 = "a8f29cccc60aca794bcf5d8621ca3df3c54459aee6c7a8c9e52cde6c512d686a"


def _extract_cmd_tokens(stdout: str) -> list[str]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
    assert lines, f"no command output: {stdout!r}"
    tokens = shlex.split(lines[-1])
    while tokens and "=" in tokens[0] and not tokens[0].startswith("-"):
        tokens.pop(0)
    return tokens


def _flag_values(tokens: list[str], flag: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] == flag and i + 1 < len(tokens):
            out.append(tokens[i + 1])
            i += 2
        elif tokens[i].startswith(flag + "="):
            out.append(tokens[i].split("=", 1)[1])
            i += 1
        else:
            i += 1
    return out


class TestDfly216gbDefault(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp = Path(self._td.name)
        self.weights_dir = self.tmp / "weights"
        self.weights_dir.mkdir(parents=True, exist_ok=True)
        self.model_file = self.weights_dir / "Qwen4-35B-A3B-NVFP4.basalt"
        self.model_file.write_bytes(b"mock-pack")
        self.hf_home = self.tmp / "hf_home"
        self.hf_home.mkdir(parents=True, exist_ok=True)
        self.fake_home = self.tmp / "home"
        self.fake_home.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _base_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in (
                "QWEN4_DFLY2",
                "QWEN4_DFLASH2",
                "QWEN4_MODEL",
                "QWEN4_PACK_KIND",
                "QWEN4_EXPERT_PROFILE",
                "QWEN4_PLE_IO",
                "QWEN4_HOST_MEM_KIB",
                "QWEN4_DISCOVERY_ROOTS",
                "HF_HOME",
            )
        }
        env["HOME"] = str(self.fake_home)
        env["HF_HOME"] = str(self.hf_home)
        env["QWEN4_HOST_MEM_KIB"] = str(32 * 1024 * 1024)
        if extra:
            env.update(extra)
        return env

    def _run_start(
        self,
        args: list[str],
        *,
        env_extra: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(START_SH), *args],
            cwd=str(cwd or self.tmp),
            env=self._base_env(env_extra),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_16gb_default_is_dfly2_64k_ec6300_cp0(self) -> None:
        res = self._run_start(["--tier", "16gb", "--model", str(self.model_file), "--dry-run"])
        self.assertEqual(res.returncode, 0, res.stderr)
        tokens = _extract_cmd_tokens(res.stdout)

        self.assertEqual(_flag_values(tokens, "--max-context"), ["65536"])
        self.assertEqual(_flag_values(tokens, "--expert-cache"), ["6300"])
        self.assertEqual(_flag_values(tokens, "--checkpoint-pool-mib"), ["0"])
        self.assertEqual(_flag_values(tokens, "--kv"), ["int8"])
        self.assertEqual(_flag_values(tokens, "--kv-resident"), ["0"])
        self.assertEqual(_flag_values(tokens, "--max-running"), ["1"])
        self.assertEqual(_flag_values(tokens, "--dfly2-qsa"), ["<path/to/drafter_best.safetensors>"])
        self.assertIn("--mmap-experts", tokens)
        self.assertEqual(_flag_values(tokens, "--dflash2"), [])
        self.assertEqual(_flag_values(tokens, "--drafter"), [])
        self.assertEqual(_flag_values(tokens, "--spec"), [])
        self.assertEqual(_flag_values(tokens, "--exp"), [])
        prof_vals = _flag_values(tokens, "--expert-profile")
        self.assertEqual(len(prof_vals), 1)
        self.assertTrue(prof_vals[0].endswith("configs/profiles/qwen4exp-40x256-16gb.prof"))

        # --bench must preserve 64K default on 16gb DFly2 (not shrink to 8704)
        res_bench = self._run_start(
            ["--tier", "16gb", "--model", str(self.model_file), "--bench", "--dry-run"]
        )
        self.assertEqual(res_bench.returncode, 0, res_bench.stderr)
        btok = _extract_cmd_tokens(res_bench.stdout)
        self.assertEqual(_flag_values(btok, "--max-context"), ["65536"])
        self.assertEqual(_flag_values(btok, "--expert-cache"), ["6300"])
        self.assertEqual(_flag_values(btok, "--checkpoint-pool-mib"), ["0"])
        self.assertEqual(_flag_values(btok, "--prompt-cache"), ["0"])
        self.assertEqual(_flag_values(btok, "--answer-room"), ["0"])

    def test_16gb_speed_preset_and_8k_context_select_ec6875(self) -> None:
        for extra in (["--preset", "speed"], ["--preset", "8k-speed"], ["--context", "8704"]):
            with self.subTest(extra=extra):
                res = self._run_start(
                    ["--tier", "16gb", "--model", str(self.model_file), *extra, "--dry-run"]
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                tokens = _extract_cmd_tokens(res.stdout)
                self.assertEqual(_flag_values(tokens, "--max-context"), ["8704"])
                self.assertEqual(_flag_values(tokens, "--expert-cache"), ["6875"])
                self.assertEqual(_flag_values(tokens, "--checkpoint-pool-mib"), ["0"])
                self.assertEqual(len(_flag_values(tokens, "--dfly2-qsa")), 1)
                self.assertEqual(_flag_values(tokens, "--exp"), [])

        # Explicit --expert-cache override wins
        res_override = self._run_start(
            [
                "--tier",
                "16gb",
                "--model",
                str(self.model_file),
                "--context",
                "8704",
                "--expert-cache",
                "6300",
                "--dry-run",
            ]
        )
        self.assertEqual(res_override.returncode, 0, res_override.stderr)
        self.assertEqual(_flag_values(_extract_cmd_tokens(res_override.stdout), "--expert-cache"), ["6300"])

        # Explicit 64K context with --preset speed stays safe at ec=6300
        res_safe = self._run_start(
            [
                "--tier",
                "16gb",
                "--model",
                str(self.model_file),
                "--preset",
                "speed",
                "--context",
                "65536",
                "--dry-run",
            ]
        )
        self.assertEqual(res_safe.returncode, 0, res_safe.stderr)
        stok = _extract_cmd_tokens(res_safe.stdout)
        self.assertEqual(_flag_values(stok, "--max-context"), ["65536"])
        self.assertEqual(_flag_values(stok, "--expert-cache"), ["6300"])

        # --preset 64k selects 65536 / ec=6300
        res_64k = self._run_start(
            ["--tier", "16gb", "--model", str(self.model_file), "--preset", "64k", "--dry-run"]
        )
        self.assertEqual(res_64k.returncode, 0, res_64k.stderr)
        tok64 = _extract_cmd_tokens(res_64k.stdout)
        self.assertEqual(_flag_values(tok64, "--max-context"), ["65536"])
        self.assertEqual(_flag_values(tok64, "--expert-cache"), ["6300"])

    def test_16gb_dfly2_discovery_explicit_env_sibling_hf_and_errors(self) -> None:
        # 1. Explicit relative directory containing drafter_best.safetensors -> resolved absolute file
        rel_dir = self.tmp / "local_dfly2"
        rel_dir.mkdir()
        rel_file = rel_dir / "drafter_best.safetensors"
        rel_file.write_bytes(b"safetensors")
        res_rel = self._run_start(
            ["--tier", "16gb", "--model", str(self.model_file), "--dfly2", "local_dfly2", "--dry-run"],
            cwd=self.tmp,
        )
        self.assertEqual(res_rel.returncode, 0, res_rel.stderr)
        self.assertEqual(
            _flag_values(_extract_cmd_tokens(res_rel.stdout), "--dfly2-qsa"),
            [str(rel_file.resolve())],
        )

        # 2. Env QWEN4_DFLY2
        res_env = self._run_start(
            ["--tier", "16gb", "--model", str(self.model_file), "--dry-run"],
            env_extra={"QWEN4_DFLY2": str(rel_file)},
        )
        self.assertEqual(res_env.returncode, 0, res_env.stderr)
        self.assertEqual(
            _flag_values(_extract_cmd_tokens(res_env.stdout), "--dfly2-qsa"),
            [str(rel_file.resolve())],
        )

        # 3. HF cache discovery
        snap = self.hf_home / "hub" / "models--aktor-lab--DFly2-QSA-Qwen4-35B-A3B" / "snapshots" / DFLY2_REV
        snap.mkdir(parents=True)
        hf_file = snap / "drafter_best.safetensors"
        hf_file.write_bytes(b"safetensors")
        res_hf = self._run_start(["--tier", "16gb", "--model", str(self.model_file), "--dry-run"])
        self.assertEqual(res_hf.returncode, 0, res_hf.stderr)
        self.assertEqual(
            _flag_values(_extract_cmd_tokens(res_hf.stdout), "--dfly2-qsa"),
            [str(hf_file.resolve())],
        )

        # 4. Sibling DFly2-QSA-Qwen4-35B-A3B directory next to model takes priority over HF cache
        sib_dir = self.weights_dir / "DFly2-QSA-Qwen4-35B-A3B"
        sib_dir.mkdir()
        sib_file = sib_dir / "drafter_best.safetensors"
        sib_file.write_bytes(b"safetensors")
        res_sib = self._run_start(["--tier", "16gb", "--model", str(self.model_file), "--dry-run"])
        self.assertEqual(res_sib.returncode, 0, res_sib.stderr)
        self.assertEqual(
            _flag_values(_extract_cmd_tokens(res_sib.stdout), "--dfly2-qsa"),
            [str(sib_file.resolve())],
        )

        # 5. Live mode with missing drafter fails with exit 2 and download instructions
        sib_file.unlink()
        hf_file.unlink()
        res_missing = self._run_start(["--tier", "16gb", "--model", str(self.model_file)])
        self.assertEqual(res_missing.returncode, 2)
        self.assertIn(f"hf download {DFLY2_REPO} --revision {DFLY2_REV}", res_missing.stderr)

        # 6. Live mode capability guard when basalt binary lacks --dfly2-qsa
        mock_bin = self.tmp / "old_basalt"
        mock_bin.write_text("#!/usr/bin/env bash\necho --model\necho --spec\n", encoding="utf-8")
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)
        res_old = self._run_start(
            [
                "--tier",
                "16gb",
                "--basalt-bin",
                str(mock_bin),
                "--model",
                str(self.model_file),
                "--dfly2-qsa",
                str(rel_file),
            ]
        )
        self.assertEqual(res_old.returncode, 2)
        self.assertIn("does not support --dfly2-qsa", res_old.stderr)

    def test_16gb_fallback_modes_and_alias_preserved(self) -> None:
        # Alias --mode dfly2-qsa
        res_alias = self._run_start(
            ["--tier", "16gb", "--mode", "dfly2-qsa", "--model", str(self.model_file), "--dry-run"]
        )
        self.assertEqual(res_alias.returncode, 0, res_alias.stderr)
        atok = _extract_cmd_tokens(res_alias.stdout)
        self.assertEqual(_flag_values(atok, "--max-context"), ["65536"])
        self.assertEqual(_flag_values(atok, "--expert-cache"), ["6300"])
        self.assertEqual(_flag_values(atok, "--checkpoint-pool-mib"), ["0"])
        self.assertEqual(len(_flag_values(atok, "--dfly2-qsa")), 1)

        # --mode mtp
        res_mtp = self._run_start(
            ["--tier", "16gb", "--mode", "mtp", "--model", str(self.model_file), "--dry-run"]
        )
        self.assertEqual(res_mtp.returncode, 0, res_mtp.stderr)
        mtok = _extract_cmd_tokens(res_mtp.stdout)
        self.assertEqual(_flag_values(mtok, "--spec"), ["8"])
        self.assertEqual(_flag_values(mtok, "--drafter"), ["mtp"])
        self.assertEqual(_flag_values(mtok, "--max-context"), ["8704"])
        self.assertEqual(_flag_values(mtok, "--expert-cache"), ["6400"])
        self.assertEqual(_flag_values(mtok, "--checkpoint-pool-mib"), ["1024"])
        self.assertEqual(_flag_values(mtok, "--dfly2-qsa"), [])

        # --mode dflash2
        df2_dir = self.tmp / "RadixArk--Qwen4-35B-A3B-Dflash2"
        df2_dir.mkdir()
        res_df2 = self._run_start(
            [
                "--tier",
                "16gb",
                "--mode",
                "dflash2",
                "--dflash2",
                str(df2_dir),
                "--model",
                str(self.model_file),
                "--dry-run",
            ]
        )
        self.assertEqual(res_df2.returncode, 0, res_df2.stderr)
        dtok = _extract_cmd_tokens(res_df2.stdout)
        self.assertEqual(_flag_values(dtok, "--spec"), ["8"])
        self.assertEqual(_flag_values(dtok, "--dflash2"), [str(df2_dir.resolve())])
        self.assertEqual(_flag_values(dtok, "--expert-cache"), ["6300"])
        self.assertEqual(_flag_values(dtok, "--max-context"), ["8704"])
        self.assertEqual(_flag_values(dtok, "--dfly2-qsa"), [])

        # --mode plain
        res_plain = self._run_start(
            ["--tier", "16gb", "--mode", "plain", "--model", str(self.model_file), "--dry-run"]
        )
        self.assertEqual(res_plain.returncode, 0, res_plain.stderr)
        ptok = _extract_cmd_tokens(res_plain.stdout)
        self.assertEqual(_flag_values(ptok, "--spec"), ["0"])
        self.assertEqual(_flag_values(ptok, "--expert-cache"), ["7000"])
        self.assertEqual(_flag_values(ptok, "--max-context"), ["8704"])
        self.assertEqual(_flag_values(ptok, "--dfly2-qsa"), [])

    def test_other_tiers_defaults_intact_and_optin_dfly2_works(self) -> None:
        dfly_file = self.tmp / "drafter_best.safetensors"
        dfly_file.write_bytes(b"safetensors")
        for tier in ("32gb-5090", "32gb-pro4500", "96gb", "spark"):
            with self.subTest(tier=tier, mode="default"):
                res = self._run_start(["--tier", tier, "--dry-run"])
                self.assertEqual(res.returncode, 0, res.stderr)
                tok = _extract_cmd_tokens(res.stdout)
                self.assertEqual(_flag_values(tok, "--dfly2-qsa"), [])
                self.assertEqual(_flag_values(tok, "--spec"), ["8"])

            with self.subTest(tier=tier, mode="optin-dfly2"):
                res_opt = self._run_start(
                    [
                        "--tier",
                        tier,
                        "--mode",
                        "dfly2",
                        "--dfly2-qsa",
                        str(dfly_file),
                        "--dry-run",
                    ]
                )
                self.assertEqual(res_opt.returncode, 0, res_opt.stderr)
                otok = _extract_cmd_tokens(res_opt.stdout)
                self.assertEqual(_flag_values(otok, "--dfly2-qsa"), [str(dfly_file.resolve())])
                self.assertEqual(_flag_values(otok, "--dflash2"), [])
                self.assertEqual(_flag_values(otok, "--exp"), [])

    def test_invalid_preset_and_expert_cache_rejected(self) -> None:
        res_p = self._run_start(["--tier", "16gb", "--preset", "bogus", "--dry-run"])
        self.assertEqual(res_p.returncode, 2)
        res_ec = self._run_start(["--tier", "16gb", "--expert-cache", "bogus", "--dry-run"])
        self.assertEqual(res_ec.returncode, 2)

    def test_install_sh_and_engine_pin_16gb_dfly2(self) -> None:
        pins = json.loads(ENGINE_PIN.read_text(encoding="utf-8"))
        self.assertIn("dfly2-qsa", pins["engine"]["pins"])
        self.assertIn("qwen4-nvfp4-opt-candidates", pins["engine"]["pins"])
        dfly_pin = pins["engine"]["pins"]["dfly2-qsa"]
        self.assertEqual(dfly_pin["branch"], "dfly2-qsa")
        self.assertEqual(dfly_pin["commit_sha"], DFLY2_PIN_SHA)
        self.assertEqual(dfly_pin["speculative_mode"], "dfly2")
        self.assertEqual(pins["weights"]["dfly2_qsa_drafter"]["hf_repo"], DFLY2_REPO)
        self.assertEqual(pins["weights"]["dfly2_qsa_drafter"]["revision"], DFLY2_REV)
        self.assertEqual(pins["weights"]["dfly2_qsa_drafter"]["sha256"], DFLY2_SHA256)

        # check_engine.py accepts dfly2-qsa pin
        data = {"engine": {"version": "0.6.2", "commit": DFLY2_PIN_SHA[:10]}}
        with patch("sys.argv", ["check_engine.py", "dfly2-qsa"]), patch(
            "urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())
        ), patch("sys.stderr", new_callable=io.StringIO), patch("sys.stdout", new_callable=io.StringIO):
            self.assertEqual(check_engine.main(), 0)

        # install.sh --tier 16gb --download-weights --dry-run plans dfly2-qsa pin & drafter download
        empty_weights = self.tmp / "fresh_weights"
        empty_weights.mkdir()
        res_inst = subprocess.run(
            [
                "bash",
                str(INSTALL_SH),
                "--dry-run",
                "--arch",
                "120",
                "--tier",
                "16gb",
                "--download-weights",
                "--weights-dir",
                str(empty_weights),
            ],
            cwd=str(self.tmp),
            env=self._base_env({"QWEN4_DISCOVERY_ROOTS": str(empty_weights)}),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_inst.returncode, 0, res_inst.stderr)
        self.assertIn(f"16gb -> dfly2-qsa ({DFLY2_PIN_SHA})", res_inst.stdout)
        self.assertIn(f"download {DFLY2_REPO} drafter_best.safetensors --revision {DFLY2_REV}", res_inst.stdout)
        self.assertIn(DFLY2_SHA256, res_inst.stdout)
        self.assertIn("--dfly2-qsa", res_inst.stdout)

        # Reuse existing local DFly2-QSA drafter without re-downloading
        local_dfly_dir = empty_weights / "DFly2-QSA-Qwen4-35B-A3B"
        local_dfly_dir.mkdir()
        local_dfly_file = local_dfly_dir / "drafter_best.safetensors"
        local_dfly_file.write_bytes(b"safetensors")
        res_reuse = subprocess.run(
            [
                "bash",
                str(INSTALL_SH),
                "--dry-run",
                "--arch",
                "120",
                "--tier",
                "16gb",
                "--download-weights",
                "--weights-dir",
                str(empty_weights),
            ],
            cwd=str(self.tmp),
            env=self._base_env({"QWEN4_DISCOVERY_ROOTS": str(empty_weights)}),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_reuse.returncode, 0, res_reuse.stderr)
        self.assertIn("Reusing existing local BF16 DFly2-QSA drafter:", res_reuse.stdout)
        self.assertNotIn(f"download {DFLY2_REPO}", res_reuse.stdout)


if __name__ == "__main__":
    unittest.main()
