"""Only a clean running build with the selected pin should pass."""
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import check_engine


class EngineCheck(unittest.TestCase):
    def test_running_stamp(self):
        branch = "qwen4-nvfp4-opt-candidates"
        pins = json.loads((Path(__file__).resolve().parents[1] / "ENGINE_PIN.json").read_text(encoding="utf-8"))
        sha = pins["engine"]["pins"][branch]["commit_sha"]
        for stamp, code in [(sha[:10], 0), (sha, 0), (sha[:10] + "-dirty", 1), ("unknown", 1),
                            (None, 1), (sha[:2], 1), ("c696074aa1", 1), ("27d7d90383", 1)]:
            data = {"engine": {"version": "0.6.2", "commit": stamp}, "history": ["private prompt"]}
            with self.subTest(stamp=stamp), patch("sys.argv", ["check_engine.py", branch]), \
                    patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())) as urlopen, \
                    patch("sys.stderr", new_callable=io.StringIO) as err, patch("sys.stdout", new_callable=io.StringIO) as out:
                self.assertEqual(check_engine.main(), code)
                self.assertEqual(urlopen.call_args.args[0].full_url, "http://127.0.0.1:8080/metrics")
                self.assertNotIn("private prompt", err.getvalue() + out.getvalue())

    def test_lazy_load_hint(self):
        branch = "qwen4-nvfp4-opt-candidates"
        for engine_payload in [
            {"version": None, "commit": None},
            {"version": "unknown", "commit": "unknown"},
        ]:
            data = {"engine": engine_payload, "history": ["private prompt"]}
            with self.subTest(engine=engine_payload), patch("sys.argv", ["check_engine.py", branch]), \
                    patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())), \
                    patch("sys.stderr", new_callable=io.StringIO) as err, patch("sys.stdout", new_callable=io.StringIO) as out:
                self.assertEqual(check_engine.main(), 1)
                stderr = err.getvalue()
                self.assertIn("Active engine has not loaded yet (version unknown, commit unknown).", stderr)
                self.assertIn("Basalt loads lazily on the first request", stderr)
                self.assertNotIn("private prompt", stderr + out.getvalue())

    def test_version_known_commit_unknown_mismatch(self):
        branch = "qwen4-nvfp4-opt-candidates"
        data = {"engine": {"version": "0.6.2", "commit": "unknown"}, "history": ["private prompt"]}
        with patch("sys.argv", ["check_engine.py", branch]), \
                patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())), \
                patch("sys.stderr", new_callable=io.StringIO) as err, patch("sys.stdout", new_callable=io.StringIO) as out:
            self.assertEqual(check_engine.main(), 1)
            stderr = err.getvalue()
            self.assertIn("Check the binary path", stderr)
            self.assertNotIn("Active engine has not loaded yet", stderr)
            self.assertNotIn("private prompt", stderr + out.getvalue())

    def test_start_sh_basalt_bin_resolution(self):
        repo_root = Path(__file__).resolve().parents[1]
        start_sh = repo_root / "tools" / "start.sh"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            basalt_bin = tmp_path / "basalt" / "bin" / "basalt"
            basalt_bin.parent.mkdir(parents=True, exist_ok=True)
            basalt_bin.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
            basalt_bin.chmod(basalt_bin.stat().st_mode | stat.S_IXUSR)

            base_env = {k: v for k, v in os.environ.items() if k != "BASALT_BIN"}

            res_auto = subprocess.run(
                ["bash", str(start_sh), "--tier", "32gb-5090", "--dry-run"],
                cwd=str(tmp_path),
                env=base_env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn(" ./basalt/bin/basalt serve ", res_auto.stdout)

            env_override = dict(base_env, BASALT_BIN="/custom/env/basalt")
            res_env = subprocess.run(
                ["bash", str(start_sh), "--tier", "32gb-5090", "--dry-run"],
                cwd=str(tmp_path),
                env=env_override,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn(" /custom/env/basalt serve ", res_env.stdout)

            res_cli = subprocess.run(
                ["bash", str(start_sh), "--tier", "32gb-5090", "--basalt-bin", "/custom/cli/basalt", "--dry-run"],
                cwd=str(tmp_path),
                env=env_override,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn(" /custom/cli/basalt serve ", res_cli.stdout)


if __name__ == "__main__":
    unittest.main()
