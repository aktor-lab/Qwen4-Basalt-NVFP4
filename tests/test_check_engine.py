"""Only a clean running build with the selected pin should pass."""
import io
import json
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
