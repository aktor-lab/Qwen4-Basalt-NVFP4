#!/usr/bin/env python3
"""Compare the active local Basalt engine's build stamp with ENGINE_PIN.json."""
import argparse
import json
from pathlib import Path
import re
import sys
import urllib.request


def check(engine, branch, expected):
    version = engine.get("version") or "unknown"
    commit = str(engine.get("commit") or "unknown")
    if version == "unknown" and commit == "unknown":
        raise ValueError(
            "Active engine has not loaded yet (version unknown, commit unknown). "
            "Basalt loads lazily on the first request; send one prompt or wait for load to finish, "
            "then re-run tools/check_engine.py."
        )
    # git_stamp.cmake runs git rev-parse --short=10 and appends -dirty for tracked changes.
    if not re.fullmatch(r"[0-9a-f]{10,40}", commit) or not expected.startswith(commit):
        raise ValueError(f"Cannot verify {branch} ({expected}) against active engine {version}, commit {commit}. "
                         "Check the binary path and rebuild from the clean pinned checkout.")
    return f"Active engine {version}, commit {commit} matches {branch} ({expected})."


def main():
    pins = json.loads((Path(__file__).resolve().parents[1] / "ENGINE_PIN.json").read_text(encoding="utf-8"))["engine"]["pins"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("branch", choices=sorted(pins), help="expected engine branch for your hardware")
    parser.add_argument("--port", type=int, default=8080, help="local Basalt HTTP port")
    args = parser.parse_args()
    request = urllib.request.Request(f"http://127.0.0.1:{args.port}/metrics", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            metrics = json.load(response)
        engine = metrics.get("engine") if isinstance(metrics, dict) else None
        if not isinstance(engine, dict):
            raise ValueError("No engine information. Check that the model has loaded.")
        print(check(engine, args.branch, pins[args.branch]["commit_sha"]))
    except (ValueError, OSError) as exc:
        print(f"Engine check failed. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
