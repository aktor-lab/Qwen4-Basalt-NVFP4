#!/usr/bin/env python3
"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Tier-1 integer token-ID greedy parity for fast_gate.py: one cold engine session per kind
(short = 4 solo GEN, batch = 4 held BGEN), 128 greedy IDs each, vs the cached pinned-control
oracle ref-direct-int8-0-{short,batch} (bins/ref = 9e738488, spec 0). Prints
{token_ids, reference_token_ids} (1024 ints each). Completed cells are reused, never re-timed."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
L = Path.home() / "qwen4-work/lane3-dflash2"
H = Path.home() / "qwen4-work/wave67-screen"
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True); p.add_argument("--binary", required=True)
p.add_argument("--spec", type=int, required=True); p.add_argument("--width", type=int, required=True)
p.add_argument("--ple", default="direct"); p.add_argument("--kv", default="int8")
p.add_argument("--extra-exp", default="")
a = p.parse_args()
NAMES = ["conv", "struct", "prose", "code"]
cand, ref, gpu_s = [], [], {}
for kind in ("short", "batch"):
    out = H / "trials" / f"{a.tag}-{a.ple}-{a.kv}-{a.width}-{kind}"
    if not (out / "rows.json").exists():
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        if busy: sys.exit(f"GPU busy: {busy}")
        env = dict(os.environ, PLE=a.ple, KV=a.kv, EXTRA_EXP=a.extra_exp)
        t0 = time.monotonic()
        with open(L.parent / "wave3/gpu.lock", "w") as lk:
            import fcntl; fcntl.flock(lk, fcntl.LOCK_EX)
            subprocess.run([sys.executable, str(H / "cell67.py"), "--binary", a.binary, "--out", str(out), "--kind", kind,
                            "--ctx", "8448", "--spec", str(a.spec), "--width", str(a.width)], cwd=L, env=env, check=True,
                           stdout=subprocess.DEVNULL)
        (out / "elapsed_s.txt").write_text(f"{time.monotonic()-t0:.2f}\n")
    rows = json.loads((out / "rows.json").read_text())
    rrows = json.loads((L / "trials" / f"ref-direct-int8-0-{kind}" / "rows.json").read_text())
    assert len(rows) == 4 and len(rrows) == 4
    for n in NAMES:
        assert len(rrows[n]["ids"]) == 128, (kind, n)
        cand += rows[n]["ids"]; ref += rrows[n]["ids"]
print(json.dumps({"token_ids": cand, "reference_token_ids": ref}))
