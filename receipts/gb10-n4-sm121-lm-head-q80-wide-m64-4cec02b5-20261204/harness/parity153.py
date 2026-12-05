#!/usr/bin/env python3
"""Item #153 exact parity: base 4e74c440 vs cand 4cec02b5 (sm_121a, DGX Spark #4), via the engine's own tools/batch_identity.py.
Usage: parity153.py <spec0|df2>  -> prints fast_gate JSON {token_ids, reference_token_ids, detail}.
Cross-binary oracle: every 1-slot reference, every alone and every together token stream of the candidate must equal the base's
at the same slot count (GB10 batched decode is not batch-invariant vs alone, Items #93/#107, so the in-binary check is informational)."""
import json, os, subprocess, sys
from pathlib import Path
I = Path.home() / "item153"
mode = sys.argv[1]
SLOTS = os.environ.get("P153_SLOTS", "4,16,32")
TOK = os.environ.get("P153_TOKENS", "128")
PY = str(I / "venv/bin/python")
MODEL = str(Path.home() / "models/Qwen4-35B-A3B-NVFP4.basalt")
DF = str(Path.home() / "models/RadixArk--Qwen4-35B-A3B-Dflash2")
FLAGS = ["--kv", "int8", "--ple-io", "mapped", "--max-context", "8848", "--expert-cache", "10240",
         "--expert-profile", str(I / "src/data/profiles/qwen4exp-40x256.prof"), "--vram-elastic",
         "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
         "--exp", "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"]
FLAGS += ["--spec", "0"] if mode == "spec0" else ["--spec", "8", "--dflash2", DF]
out = {}
for side in ("base", "src"):
    d = I / "parity" / mode / side
    d.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(I / "src/tools/batch_identity.py"), str(I / f"bin/{side}/basalt"), "--model", MODEL,
           "--slots", SLOTS, "--tokens", TOK, "--fixtures", str(I / "src/data/bench"),
           "--out", str(d / "report.json"), "--log-dir", str(d), "--", *FLAGS]
    (d / "command.json").write_text(json.dumps(cmd, indent=1))
    r = subprocess.run(cmd, capture_output=True, text=True)
    (d / "stdout.txt").write_text(r.stdout + r.stderr)
    if r.returncode == 2 or not (d / "report.json").exists():
        sys.stderr.write(f"{side} engine failure rc={r.returncode}\n{r.stdout[-2000:]}\n")
        sys.exit(2)
    out[side] = json.loads((d / "report.json").read_text())

def flat(rep):
    ids, keys = [], []
    for name in sorted(rep["reference"]):
        ids += rep["reference"][name]; keys.append((f"ref:{name}", len(rep["reference"][name])))
    for n in sorted(rep["slots"], key=int):
        for kind in ("alone", "together"):
            for b, t in enumerate(rep["slots"][n][kind]):
                ids += t; keys.append((f"c{n}:{kind}:{b}", len(t)))
    return ids, keys

cand, ck = flat(out["src"]); ref, rk = flat(out["base"])
def streams(rep):
    d = {f"ref:{k}": v for k, v in rep["reference"].items()}
    for n, v in rep["slots"].items():
        for kind in ("alone", "together"):
            for b, t in enumerate(v[kind]):
                d[f"c{n}:{kind}:{b}"] = t
    return d
sb, sc = streams(out["base"]), streams(out["src"])
diffs = {k: next((i for i, (x, y) in enumerate(zip(sb[k], sc.get(k, []))) if x != y), None if sb[k] == sc.get(k) else min(len(sb[k]), len(sc.get(k, []))))
         for k in sb}
diffs = {k: v for k, v in diffs.items() if v is not None}
detail = {"mode": mode, "slots": SLOTS, "tokens_per_stream": int(TOK), "streams": len(ck), "differing_streams": diffs, "total_tokens": len(cand),
          "equal_tokens": sum(a == b for a, b in zip(cand, ref)) if len(cand) == len(ref) else None,
          "tok_s": {s: {"base": out["base"]["slots"][n]["tok_s"], "cand": out["src"]["slots"][n]["tok_s"]}
                    for s, n in ((n, n) for n in out["src"]["slots"])},
          "in_binary_batch_identical": {side: open(I / "parity" / mode / side / "stdout.txt").read().strip().splitlines()[-1]
                                        for side in ("base", "src")}}
(I / "parity" / mode / "summary.json").write_text(json.dumps(detail, indent=2))
print(json.dumps({"token_ids": cand, "reference_token_ids": ref, "detail": detail}))
