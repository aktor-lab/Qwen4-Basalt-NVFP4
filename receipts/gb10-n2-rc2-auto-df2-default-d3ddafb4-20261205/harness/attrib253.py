#!/usr/bin/env python3
"""Internal run attribution after the Tier-1 FAIL: run parent A (6278d542) legs A-spec0, A-df2nvfp4, A-default with the
same rows/flags, and compare them to each other and to the finished B legs. Diagnostic only (no ABBA follows).
Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity253 as p
out = Path(p.I / "out/parity")
res = {n: {k: v for k, v in json.loads((out / n / "rows.json").read_text()).items() if not k.startswith("_")}
       for n in ("B-default", "B-df2nvfp4", "B-spec0")}
meta = {}
for n in ("A-spec0", "A-df2nvfp4", "A-default"):
    r = p.run_leg(n, out)
    meta[n] = {"ready_s": r.pop("_ready_s", None), "wall_s": r.pop("_wall_s", None), "drafter_lines": r.pop("_drafter_lines", [])}
    res[n] = r
    print(f"[{time.strftime('%H:%M:%S')}] leg {n} done", flush=True)
pairs = [("A-df2nvfp4", "A-spec0"), ("A-default", "A-spec0"), ("B-spec0", "A-spec0"), ("B-df2nvfp4", "A-df2nvfp4"), ("B-default", "A-default")]
summ = {"legs": meta, "pairs": {f"{x} vs {y}": p.compare(res, x, y) for x, y in pairs},
        "digests": {n: p.hashlib.sha256(",".join(map(str, p.flat(r))).encode()).hexdigest()[:16] for n, r in res.items()}}
(out / "attribution_summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps({k: (v["equal_rows"], v["rows"], v["equal_tokens"], v["tokens"]) for k, v in summ["pairs"].items()}))
print(json.dumps(summ["digests"]))
