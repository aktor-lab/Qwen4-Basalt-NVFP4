#!/usr/bin/env python3
"""Internal run confound check: B default vs B --spec 0 with NO --exp knobs (engine defaults, as a user starts it).
The GB10 --exp q80p_2048=1 knob applies only on the NVFP4 DF2 path, so it could explain the Tier-1 spec0 divergence.
Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import parity253 as p
i = p.COMMON.index("--exp"); del p.COMMON[i:i + 2]
p.LEGS = {"B-default-noexp": ("B", []), "B-spec0-noexp": ("B", ["--spec", "0"]), "B-df2nvfp4-noexp": ("B", ["--drafter", "dflash2-nvfp4"])}
out = Path(p.I / "out/parity_noexp"); out.mkdir(parents=True, exist_ok=True)
res = {}
for n in p.LEGS:
    r = p.run_leg(n, out)
    for k in ("_ready_s", "_wall_s", "_drafter_lines"): r.pop(k, None)
    res[n] = r; print(f"[{time.strftime('%H:%M:%S')}] leg {n} done", flush=True)
summ = {"flags": p.COMMON, "pairs": {f"{x} vs {y}": p.compare(res, x, y) for x, y in
        [("B-default-noexp", "B-df2nvfp4-noexp"), ("B-default-noexp", "B-spec0-noexp")]},
        "digests": {n: p.hashlib.sha256(",".join(map(str, p.flat(r))).encode()).hexdigest()[:16] for n, r in res.items()}}
(out / "parity_summary.json").write_text(json.dumps(summ, indent=1))
(out / "gate_spec0.json").write_text(json.dumps({"token_ids": p.flat(res["B-default-noexp"]), "reference_token_ids": p.flat(res["B-spec0-noexp"])}))
(out / "gate_spec8.json").write_text(json.dumps({"token_ids": p.flat(res["B-default-noexp"]), "reference_token_ids": p.flat(res["B-df2nvfp4-noexp"])}))
print(json.dumps({k: (v["equal_rows"], v["rows"], v["equal_tokens"], v["tokens"]) for k, v in summ["pairs"].items()}))
