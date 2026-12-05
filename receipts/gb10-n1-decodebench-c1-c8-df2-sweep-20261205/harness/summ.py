"""summ.py <run_dir> [arm ...]: per arm and sweep, per-c medians over workloads (stream decode, E2E agg, agg decode) + invalid cells."""
import json, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1]); arms = sys.argv[2:] or sorted(p.name for p in R.iterdir() if (p / "rc").exists())
out = {}
for a in arms:
    for f in sorted((R / a).glob("receipt_*.json")):
        sw = f.stem.split("_", 1)[1]
        by = {}
        for c in json.loads(f.read_text())["cells"]:
            by.setdefault((c["ctx"], c["concurrency"]), []).append(c)
        for (ctx, cc), xs in sorted(by.items()):
            bad = [x["workload"] for x in xs if not x.get("valid")]
            r = {k: round(st.median(x[k] for x in xs), 2) for k in ("median_stream_tok_s", "median_agg_tok_s", "median_agg_decode_tok_s")}
            out[f"{a}|{sw}|{ctx}|{cc}"] = {**r, "per_wl": {x["workload"]: x["median_agg_tok_s"] for x in xs}, "invalid": bad}
            print(f"{a:12s} {sw:6s} ctx={ctx:5d} c={cc}  stream={r['median_stream_tok_s']:7.2f}  agg={r['median_agg_tok_s']:7.2f}  aggdec={r['median_agg_decode_tok_s']:7.2f}  {out[f'{a}|{sw}|{ctx}|{cc}']['per_wl']} {'INVALID '+str(bad) if bad else ''}")
(R / "summary.json").write_text(json.dumps(out, indent=1))
