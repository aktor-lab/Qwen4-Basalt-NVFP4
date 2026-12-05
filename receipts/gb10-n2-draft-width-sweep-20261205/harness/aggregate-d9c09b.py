#!/usr/bin/env python3
"""Item #286 aggregation (DGX Spark #2 GB10 sm_121a): per-workload (prose, code, conv) c=1 stream and c=4 aggregate decode tok/s, dl, verify ms
for Unified RC2 6278d542 draft-width arms. A = df2_s8 (mean of A1, A2 brackets).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, sys
from pathlib import Path
W = Path(sys.argv[1])
LABEL = {"df2_s8": "A DF2 --spec 8 (default)", "df2_s4": "B DF2 --spec 4", "df2_s3": "B DF2 --spec 3",
         "df2_s2": "B DF2 --spec 2", "mtp_s8": "C MTP --spec 8", "spec0": "D --spec 0"}
WL = ("prose", "code", "conv")
runs: dict = {}
for d in sorted((W / "arms").iterdir()):
    f = d / "arm_stats.json"
    if f.exists():
        runs.setdefault(d.name.split("_", 1)[1], []).append(json.loads(f.read_text()))


def avg(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


arms: dict = {}
for mode, rs in runs.items():
    arms[mode] = {}
    for wl in WL:
        for c in ("1", "4"):
            tag = f"{wl}_c{c}"
            cells = [r["cells"].get(tag, {}) for r in rs]
            arms[mode][tag] = {k: avg([x.get(k) for x in cells]) for k in
                               ("median_stream_tok_s", "median_agg_decode_tok_s", "dl", "accept_rate", "verify_step_ms", "ms_per_token")}
            arms[mode][tag]["valid"] = all(x.get("valid") for x in cells)
            arms[mode][tag]["brackets"] = [x.get("median_stream_tok_s" if c == "1" else "median_agg_decode_tok_s") for x in cells]


def metric(mode, wl, c):
    cell = arms.get(mode, {}).get(f"{wl}_c{c}", {})
    return cell.get("median_stream_tok_s" if c == "1" else "median_agg_decode_tok_s")


best = {}
flags = []
for wl in WL:
    for c in ("1", "4"):
        cand = {m: metric(m, wl, c) for m in arms if metric(m, wl, c) is not None}
        if cand:
            b = max(cand, key=cand.get)
            best[f"{wl}_c{c}"] = {"mode": b, "tok_s": cand[b]}
        for ref in ("df2_s8", "mtp_s8"):
            rv = metric(ref, wl, c)
            if rv is None or wl == "code":
                continue
            for m in arms:
                v = metric(m, wl, c)
                if m != ref and v is not None and v < rv * 0.99:
                    flags.append({"mode": m, "workload": wl, "c": int(c), "vs": ref, "delta_pct": round(100 * (v / rv - 1), 2)})
a_brackets = {f"{wl}_c{c}": arms.get("df2_s8", {}).get(f"{wl}_c{c}", {}).get("brackets") for wl in WL for c in ("1", "4")}
summary = {"schema": "item286-draft-width-sweep/1", "arms": arms, "best_by_cell": best,
           "regression_flags_vs_A_or_MTP_gt1pct": flags, "A_bracket_values": a_brackets}
(W / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
lines = ["| arm | " + " | ".join(f"{wl} c1 tok/s | {wl} c4 agg | {wl} dl | {wl} verify ms" for wl in WL) + " |",
         "|---" * (1 + 4 * len(WL)) + "|"]
for mode in ("df2_s8", "df2_s4", "df2_s3", "df2_s2", "mtp_s8", "spec0"):
    if mode not in arms:
        continue
    row = [LABEL[mode]]
    for wl in WL:
        c1, c4 = arms[mode][f"{wl}_c1"], arms[mode][f"{wl}_c4"]
        row += [str(c1["median_stream_tok_s"]), str(c4["median_agg_decode_tok_s"]), str(c1["dl"]), str(c1["verify_step_ms"])]
    lines.append("| " + " | ".join(row) + " |")
(W / "sweep_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("BEST", json.dumps(best))
print("FLAGS", json.dumps(flags))
