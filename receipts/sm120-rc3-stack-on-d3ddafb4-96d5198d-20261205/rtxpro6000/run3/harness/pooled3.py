#!/usr/bin/env python3
"""Internal run pooled view over runs: usage pooled3.py <speed_dir>:<panel> ... (grouped by df2 / plain).
Same rules as analyze359.py: leg value = mean of usable cells (valid, or prompt drift < 1.5 %); side = mean of legs;
sep = every B leg above / below every A leg; E2E A spread = (max - min) / mean of the A legs.
Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators."""
import json
import statistics
import sys
from pathlib import Path


def usable(x):
    return x.get("valid", True) or abs(x.get("prompt_token_drift_pct", 99)) < 1.5


def main():
    groups = {"df2": [], "plain": []}
    for spec in sys.argv[1:]:
        speed, panel = spec.rsplit(":", 1)
        groups["plain" if panel.startswith("plain") else "df2"].append(Path(speed) / panel)
    for name, dirs in groups.items():
        legs = {s: [json.loads((d / f"{s}{i}" / "receipt.json").read_text()) for d in dirs for i in (1, 2)] for s in "AB"}
        n = len(legs["A"])
        if not n:
            continue
        print(f"### PRO 6000 {'DF2' if name == 'df2' else 'plain'}: {n} A legs vs {n} B legs ({', '.join(next((l for k, l in (('/old/', 'retry' if d.name.endswith('r') else 'run1'),) if k in str(d)), 'run3') for d in dirs)})")
        print("| workload | c | stream A | stream B | stream Δ | sep | E2E A | E2E B | E2E Δ | sep | E2E A spread | gate |")
        print("|---|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|")
        for wl in ("prose", "code", "conv", "structured"):
            for c in (1, 4, 8):
                row, gate = [], []
                for metric in ("median_stream_tok_s", "median_agg_tok_s"):
                    v = {s: [statistics.mean(x[metric] for x in r["cells"] if x["concurrency"] == c and x["workload"] == wl and usable(x))
                             for r in legs[s]] for s in "AB"}
                    a, b = statistics.mean(v["A"]), statistics.mean(v["B"])
                    sep = "above" if min(v["B"]) > max(v["A"]) else "below" if max(v["B"]) < min(v["A"]) else "no"
                    d = 100 * (b / a - 1)
                    spread = 100 * (max(v["A"]) - min(v["A"])) / a
                    if sep == "below":
                        gate.append("REJECT" if wl in ("prose", "conv") and d < -1 and abs(d) > spread else "flag")
                    row += [f"{a:.2f}", f"{b:.2f}", f"{d:+.2f}%", sep]
                g = "REJECT" if "REJECT" in gate else "flag" if gate else "-"
                print(f"| {wl} | {c} | " + " | ".join(row) + f" | {spread:.2f}% | {g} |")
        print()


if __name__ == "__main__":
    main()
