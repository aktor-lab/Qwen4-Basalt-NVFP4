"""Internal run decode ABBA summary: per (c, workload), decode tok/s mean of A arms (old) vs B arms (new), plus ids equality.
argv: LOGDIR PFX (e.g. logs abba2). Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, sys, statistics as st
L, P = sys.argv[1], sys.argv[2]
out = []
for c in (1, 8):
    arms = {a: json.load(open(f"{L}/{P}-c{c}-{a}.json")) for a in ("A1", "B1", "B2", "A2")}
    for a, d in arms.items():
        assert not d["error"] and not d["crash"], (a, d["error"], d["crash"])
    for w in ("prose", "code", "conv", "structured"):
        v = {a: [r["decode_tps"] for r in d["rows"] if r.get("workload") == w] for a, d in arms.items()}
        ids = {a: [r["output_ids"] for r in d["rows"] if r.get("workload") == w] for a, d in arms.items()}
        old = st.mean(v["A1"] + v["A2"]); new = st.mean(v["B1"] + v["B2"])
        same = ids["A1"] == ids["B1"] == ids["B2"] == ids["A2"]
        row = dict(c=c, workload=w, old=round(old, 2), new=round(new, 2), delta_pct=round(100 * (new / old - 1), 2),
                   per_arm={a: round(st.mean(x), 2) for a, x in v.items()}, ids_equal_all_arms=same)
        out.append(row)
        print(f"c={c} {w:10} old {old:7.2f} new {new:7.2f} {row['delta_pct']:+6.2f}%  arms {row['per_arm']}  ids_equal={same}")
json.dump(out, open(f"{L}/{P}-summary.json", "w"), indent=1)
