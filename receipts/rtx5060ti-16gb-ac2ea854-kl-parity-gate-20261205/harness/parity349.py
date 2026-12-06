"""Internal run (b): token-match counts DF2 vs --spec 0 (both --deterministic-parity, profile ac2ea854) per launch pair.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, pathlib, sys
L = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
out, gm, gt, gs, gn = [], 0, 0, 0, 0
for c in (1, 4, 8):
    a = json.loads((L / f"gate-B-c{c}-df2.json").read_text()); b = json.loads((L / f"gate-B-c{c}-spec0.json").read_text())
    assert a["profile"] == b["profile"] == "B" and a["det"] and b["det"]
    for ra, rb in zip(a["rows"], b["rows"]):
        assert (ra["kind"], ra["workload"], ra["prompt_sha256"]) == (rb["kind"], rb["workload"], rb["prompt_sha256"])
        m = t = s = 0; fd = []
        for oa, ob in zip(ra["output_ids"], rb["output_ids"]):
            k = next((i for i, (x, y) in enumerate(zip(oa, ob)) if x != y), min(len(oa), len(ob)))
            same = oa == ob
            m += sum(x == y for x, y in zip(oa, ob)) if same else k; t += max(len(oa), len(ob)); s += same
            fd.append(None if same else k)
        out.append(dict(c=c, kind=ra["kind"], workload=ra["workload"], matched=m, total=t, streams_exact=s, streams=len(ra["output_ids"]), first_diff=fd,
                        df2_acc=f"{a['drafts_accepted']}/{a['drafts_offered']}"))
        gm += m; gt += t; gs += s; gn += len(ra["output_ids"])
res = dict(rows=out, matched=gm, total=gt, streams_exact=gs, streams=gn, exact=gm == gt and gs == gn)
print(json.dumps(res, indent=1))
