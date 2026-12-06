"""Internal run (b) follow-up: A/A repeats of the c=8 gate on ac2ea854 (B) and the same-session 2a49b086 (A) control.
first_diff = index of the first differing token per stream (null = identical); prefix_matched counts tokens up to it.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, pathlib, sys
L = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
def cmp(x, y):
    a, b = json.loads((L / f"{x}.json").read_text()), json.loads((L / f"{y}.json").read_text())
    rows, m, t, s, n = [], 0, 0, 0, 0
    for ra, rb in zip(a["rows"], b["rows"]):
        assert ra["prompt_sha256"] == rb["prompt_sha256"]
        fd = []
        for oa, ob in zip(ra["output_ids"], rb["output_ids"]):
            k = None if oa == ob else next((i for i, (p, q) in enumerate(zip(oa, ob)) if p != q), min(len(oa), len(ob)))
            fd.append(k); m += len(oa) if k is None else k; t += max(len(oa), len(ob)); s += k is None; n += 1
        rows.append(dict(kind=ra["kind"], workload=ra["workload"], first_diff=fd))
    return dict(a=x, b=y, a_profile=a["profile"], b_profile=b["profile"], a_mode=a["mode"], b_mode=b["mode"], prefix_matched=m, total=t, streams_exact=s, streams=n, rows=rows)
pairs = [("gate-B-c8-df2", "gate-B-c8-df2-r2"), ("gate-B-c8-spec0", "gate-B-c8-spec0-r2"), ("gate-B-c8-df2-r2", "gate-B-c8-spec0-r2"),
         ("gate-A-c8-df2", "gate-A-c8-spec0"), ("gate-A-c8-spec0", "gate-B-c8-spec0"), ("gate-A-c8-df2", "gate-B-c8-df2")]
print(json.dumps([cmp(*p) for p in pairs], indent=1))
