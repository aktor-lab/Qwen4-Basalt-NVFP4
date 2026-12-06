"""Internal run follow-up verdict: each solo request after a busy round vs the same request on a freshly started server.
argv: LOGDIR. Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, sys, pathlib
L = pathlib.Path(sys.argv[1]); out = []
for bin_ in ("fix2", "stock"):
    for c in ("B-df2-def", "A-df2-def", "B-mtp-def"):
        fresh = {}
        for k in range(4):
            f = L / f"dp-{bin_}-{c}-fresh{k}.json"
            if not f.exists(): continue
            d = json.loads(f.read_text()); r = d["rows"][0]
            assert not d["error"] and not d["crash"], (f, d["error"])
            fresh[f"W{k}"] = (r["output_ids"][0], r["logprobs"][0])
        if len(fresh) < 4: continue
        n = same_ids = same_rows = 0; firsts = []; lp_rows = lp_same = 0
        for o in ("X", "Y"):
            f = L / f"dp-{bin_}-{c}-busy{o}.json"
            if not f.exists(): continue
            d = json.loads(f.read_text()); assert not d["error"] and not d["crash"], (f, d["error"])
            for r in d["rows"]:
                if r["kind"] != "solo": continue
                ids, lps = r["output_ids"][0], r["logprobs"][0]; fi, fl = fresh[r["prompts"][0]]
                n += 1; same_ids += ids == fi
                eq = ids == fi and lps == fl; same_rows += eq
                lp_rows += len(fl); lp_same += sum(1 for a, b in zip(lps, fl) if a == b)
                if not eq:
                    tok = next((j for j in range(min(len(ids), len(fi))) if ids[j] != fi[j]), None)
                    lpd = next((j for j in range(min(len(lps), len(fl))) if lps[j] != fl[j]), None)
                    firsts.append(dict(order=o, step=r["step"], prompt=r["prompts"][0], first_token_diff=tok, first_lp_row_diff=lpd))
        row = dict(binary=bin_, cfg=c, requests=n, identical_requests=same_ids, identical_requests_ids_and_logprobs=same_rows,
                   lp_rows_identical=lp_same, lp_rows=lp_rows, divergences=firsts)
        out.append(row)
        fd = sorted({(x["first_token_diff"], x["first_lp_row_diff"]) for x in firsts}, key=str)
        print(f"{bin_:5} {c:10} ids {same_ids}/{n}, ids+top5 {same_rows}/{n}, lp rows {lp_same}/{lp_rows}; first (token, lp-row) diffs {fd}")
json.dump(out, open(L / "dp-summary.json", "w"), indent=1)
