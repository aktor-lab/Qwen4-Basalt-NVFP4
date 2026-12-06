"""Internal run gate verdict: DF2 vs --spec 0 exact per (order, profile), and slot 0's W0 first row = the fresh value in every step.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, sys
L, pfx = sys.argv[1], sys.argv[2]
FRESH = {"A": "-0.432898", "B": "-0.373966"}
ok_all = True
out = []
for g in ("G1", "G2"):
    for p in ("A", "B"):
        a = json.load(open(f"{L}/{pfx}-{g}-{p}-df2.json")); b = json.load(open(f"{L}/{pfx}-{g}-{p}-spec0.json"))
        tok = match = streams = exact = 0
        for ra, rb in zip(a["rows"], b["rows"]):
            assert ra["prompt_sha256"] == rb["prompt_sha256"]
            for oa, ob in zip(ra["output_ids"], rb["output_ids"]):
                n = max(len(oa), len(ob)); m = next((j for j in range(min(len(oa), len(ob))) if oa[j] != ob[j]), min(len(oa), len(ob)))
                tok += n; match += m if oa != ob else n; streams += 1; exact += oa == ob
        rows0 = []
        for arm in (a, b):
            for r in arm["rows"]:
                if r["prompts"][0] == "W0":
                    rows0.append(r["logprobs"][0][0][1])
        fresh_ok = all(x == FRESH[p] for x in rows0)
        err = a["error"] or b["error"] or a["crash"] or b["crash"]
        ok = exact == streams and fresh_ok and not err
        ok_all &= ok
        out.append(dict(order=g, profile=p, tokens_matched=match, tokens=tok, streams_exact=exact, streams=streams,
                        slot0_W0_row0=sorted(set(rows0)), fresh=FRESH[p], fresh_ok=fresh_ok, error=err, pass_=ok))
        print(f"{g} {p}: {match}/{tok} tokens, {exact}/{streams} streams exact; slot0 W0 row0 {sorted(set(rows0))} fresh {FRESH[p]} -> {'PASS' if ok else 'FAIL'}")
print("GATE", "PASS" if ok_all else "FAIL")
json.dump(dict(pfx=pfx, rows=out, pass_=ok_all), open(f"{L}/{pfx}-gate.json", "w"), indent=1)
