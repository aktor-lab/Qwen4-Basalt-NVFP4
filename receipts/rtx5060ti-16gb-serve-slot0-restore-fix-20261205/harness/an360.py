"""Internal run analysis: per step, slot rows vs. a reference step; marker hits. Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai)."""
import json, sys
d = json.load(open(sys.argv[1]))
print(d["tag"], "err", d["error"], "crash", d["crash"])
rows = d["rows"]
def lp0(r, i): return r["logprobs"][i][0][1] if r["logprobs"][i] else None
for r in rows:
    print(f" step{r['step']} {r['kind']:4} {','.join(r['prompts'])[:24]:24} row0 lp0={[lp0(r,i) for i in range(min(2,r['streams']))]} marker(picks,topk)={r['marker']}")
# identity of each stream vs the first step that ran the same prompt in the same slot
first = {}
for r in rows:
    for i, p in enumerate(r["prompts"]):
        k = (i, p)
        if k not in first:
            first[k] = (r["step"], r["output_ids"][i], [x[1:] for x in r["logprobs"][i]])
            continue
        s0, o0, l0 = first[k]
        o, l = r["output_ids"][i], [x[1:] for x in r["logprobs"][i]]
        n = min(len(o), len(o0))
        split = next((j for j in range(n) if o[j] != o0[j]), None)
        lpd = next((j for j in range(min(len(l), len(l0))) if l[j] != l0[j]), None)
        if split is not None or lpd is not None or len(o) != len(o0):
            print(f"  slot{i} {p} step{r['step']} vs step{s0}: ids split at {split}, first lp diff row {lpd}, len {len(o)}/{len(o0)}")
