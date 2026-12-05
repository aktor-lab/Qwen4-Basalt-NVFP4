import json,glob,re,statistics as st,sys
rows={}
for f in sorted(glob.glob("arm_c/*/receipt.json")):
    arm=f.split("/")[1]; r=json.load(open(f))
    res=r.get("results") or r.get("cells") or [v for v in r.values() if isinstance(v,list)][0]
    for c in (1,4,8):
        cs=[x for x in res if x["concurrency"]==c]
        rows[(arm,c)]=(st.mean(x["median_stream_tok_s"] for x in cs), st.mean(x["median_agg_tok_s"] for x in cs), st.mean(x["median_agg_decode_tok_s"] for x in cs), st.mean(x["median_prefill_tok_s"] for x in cs), all(x["valid"] for x in cs), [x["median_stream_tok_s"] if c==1 else x["median_agg_tok_s"] for x in cs])
for (arm,c),v in rows.items(): print(f"{arm:14s} c={c} stream {v[0]:7.2f} agg {v[1]:7.2f} aggdec {v[2]:7.2f} prefill {v[3]:7.1f} valid={v[4]} per-wl {v[5]}")
