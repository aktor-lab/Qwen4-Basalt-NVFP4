#!/usr/bin/env python3
"""Summarize cold ABBA legs (B1,C1,C2,B2) into abba_summary.json. Usage: summarize_abba.py <abba_root> <out.json> [max_tokens]
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, sys, csv, statistics as st
from pathlib import Path
root=Path(sys.argv[1]); out=Path(sys.argv[2]); MAXT=int(sys.argv[3]) if len(sys.argv)>3 else 400
def wire(p):
    n=ms=acc=off=win=0; reqs=0
    for line in p.read_text().split('\n'):
        t=line.split()
        if len(t)>=11 and t[1]=='BDONE' and int(t[3])==MAXT:
            reqs+=1; n+=int(t[3]); ms+=float(t[5]); acc+=int(t[6]); off+=int(t[7]); win+=int(t[8])
    if not reqs: return None
    return {"n_reqs":reqs,"gen_tokens":n,"acc_pct":round(100*acc/off,2) if off else None,"accepted":acc,"proposed":off,
            "tokens_per_window":round(n/win,3),"passes_per_s":round(win/(ms/1000),2),"decode_window_ms":round(ms/win,3),
            "engine_tok_s_per_stream":round(n/(ms/1000),2)}
def board(p):
    vr=[];pw=[];pl=[];tc=[];sm=[]
    for r in csv.reader(p.open()):
        try:
            vr.append(float(r[1]));sm.append(float(r[2]));pw.append(float(r[5]));pl.append(float(r[6]));tc.append(float(r[7]))
        except Exception: pass
    return {"peak_vram_mib":max(vr),"power_limit_w":st.median(pl),"median_power_draw_w":round(st.median(pw),1),"max_temp_c":max(tc),"max_sm_mhz":max(sm)}
def legval(rec,c,key):
    vals=[x[key] for x in rec["cells"] if x["concurrency"]==c and x["valid"]]
    return round(st.mean(vals),2)
res={}
for br in sorted(p for p in root.iterdir() if p.is_dir()):
    legs={}; recs={}
    for leg in sorted(br.iterdir()):
        if not (leg/"receipt.json").exists(): continue
        rec=json.loads((leg/"receipt.json").read_text()); recs[leg.name]=rec
        legs[leg.name]={"wire":{"batch":wire(leg/"wire.log")},"board":board(leg/"board.csv"),"receipt_peak_vram_mib":rec.get("peak_vram_mib")}
    B=[k for k in recs if k.startswith("B")]; C=[k for k in recs if k.startswith("C")]
    conc={}
    for c in sorted({x["concurrency"] for r in recs.values() for x in r["cells"]}):
        d={}
        for key in ["median_agg_decode_tok_s","median_agg_tok_s","median_ttft_s"]:
            bl=[legval(recs[k],c,key) for k in B]; cl=[legval(recs[k],c,key) for k in C]
            b=round(st.mean(bl),2); cc=round(st.mean(cl),2)
            d[key]={"base":b,"cand":cc,"delta_pct":round(100*(cc-b)/b,2),"base_legs":bl,"cand_legs":cl}
        conc[f"c{c}"]=d
    eng={}
    for key in ["acc_pct","tokens_per_window","passes_per_s","decode_window_ms","engine_tok_s_per_stream"]:
        bl=[legs[k]["wire"]["batch"][key] for k in B if legs[k]["wire"]["batch"]]; cl=[legs[k]["wire"]["batch"][key] for k in C if legs[k]["wire"]["batch"]]
        if bl and cl and None not in bl+cl:
            b=round(st.mean(bl),3); cc=round(st.mean(cl),3); eng[key]={"base":b,"cand":cc,"delta_pct":round(100*(cc-b)/b,2)}
    res[br.name]={"legs":legs,"concurrency":conc,"engine":eng}
out.write_text(json.dumps(res,indent=1)); print(json.dumps({b:{c:{k:v["base"] for k,v in d.items()}|{k+"_cand":v["cand"] for k,v in d.items()} for c,d in r["concurrency"].items()} for b,r in res.items()},indent=0)[:1500])
