#!/usr/bin/env python3
"""Per-arm summary: receipt medians per concurrency + step rate (tok/s / dl) from server.log done lines."""
import json, pathlib, re, statistics as st, sys
med = st.median
def arm(d, concs, reps, wls=("code","prose","structured")):
    d = pathlib.Path(d)
    r = json.load(open(d/"receipt.json"))
    out = {"arm": d.name, "rc": (d/"rc").read_text().strip() if (d/"rc").exists() else None,
           "min_avail_gib": round(int((d/(d.name+".min_kib")).read_text())/1048576, 1) if (d/(d.name+".min_kib")).exists() else None,
           "peak_rss_gib": round(int((d/"peak_rss_kib").read_text())/1048576, 2) if (d/"peak_rss_kib").exists() else None,
           "guard_kill": "killed" in "".join(p.read_text() for p in d.glob("*.guard.log")),
           "prompt_tokens": sorted({c["median_prompt_tokens"] for c in r["cells"]}),
           "all_valid": all(c["valid"] and c["prompt_tokens_ok"] for c in r["cells"]), "by": {}}
    # done lines, timed requests only
    done = []
    for line in open(d/"server.log", errors="replace"):
        m = re.search(r"s\d+ done\s+pp=(\d+)/\d+c\s+\S+s(?:\s+(\d+)t/s)?\s+tg=(\d+)\s+([\d.]+)t/s(?:\s+acc=(\d+)%\s+dl=([\d.]+))?\s+ttft=([\d.]+)s", line)
        if m and int(m.group(3)) > 16:
            done.append(dict(pp=int(m.group(1)), pf=float(m.group(2) or 0), tg=int(m.group(3)), tps=float(m.group(4)),
                             acc=float(m.group(5)) if m.group(5) else None, dl=float(m.group(6)) if m.group(6) else 1.0))
    out["timed_requests"] = len(done)
    out["server_pp_set"] = sorted({x["pp"] for x in done})
    exp = len(wls)*len(r_ctxs(r))*sum(c*reps for c in concs)
    out["expected_requests"] = exp
    it = iter(done); per = {}
    if len(done) == exp:
        for ctx in r_ctxs(r):
            for wl in wls:
                for c in concs:
                    for _ in range(reps):
                        for _ in range(c):
                            per.setdefault((ctx, c), []).append(next(it))
    for ctx in r_ctxs(r):
        for c in concs:
            cells = [x for x in r["cells"] if x["ctx"] == ctx and x["concurrency"] == c]
            e = {"stream": round(med(x["median_stream_tok_s"] for x in cells), 2),
                 "agg": round(med(x["median_agg_tok_s"] for x in cells), 2),
                 "agg_decode": round(med(x.get("median_agg_decode_tok_s", 0) for x in cells), 2),
                 "ttft": round(med(x["median_ttft_s"] for x in cells), 3),
                 "prefill": round(med(x["median_prefill_tok_s"] for x in cells), 1),
                 "per_wl": {x["workload"]: [x["median_stream_tok_s"], x["median_agg_tok_s"], x.get("median_agg_decode_tok_s")] for x in cells}}
            p = per.get((ctx, c))
            if p:
                e["srv_tps"] = round(med(x["tps"] for x in p), 1)
                e["srv_prefill"] = round(med(x["pf"] for x in p), 0)
                e["dl"] = round(st.mean(x["dl"] for x in p), 2)
                accs = [x["acc"] for x in p if x["acc"] is not None]
                e["acc_pct"] = round(st.mean(accs), 1) if accs else None
                e["step_rate"] = round(med(x["tps"]/x["dl"] for x in p), 1)   # verify windows/s per stream
            if c > 1 and len(r_ctxs(r)) == 1:
                lo, hi = (c - 0.1, c + 0.1) if c < max(concs) else (c - 0.5, c + 0.1)
                b = [x for x in batch_windows(d) if lo <= x["slots"] <= hi]
                if b:
                    e["eng_n256"] = len(b)
                    e["eng_window_ms"] = round(med(x["win"] for x in b), 2)
                    e["eng_rows"] = round(med(x["rows"] for x in b), 2)
                    e["eng_dl"] = round(med(x["kept"]/x["slots"] for x in b), 2)       # tokens kept per slot per window
                    e["eng_step_rate"] = round(1000/med(x["win"] for x in b), 1)       # batched verify windows/s
                    e["eng_agg_tok_s"] = round(med(1000*x["kept"]/x["win"] for x in b), 1)
                    e["eng_acc_pct"] = round(100*sum(x["acc"] for x in b)/max(sum(x["off"] for x in b), 1e-9), 1)
                e.pop("dl", None); e.pop("acc_pct", None); e.pop("step_rate", None)
            out["by"][f"{ctx}/c{c}"] = e
    return out
def batch_windows(d):
    """Engine 256-window blocks inside this arm's wall-clock span (engine.log is cumulative)."""
    t0 = (d/"started_at").read_text()[5:19].replace("T", " "); t1 = (d/"finished_at").read_text()[5:19].replace("T", " ")
    res = []; cur = None
    for line in open(d/"engine.log", errors="replace"):
        ts = line[:14]
        if not (t0 <= ts <= t1): continue
        m = re.search(r"batch: (\d+) windows, ([\d.]+) rows each: window ([\d.]+) ms", line)
        if m: cur = dict(rows=float(m.group(2)), win=float(m.group(3))); continue
        m = re.search(r"per window: ([\d.]+) slots, ([\d.]+) tokens kept, ([\d.]+) drafts offered, ([\d.]+) accepted", line)
        if m and cur:
            cur.update(slots=float(m.group(1)), kept=float(m.group(2)), off=float(m.group(3)), acc=float(m.group(4))); res.append(cur); cur = None
    return res
def r_ctxs(r):
    s = []
    for c in r["cells"]:
        if c["ctx"] not in s: s.append(c["ctx"])
    return s
if __name__ == "__main__":
    concs = [int(x) for x in sys.argv[1].split(",")]; reps = int(sys.argv[2])
    res = [arm(d, concs, reps) for d in sys.argv[3:]]
    print(json.dumps(res, indent=1))
