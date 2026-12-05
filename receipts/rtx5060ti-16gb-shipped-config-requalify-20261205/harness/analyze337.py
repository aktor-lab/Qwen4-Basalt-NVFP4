"""Internal run analysis: per-workload tok/s c=1/4/8 (shipped profile A = mean of A1, A2), profile ABBA delta with Welch 95% CI,
greedy parity counts (det=1 gate + det=0 user-config incl. bgen8), prefill-step check, VRAM/power/clock summary.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: LOGDIR OUT_JSON
"""
import csv, json, math, pathlib, statistics as st, sys

LOGS = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
WL = ["prose", "code", "conv", "structured"]
CS = [1, 4, 8]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def load(tag):
    p = LOGS / f"{tag}.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def gpu(tag):
    frees, used, pw, sm, pl, mem = [], [], [], [], set(), []
    p = LOGS / f"{tag}.gpu"
    if p.exists():
        for row in csv.reader(p.read_text().splitlines()):
            try:
                frees.append(int(float(row[1]))); used.append(int(float(row[2]))); pw.append(float(row[4]))
                sm.append(int(float(row[5]))); pl.add(row[6].strip()); mem.append(int(float(row[7])))
            except (ValueError, IndexError):
                pass
    return dict(min_free_mib=min(frees) if frees else None, peak_used_mib=max(used) if used else None,
                max_power_w=max(pw) if pw else None, max_sm_mhz=max(sm) if sm else None,
                max_mem_mhz=max(mem) if mem else None, power_limit_w=sorted(pl))


def welch(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a), st.variance(b)
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if se > 0 else na + nb - 2
    t = T975.get(int(df), 2.0 if df > 10 else 2.776) if df >= 1 else 12.706
    d = mb - ma
    return dict(delta_pct=100 * d / ma, ci95_pct=[100 * (d - t * se) / ma, 100 * (d + t * se) / ma], df=round(df, 1))


def prefix_match(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def cmp_rows(ref_rows, cand_rows):
    """Token parity: per stream, matched prefix tokens / reference tokens (length mismatch counts as a diff)."""
    idx = {(r["workload"], r["rep"], r["kind"]): r for r in ref_rows}
    match = total = rows_exact = rows = 0
    diffs = []
    for r in cand_rows:
        k = (r["workload"], r["rep"], r["kind"])
        if k not in idx:
            continue
        for s, (o, ro) in enumerate(zip(r["output_ids"], idx[k]["output_ids"])):
            m = prefix_match(o, ro)
            t = max(len(o), len(ro))
            match += m; total += t; rows += 1
            if m == t:
                rows_exact += 1
            else:
                diffs.append(dict(workload=k[0], rep=k[1], kind=k[2], stream=s, first_diff=m, len=[len(o), len(ro)]))
    return dict(tokens_matched=match, tokens_total=total, streams_exact=rows_exact, streams=rows, diffs=diffs[:24])


res = dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], item=337, launches={}, bench={}, abba={},
           parity={}, bundled={}, spec0={}, prefill={}, guard={})
tags = sorted(p.stem for p in LOGS.glob("*.json") if not p.stem.startswith("smoke") and "summary" not in p.stem)
all_prefill = []
for t in tags:
    d = load(t)
    if not d:
        res["launches"][t] = dict(ok=False)
        continue
    g = gpu(t)
    pf = [p for p in d.get("prefill", []) if p["tokens"] > 1000]
    all_prefill += pf
    res["launches"][t] = dict(ok=not d.get("error") and not d.get("crash") and not d.get("preempted"), error=d.get("error"),
                              crash=d.get("crash"), preempted=d.get("preempted"), ready_s=d.get("ready_s"), wall_s=d.get("wall_s"),
                              drafts_accepted=d.get("drafts_accepted"), drafts_offered=d.get("drafts_offered"),
                              acceptance=(d["drafts_accepted"] / d["drafts_offered"]) if d.get("drafts_offered") else None,
                              vram_free_loaded=d.get("vram_free_loaded"), drafter_lines=d.get("drafter_lines"), args=d.get("args"),
                              decode_hit_rate=(d["decode_hits"] / d["decode_lookups"]) if d.get("decode_lookups") else None,
                              prefill_tokens_max=max((p["tokens"] for p in pf), default=None),
                              prefill_ms_median=st.median([p["ms"] for p in pf]) if pf else None, **g)

res["prefill"] = dict(requests=len(all_prefill), max_prompt_tokens=max((p["tokens"] for p in all_prefill), default=None),
                      all_le_8192=all(p["tokens"] <= 8192 for p in all_prefill),
                      side="<=8193 (fast side of the 8,194-token step)" if all(p["tokens"] <= 8193 for p in all_prefill) else "MIXED",
                      ms_median=st.median([p["ms"] for p in all_prefill]) if all_prefill else None,
                      ms_min=min((p["ms"] for p in all_prefill), default=None), ms_max=max((p["ms"] for p in all_prefill), default=None))


def rows_of(tag):
    d = load(tag)
    return d["rows"] if d else []


for c in CS:
    arms = {f"{a}{i}": rows_of(f"abba-c{c}-{a}{i}") for i, a in enumerate("ABBA")}
    for w in WL:
        cell = {}
        for metric in ("decode_tps", "e2e_tps"):
            per = {k: [r[metric] for r in v if r["workload"] == w] for k, v in arms.items()}
            A = per["A0"] + per["A3"]
            B = per["B1"] + per["B2"]
            if len(A) >= 2 and len(B) >= 2:
                cell[metric] = dict(arm_means={k: round(st.mean(v), 2) for k, v in per.items() if v}, A_mean=round(st.mean(A), 2),
                                    A_median=round(st.median(A), 2), A_sd=round(st.stdev(A), 2), B_mean=round(st.mean(B), 2),
                                    n=[len(A), len(B)], **{k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v]) if k != "df" else v
                                                           for k, v in welch(A, B).items()})
        res["abba"][f"c{c}:{w}"] = cell
    # profile-change numerics: A vs B outputs, A1 vs A2 repeatability
    res["parity"][f"c{c}:A0_vs_A3_repeat"] = cmp_rows(arms["A0"], arms["A3"])
    res["parity"][f"c{c}:B1_vs_B2_repeat"] = cmp_rows(arms["B1"], arms["B2"])
    res["parity"][f"c{c}:profileB_vs_profileA"] = cmp_rows(arms["A0"], arms["B1"])
    s0 = rows_of(f"spec0-c{c}-A")
    res["parity"][f"c{c}:df2_vs_spec0_det0"] = cmp_rows(s0, arms["A0"])
    res["spec0"][f"c{c}"] = {w: round(st.mean([r["decode_tps"] for r in s0 if r["workload"] == w]), 2) for w in WL if any(r["workload"] == w for r in s0)}
    bu = rows_of(f"bundled-c{c}-A")
    res["bundled"][f"c{c}"] = {w: dict(decode=round(st.mean([r["decode_tps"] for r in bu if r["workload"] == w]), 2),
                                        e2e=round(st.mean([r["e2e_tps"] for r in bu if r["workload"] == w]), 2))
                               for w in WL if any(r["workload"] == w for r in bu)}
    res["parity"][f"c{c}:bundled_vs_spec0_det0"] = cmp_rows(s0, bu)

g_df2, g_s0 = rows_of("gate-det1-df2"), rows_of("gate-det1-spec0")
res["parity"]["gate_det1_df2_vs_spec0"] = cmp_rows(g_s0, g_df2)
for kind in ("solo", "bgen4", "bgen8"):
    res["parity"][f"gate_det1_{kind}"] = cmp_rows([r for r in g_s0 if r["kind"] == kind], [r for r in g_df2 if r["kind"] == kind])

res["guard"] = dict(min_free_mib=min((v.get("min_free_mib") or 1e9) for v in res["launches"].values()),
                    power_limits=sorted({p for v in res["launches"].values() for p in (v.get("power_limit_w") or [])}),
                    max_sm_mhz=max((v.get("max_sm_mhz") or 0) for v in res["launches"].values()),
                    launches_ok=sum(1 for v in res["launches"].values() if v.get("ok")), launches=len(res["launches"]))
OUT.write_text(json.dumps(res, indent=1) + "\n")

# console tables
print("| c | workload | A1 | B1 | B2 | A2 | shipped (A mean) | E2E A | profile B vs A (95% CI) |")
for c in CS:
    for w in WL:
        cell = res["abba"].get(f"c{c}:{w}", {})
        d, e = cell.get("decode_tps"), cell.get("e2e_tps")
        if not d:
            print(f"| {c} | {w} | missing |"); continue
        am = d["arm_means"]
        print(f"| {c} | {w} | {am.get('A0')} | {am.get('B1')} | {am.get('B2')} | {am.get('A3')} | **{d['A_mean']}** | {e['A_mean'] if e else ''} | "
              f"{d['delta_pct']:+.2f}% [{d['ci95_pct'][0]:+.2f}, {d['ci95_pct'][1]:+.2f}] |")
for k, v in res["parity"].items():
    print(k, f"{v['tokens_matched']}/{v['tokens_total']} tokens, {v['streams_exact']}/{v['streams']} streams exact", v["diffs"][:3])
print("spec0", res["spec0"]); print("bundled", res["bundled"]); print("prefill", res["prefill"]); print("guard", res["guard"])
for t, v in res["launches"].items():
    print(t, v.get("ok"), v.get("ready_s") and round(v["ready_s"], 1), v.get("acceptance") and round(v["acceptance"], 3), v.get("min_free_mib"), v.get("vram_free_loaded"), v.get("max_sm_mhz"), (v.get("drafter_lines") or [""])[:1])
