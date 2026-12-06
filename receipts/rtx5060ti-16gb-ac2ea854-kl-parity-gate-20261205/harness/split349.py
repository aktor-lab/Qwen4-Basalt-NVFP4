"""Internal run follow-up: why ac2ea854 (B) leaves the exact DF2-vs-spec0 path only at c=8 (--deterministic-parity).
Inputs: measure349lp.py launches (logprobs=5: per pick `<id> <lp> <id>:<lp> x5`, lp = log-softmax of the raw fp32 head row).
Per (arm pair, stream): output identity vs the logprobs-off gate runs, first split, the two candidates' lp at the split
in both arms (gap = logit gap, since both lps share the row's logsumexp), and |lp_df2 - lp_spec0| over the shared prefix
(0 everywhere = bitwise-invariant numerics; > 0 = the two paths compute different rows before the split).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, math, pathlib, sys
L = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
J = lambda t: json.loads((L / f"{t}.json").read_text())


def parse(p):  # ['tok', 'lp', 'id:lp', ...]
    alts = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in p[2:]]
    return int(p[0]), float(p[1]), alts


def stream_cmp(ra, rb, i):
    oa, ob = ra["output_ids"][i], rb["output_ids"][i]
    la, lb = [parse(p) for p in ra["logprobs"][i]], [parse(p) for p in rb["logprobs"][i]]
    assert len(la) == len(oa) and len(lb) == len(ob), (len(la), len(oa), len(lb), len(ob))
    k = next((j for j, (x, y) in enumerate(zip(oa, ob)) if x != y), None)
    n = k if k is not None else min(len(oa), len(ob))
    d = [abs(la[j][1] - lb[j][1]) for j in range(n)]
    dtop = [max(abs(x[1] - y[1]) for x, y in zip(la[j][2], lb[j][2]) if x[0] == y[0]) if la[j][2] else 0.0 for j in range(n)]
    nz = [j for j in range(n) if d[j] > 0 or dtop[j] > 0]
    out = dict(stream=i, identical=oa == ob, split=k, prefix=n, prefix_rows_lp_differ=len(nz), first_lp_differ=nz[0] if nz else None,
               max_abs_dlp_pick=max(d) if d else 0.0, max_abs_dlp_top5=max(dtop) if dtop else 0.0)
    # near-tie margin (top1 - top2) along the prefix, in each arm
    out["min_margin_prefix_a"] = min((la[j][2][0][1] - la[j][2][1][1]) for j in range(n)) if n else None
    if k is not None:
        ta, tb = oa[k], ob[k]
        def lp_of(row, t):
            return next((v for (i_, v) in row[2] if i_ == t), None)
        out["split_row"] = {"a_pick": ta, "b_pick": tb,
                            "a_lp_a_pick": la[k][1], "a_lp_b_pick": lp_of(la[k], tb),
                            "b_lp_b_pick": lb[k][1], "b_lp_a_pick": lp_of(lb[k], ta),
                            "a_top5": la[k][2], "b_top5": lb[k][2]}
        ga = out["split_row"]["a_lp_a_pick"] - (out["split_row"]["a_lp_b_pick"] if out["split_row"]["a_lp_b_pick"] is not None else float("nan"))
        gb = out["split_row"]["b_lp_b_pick"] - (out["split_row"]["b_lp_a_pick"] if out["split_row"]["b_lp_a_pick"] is not None else float("nan"))
        out["split_row"]["gap_a"] = ga; out["split_row"]["gap_b"] = gb
        out["split_row"]["dlp_same_token_a_pick"] = (out["split_row"]["a_lp_a_pick"] - out["split_row"]["b_lp_a_pick"]) if out["split_row"]["b_lp_a_pick"] is not None else None
        # gap in bf16 steps (ulp of a bf16 at the logit's magnitude; logit unknown, so for |logit| in 8..16 / 16..32 / 32..64)
        out["split_row"]["gap_bf16_ulps_if_logit_8_16_16_32_32_64"] = [abs(ga) / u for u in (2**-4, 2**-3, 2**-2)]
    return out


def pair(a, b):
    A, B = J(a), J(b)
    res = []
    for ra, rb in zip(A["rows"], B["rows"]):
        assert ra["prompt_sha256"] == rb["prompt_sha256"]
        for i in range(len(ra["output_ids"])):
            r = stream_cmp(ra, rb, i); r.update(kind=ra["kind"], workload=ra["workload"]); res.append(r)
    return dict(a=a, b=b, profile=(A["profile"], B["profile"]), mode=(A["mode"], B["mode"]), c=(A["c"], B["c"]),
                hits=((A["decode_hits"], A["decode_lookups"]), (B["decode_hits"], B["decode_lookups"])), streams=res)


def same_ids(a, b):
    A, B = J(a), J(b)
    return all(ra["output_ids"] == rb["output_ids"] for ra, rb in zip(A["rows"], B["rows"]))


out = {"logprobs_do_not_change_outputs": {
           "lpB8df2a==gate-B-c8-df2": same_ids("lpB8df2a", "gate-B-c8-df2"), "lpB8s0a==gate-B-c8-spec0": same_ids("lpB8s0a", "gate-B-c8-spec0"),
           "lpA8df2==gate-A-c8-df2": same_ids("lpA8df2", "gate-A-c8-df2"), "lpA8s0==gate-A-c8-spec0": same_ids("lpA8s0", "gate-A-c8-spec0"),
           "lpB4df2==gate-B-c4-df2": same_ids("lpB4df2", "gate-B-c4-df2"), "lpB4s0==gate-B-c4-spec0": same_ids("lpB4s0", "gate-B-c4-spec0")},
       "pairs": [pair("lpB8df2a", "lpB8s0a"), pair("lpB8df2a", "lpB8df2b"), pair("lpB8s0a", "lpB8s0b"), pair("lpA8df2", "lpA8s0"), pair("lpB4df2", "lpB4s0")]}
print(json.dumps(out, indent=1))
