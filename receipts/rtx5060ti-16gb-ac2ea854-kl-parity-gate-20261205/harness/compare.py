#!/usr/bin/env python3
"""NVFP4 Quality Showdown #1 — aggregate per-pack scores against the direct BF16 full-vocab reference.
Per workload (prose / code / conv / structured, never collapsed into a struct-heavy composite) and overall
(unweighted mean of the four workloads, plus the row-weighted pooled number for continuity with older receipts).
Error bars: conversation bootstrap (2,000 resamples, stratified by workload). Paired deltas use the same resamples.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import argparse, json
from pathlib import Path

import numpy as np

WL = ["prose", "code", "conv", "structured"]


def load(d):
    z = np.load(Path(d) / "per_row.npz")
    return {k: z[k] for k in z.files}


def conv_stats(z):
    """per conversation sums so a bootstrap is a cheap reweighting"""
    cids, inv = np.unique(z["cid"], return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    out = {"cid": cids, "n": n, "wl": np.array([z["wl"][inv == i][0] for i in range(len(cids))])}
    for k in ("kld", "top1", "nll_pack", "nll_ref"):
        out[k] = np.bincount(inv, weights=z[k].astype(np.float64))
    return out


def metrics(cs, sel):
    n = cs["n"][sel].sum()
    m = {k: cs[k][sel].sum() / n for k in ("kld", "top1", "nll_pack", "nll_ref")}
    m["ppl_ratio"] = float(np.exp(m["nll_pack"] - m["nll_ref"]))
    return m


def boot_idx(cs, B, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        idx = []
        for w in range(len(WL)):
            ix = np.nonzero(cs["wl"] == w)[0]
            idx.append(rng.choice(ix, size=len(ix), replace=True))
        out.append(np.concatenate(idx))
    return out


def summarize(packs, ref_tag, B=2000):
    data = {t: load(d) for t, d in packs.items()}
    css = {t: conv_stats(z) for t, z in data.items()}
    base = css[next(iter(css))]
    for t, cs in css.items():
        assert (cs["cid"] == base["cid"]).all(), "packs scored different conversations"
    boots = boot_idx(base, B, 0)
    res = {"n_convs": int(len(base["cid"])), "n_rows": int(base["n"].sum()), "packs": {}, "paired": {}}

    def scope_sel(cs, w):
        return np.ones(len(cs["n"]), bool) if w == "pooled" else (cs["wl"] == WL.index(w))

    for t, cs in css.items():
        z = data[t]
        r = {}
        for w in WL + ["pooled"]:
            sel = scope_sel(cs, w)
            m = metrics(cs, sel)
            rows = (z["wl"] == WL.index(w)) if w != "pooled" else np.ones(len(z["wl"]), bool)
            bs = {k: [] for k in ("kld", "top1", "ppl_ratio")}
            for bi in boots:
                bi_s = bi[sel[bi]]
                mm = metrics({k: v[bi_s] for k, v in cs.items() if k != "cid"} | {"n": cs["n"][bi_s]}, np.ones(len(bi_s), bool))
                for k in bs:
                    bs[k].append(mm[k])
            r[w] = {"rows": int(cs["n"][sel].sum()), "convs": int(sel.sum()),
                    "kld_mean": m["kld"], "kld_se": float(np.std(bs["kld"], ddof=1)),
                    "kld_median": float(np.median(z["kld"][rows])), "kld_p99": float(np.percentile(z["kld"][rows], 99)),
                    "top1": m["top1"], "top1_se": float(np.std(bs["top1"], ddof=1)),
                    "ppl_ratio": m["ppl_ratio"], "ppl_ratio_se": float(np.std(bs["ppl_ratio"], ddof=1)),
                    "nll_pack": m["nll_pack"], "nll_ref": m["nll_ref"]}
        r["unweighted_4wl"] = {k: float(np.mean([r[w][k] for w in WL])) for k in ("kld_mean", "top1", "ppl_ratio")}
        res["packs"][t] = r
    for t, cs in css.items():
        if t == ref_tag:
            continue
        rc = css[ref_tag]
        p = {}
        for w in WL + ["pooled"]:
            sel = scope_sel(cs, w)
            d0 = {k: metrics(cs, sel)[k] - metrics(rc, sel)[k] for k in ("kld", "top1", "nll_pack")}
            ds = {k: [] for k in d0}
            for bi in boots:
                bi_s = bi[sel[bi]]
                a = metrics({k: v[bi_s] for k, v in cs.items() if k != "cid"} | {"n": cs["n"][bi_s]}, np.ones(len(bi_s), bool))
                b = metrics({k: v[bi_s] for k, v in rc.items() if k != "cid"} | {"n": rc["n"][bi_s]}, np.ones(len(bi_s), bool))
                for k in ds:
                    ds[k].append(a[k] - b[k])
            p[w] = {f"d_{k}": float(d0[k]) for k in d0} | {f"d_{k}_se": float(np.std(ds[k], ddof=1)) for k in ds} | \
                   {f"d_{k}_ci95": [float(np.percentile(ds[k], 2.5)), float(np.percentile(ds[k], 97.5))] for k in ds} | \
                   {"d_kld_rel_pct": float(100 * d0["kld"] / metrics(rc, sel)["kld"])}
        res["paired"][f"{t}_minus_{ref_tag}"] = p
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", required=True, help="tag=dir,tag=dir (dirs hold per_row.npz)")
    ap.add_argument("--ref", required=True, help="tag the paired deltas are taken against")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    packs = dict(x.split("=", 1) for x in a.packs.split(","))
    res = summarize(packs, a.ref)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    for t, r in res["packs"].items():
        print(t, " | ".join(f"{w}: KLD {r[w]['kld_mean']:.4f}±{r[w]['kld_se']:.4f} top1 {100*r[w]['top1']:.2f}% PPLr {r[w]['ppl_ratio']:.4f}"
                            for w in WL + ["pooled"]))
    for k, p in res["paired"].items():
        print(k, " | ".join(f"{w}: dKLD {p[w]['d_kld']:+.4f}±{p[w]['d_kld_se']:.4f} ({p[w]['d_kld_rel_pct']:+.1f}%) dTop1 {100*p[w]['d_top1']:+.2f}pp"
                            for w in WL + ["pooled"]))


if __name__ == "__main__":
    main()
