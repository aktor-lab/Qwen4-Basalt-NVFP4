#!/usr/bin/env python3
"""Item #258 (RTX PRO 4500 box RTX PRO 4500, sm_120a): exact greedy token-ID parity of B = bc37bcf3 (Optbot #163, #849
GDN solo/batch out-proj fix + #1333/#1328/test updates) vs A = RC1 4e74c440, identical toolchain, identical flags,
spec_0 and spec_8 DFlash2, c=1/2/4/8 (Item #245 session drivers, --deterministic-parity card harness).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "./qwen4-basalt/qwen4-basalt/item245")
import item245_parity as P  # noqa: E402
sys.path.insert(0, "./qwen4-basalt/qwen4-basalt/item258")
import gpu_idle  # noqa: E402
P.wait_gpu_idle = gpu_idle.wait_gpu_idle

CS = ("c1", "c2", "c4", "c8")
N_EXPECT = 5 * 256 + (2 + 4 + 8) * 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True)
    a = ap.parse_args()
    out_root = a.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    arms = {"A_4e74c440": a.parent_bin, "B_bc37bcf3": a.cand_bin}
    bench = a.src / "data/bench"
    conv, struct, prose, prefill = (P.load_ids(bench / f"{n}.ids") for n in ("conv", "struct", "prose", "prefill"))
    c1_prompts = {"conv": ",".join(conv), "struct": ",".join(struct), "prose": ",".join(prose)}
    c1_order = ["conv", "struct", "prose", "conv", "struct"]
    fixtures = [("f0_8k", ",".join(prefill[:8192])), ("f1_conv", ",".join(conv)), ("f2_struct", ",".join(struct)),
                ("f3_prose", ",".join(prose)), ("f4_slice1", ",".join(prefill[8192:8448])),
                ("f5_slice2", ",".join(prefill[8448:8704])), ("f6_slice3", ",".join(prefill[8704:8960])),
                ("f7_slice4", ",".join(prefill[8960:9216]))]
    batches = {c: [(i, fixtures[i][0], fixtures[i][1]) for i in range(n)] for c, n in (("c2", 2), ("c4", 4), ("c8", 8))}
    modes = {"spec0": ["--spec", "0"], "spec8": ["--spec", "8", "--dflash2", P.DRAFTER]}
    ids: dict = {}
    meta: dict = {}
    for arm, binary in arms.items():
        ids[arm], meta[arm] = {}, {}
        for mode, mflags in modes.items():
            print(f"=== {arm} {mode} ===", flush=True)
            r1 = P.run_c1_session(f"c1_{arm}_{mode}", binary, mflags, c1_prompts, c1_order, 256, out_root)
            got = {"c1": [t for r in r1["rows"] for t in r["ids"]]}
            m = {"c1": r1["engine_meta"]}
            for c, n in (("c2", 2), ("c4", 4), ("c8", 8)):
                r = P.run_bgen_session(f"{c}_{arm}_{mode}", binary, mflags, [(c, batches[c])], 128, out_root)
                got[c] = [t for i in range(n) for t in r["rounds"][c]["slots"][str(i)]["ids"]]
                got[c + "_slots"] = [r["rounds"][c]["slots"][str(i)]["ids"] for i in range(n)]
                m[c] = r["engine_meta"]
            m["repeat_ok"] = r1["rows"][0]["ids"] == r1["rows"][3]["ids"] and r1["rows"][1]["ids"] == r1["rows"][4]["ids"]
            ids[arm][mode], meta[arm][mode] = got, m

    def flat(arm, mode):
        return sum((ids[arm][mode][c] for c in CS), [])

    checks: dict = {}
    overall = True
    ref, cand = "A_4e74c440", "B_bc37bcf3"
    for mode in modes:
        cv, rv = flat(cand, mode), flat(ref, mode)
        ok = cv == rv and len(cv) == N_EXPECT and meta[cand][mode]["repeat_ok"]
        per_c = {}
        for c in CS:
            d = {"exact": ids[cand][mode][c] == ids[ref][mode][c], "tokens": len(ids[cand][mode][c]),
                 "matched": sum(1 for x, y in zip(ids[cand][mode][c], ids[ref][mode][c]) if x == y),
                 "diff": P.first_diff(ids[cand][mode][c], ids[ref][mode][c])}
            if c != "c1":
                d["slots_diverged"] = [i for i, (x, y) in enumerate(zip(ids[cand][mode][c + "_slots"], ids[ref][mode][c + "_slots"])) if x != y]
            per_c[c] = d
        checks[mode] = {"exact": ok, "tokens": len(cv), "matched_tokens": sum(1 for x, y in zip(cv, rv) if x == y),
                        "per_c": per_c, "repeat_ok": meta[cand][mode]["repeat_ok"], "first_diff": P.first_diff(cv, rv)}
        (out_root / f"{cand}_{mode}_parity.json").write_text(json.dumps({
            "mode": "spec_0" if mode == "spec0" else "spec_8", "arm": cand, "token_ids": cv, "reference_token_ids": rv,
            "total_tokens": len(cv), "matched_exact": ok, "first_diff": P.first_diff(cv, rv)}) + "\n")
        overall = overall and ok
    s8s0 = {arm: {"exact": flat(arm, "spec8") == flat(arm, "spec0"), "diff": P.first_diff(flat(arm, "spec8"), flat(arm, "spec0")),
                  "per_c": {c: ids[arm]["spec8"][c] == ids[arm]["spec0"][c] for c in CS}} for arm in arms}
    summary = {"schema": "item258-optbot163-parity/1", "reference_arm": ref, "candidate_arm": cand, "overall_pass": overall,
               "tokens_per_arm_mode": N_EXPECT, "checks": checks, "spec8_vs_spec0": s8s0,
               "repeat_ok": {arm: {m: meta[arm][m]["repeat_ok"] for m in modes} for arm in arms}, "engine_meta": meta}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode, c in checks.items():
        print(f"{mode}: exact={c['exact']} {c['matched_tokens']}/{c['tokens']} " +
              " ".join(f"{k}={v['matched']}/{v['tokens']}" for k, v in c["per_c"].items()), flush=True)
    print("s8==s0", {k: v["exact"] for k, v in s8s0.items()})
    print("OVERALL_PASS" if overall else "OVERALL_FAIL", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
