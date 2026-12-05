#!/usr/bin/env python3
"""Item #247 / Item201 CR-1 (RTX PRO 4500 box RTX PRO 4500, sm_120a): single-binary exact greedy token-ID parity of
59d80849 arms B1/B2/B12 vs A_base (--exp dense_tc_one_splitk=0,gates_wide_grid=0), spec_0 and spec_8 DFlash2, c=1/4/8.
Reuses the Item #245 session drivers.  Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "./qwen4-basalt/qwen4-basalt/item245")
import item245_parity as P  # noqa: E402

BASE_EXP = P.EXP_STR
ARMS = {
    "A_base": "dense_tc_one_splitk=0,gates_wide_grid=0",
    "B1_dense_tc_one": "dense_tc_one_splitk=1,gates_wide_grid=0",
    "B2_gates_wide": "dense_tc_one_splitk=0,gates_wide_grid=1",
    "B12_combined": "dense_tc_one_splitk=1,gates_wide_grid=1",
}
N_EXPECT = 2816


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path("./qwen4-basalt/qwen4-basalt/src-item201"))
    a = ap.parse_args()
    out_root = a.out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    bench = a.src / "data/bench"
    conv, struct, prose, prefill = (P.load_ids(bench / f"{n}.ids") for n in ("conv", "struct", "prose", "prefill"))
    c1_prompts = {"conv": ",".join(conv), "struct": ",".join(struct), "prose": ",".join(prose)}
    c1_order = ["conv", "struct", "prose", "conv", "struct"]
    fixtures = [("f0_8k", ",".join(prefill[:8192])), ("f1_conv", ",".join(conv)), ("f2_struct", ",".join(struct)),
                ("f3_prose", ",".join(prose)), ("f4_slice1", ",".join(prefill[8192:8448])),
                ("f5_slice2", ",".join(prefill[8448:8704])), ("f6_slice3", ",".join(prefill[8704:8960])),
                ("f7_slice4", ",".join(prefill[8960:9216]))]
    c4_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(4)]
    c8_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(8)]
    modes = {"spec0": ["--spec", "0"], "spec8": ["--spec", "8", "--dflash2", P.DRAFTER]}
    base_flags = list(P.COMMON_FLAGS)
    ei = base_flags.index("--exp")

    ids: dict[str, dict[str, dict[str, list[int]]]] = {}
    meta: dict = {}
    for arm, exp in ARMS.items():
        flags = base_flags[:ei + 1] + [f"{BASE_EXP},{exp}"] + base_flags[ei + 2:]
        P.COMMON_FLAGS = flags
        ids[arm] = {}
        meta[arm] = {}
        for mode, mflags in modes.items():
            print(f"=== {arm} {mode} ({exp}) ===", flush=True)
            r1 = P.run_c1_session(f"c1_{arm}_{mode}", a.bin, mflags, c1_prompts, c1_order, 256, out_root)
            r4 = P.run_bgen_session(f"c4_{arm}_{mode}", a.bin, mflags, [("c4", c4_batch)], 128, out_root)
            r8 = P.run_bgen_session(f"c8_{arm}_{mode}", a.bin, mflags, [("c8", c8_batch)], 128, out_root)
            c1 = [t for r in r1["rows"] for t in r["ids"]]
            c4 = [t for i in range(4) for t in r4["rounds"]["c4"]["slots"][str(i)]["ids"]]
            c8 = [t for i in range(8) for t in r8["rounds"]["c8"]["slots"][str(i)]["ids"]]
            repeat_ok = r1["rows"][0]["ids"] == r1["rows"][3]["ids"] and r1["rows"][1]["ids"] == r1["rows"][4]["ids"]
            ids[arm][mode] = {"c1": c1, "c4": c4, "c8": c8}
            meta[arm][mode] = {"repeat_ok": repeat_ok, "c1": r1["engine_meta"], "c4": r4["engine_meta"],
                               "c8": r8["engine_meta"]}

    checks = {}
    overall = True
    for arm in ARMS:
        if arm == "A_base":
            continue
        arm_ok = True
        checks[arm] = {}
        for mode in modes:
            cand = ids[arm][mode]["c1"] + ids[arm][mode]["c4"] + ids[arm][mode]["c8"]
            ref = ids["A_base"][mode]["c1"] + ids["A_base"][mode]["c4"] + ids["A_base"][mode]["c8"]
            ok = cand == ref and len(cand) == N_EXPECT and meta[arm][mode]["repeat_ok"]
            matched = sum(1 for x, y in zip(cand, ref) if x == y)
            per_c = {c: {"exact": ids[arm][mode][c] == ids["A_base"][mode][c], "tokens": len(ids[arm][mode][c]),
                         "diff": P.first_diff(ids[arm][mode][c], ids["A_base"][mode][c])} for c in ("c1", "c4", "c8")}
            checks[arm][mode] = {"exact": ok, "tokens": len(cand), "matched_tokens": matched, "per_c": per_c,
                                 "repeat_ok": meta[arm][mode]["repeat_ok"], "first_diff": P.first_diff(cand, ref)}
            (out_root / f"{arm}_{mode}_parity.json").write_text(json.dumps({
                "mode": "spec_0" if mode == "spec0" else "spec_8", "arm": arm, "token_ids": cand,
                "reference_token_ids": ref, "total_tokens": len(cand), "matched_exact": ok,
                "first_diff": P.first_diff(cand, ref)}) + "\n")
            arm_ok = arm_ok and ok
        s8 = sum((ids[arm]["spec8"][c] for c in ("c1", "c4", "c8")), [])
        s0 = sum((ids[arm]["spec0"][c] for c in ("c1", "c4", "c8")), [])
        checks[arm]["spec8_vs_spec0"] = {"exact": s8 == s0, "diff": P.first_diff(s8, s0)}
        checks[arm]["pass"] = arm_ok
        overall = overall and arm_ok
    a_s8 = sum((ids["A_base"]["spec8"][c] for c in ("c1", "c4", "c8")), [])
    a_s0 = sum((ids["A_base"]["spec0"][c] for c in ("c1", "c4", "c8")), [])
    summary = {"schema": "item201-cr1-parity/1", "reference_arm": "A_base", "overall_pass": overall,
               "A_base_spec8_vs_spec0": {"exact": a_s8 == a_s0, "diff": P.first_diff(a_s8, a_s0)},
               "A_base_repeat_ok": {m: meta["A_base"][m]["repeat_ok"] for m in modes},
               "tokens_per_arm_mode": N_EXPECT, "checks": checks, "engine_meta": meta}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for arm, c in checks.items():
        print(f"{arm}: pass={c['pass']} spec0={c['spec0']['matched_tokens']}/{c['spec0']['tokens']} "
              f"spec8={c['spec8']['matched_tokens']}/{c['spec8']['tokens']} s8==s0={c['spec8_vs_spec0']['exact']}", flush=True)
    print("OVERALL_PASS" if overall else "OVERALL_FAIL", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
