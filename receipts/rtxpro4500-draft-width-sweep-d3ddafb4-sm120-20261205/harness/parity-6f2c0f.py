#!/usr/bin/env python3
"""Item #276 (RTX PRO 4500 box RTX PRO 4500, sm_120a): exact greedy token-ID parity of every draft-width arm vs
--spec 0 on RC2 d3ddafb4 (one binary). Modes: spec0 (reference), DF2 --spec 8/4/3/2, MTP (--drafter mtp, --spec 8).
c=1 session (conv/struct/prose/conv/struct, 256 tok, repeat check) + c=8 bgen (8 slots x 128 tok) per mode.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
QB = Path("./qwen4-basalt/qwen4-basalt")
sys.path.insert(0, str(QB / "item245"))
import item245_parity as P  # noqa: E402

MODES = {
    "spec0": ["--spec", "0"],
    "df2_s8": ["--spec", "8", "--dflash2", P.DRAFTER],
    "df2_s4": ["--spec", "4", "--dflash2", P.DRAFTER],
    "df2_s3": ["--spec", "3", "--dflash2", P.DRAFTER],
    "df2_s2": ["--spec", "2", "--dflash2", P.DRAFTER],
    "mtp_s8": ["--spec", "8", "--drafter", "mtp"],
}
CS = ("c1", "c8")
N_EXPECT = 5 * 256 + 8 * 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=QB / "src-item256")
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
    batch8 = [(i, fixtures[i][0], fixtures[i][1]) for i in range(8)]
    ids: dict = {}
    meta: dict = {}
    errors: dict = {}
    for mode, mflags in MODES.items():
        print(f"=== {mode} {' '.join(mflags)} ===", flush=True)
        try:
            r1 = P.run_c1_session(f"c1_{mode}", a.bin, mflags, c1_prompts, c1_order, 256, out_root)
            r8 = P.run_bgen_session(f"c8_{mode}", a.bin, mflags, [("c8", batch8)], 128, out_root)
        except Exception as e:  # noqa: BLE001
            print(f"MODE {mode} FAILED: {e!r}"[:2000], flush=True)
            errors[mode] = repr(e)[:2000]
            continue
        ids[mode] = {"c1": [t for r in r1["rows"] for t in r["ids"]],
                     "c8": [t for i in range(8) for t in r8["rounds"]["c8"]["slots"][str(i)]["ids"]],
                     "c8_slots": [r8["rounds"]["c8"]["slots"][str(i)]["ids"] for i in range(8)]}
        meta[mode] = {"c1": r1["engine_meta"], "c8": r8["engine_meta"],
                      "repeat_ok": r1["rows"][0]["ids"] == r1["rows"][3]["ids"] and r1["rows"][1]["ids"] == r1["rows"][4]["ids"]}

    def flat(m):
        return ids[m]["c1"] + ids[m]["c8"]

    ref = "spec0"
    checks: dict = {}
    if ref not in ids:
        (out_root / "parity_summary.json").write_text(json.dumps({"overall_pass": False, "errors": errors}, indent=2) + "\n")
        print("OVERALL_FAIL (no spec0 reference)", flush=True)
        return 1
    overall = len(flat(ref)) == N_EXPECT and meta[ref]["repeat_ok"]
    (out_root / "spec0_self_parity.json").write_text(json.dumps({
        "mode": "spec_0", "arm": ref, "token_ids": flat(ref), "reference_token_ids": flat(ref),
        "total_tokens": len(flat(ref)), "matched_exact": overall, "repeat_ok": meta[ref]["repeat_ok"]}) + "\n")
    for mode in MODES:
        if mode == ref:
            continue
        if mode not in ids:
            overall = False
            checks[mode] = {"exact": False, "error": errors.get(mode)}
            continue
        cv, rv = flat(mode), flat(ref)
        ok = cv == rv and len(cv) == N_EXPECT and meta[mode]["repeat_ok"]
        per_c = {c: {"exact": ids[mode][c] == ids[ref][c], "tokens": len(ids[mode][c]),
                     "matched": sum(1 for x, y in zip(ids[mode][c], ids[ref][c]) if x == y),
                     "diff": P.first_diff(ids[mode][c], ids[ref][c])} for c in CS}
        per_c["c8"]["slots_diverged"] = [i for i, (x, y) in enumerate(zip(ids[mode]["c8_slots"], ids[ref]["c8_slots"])) if x != y]
        checks[mode] = {"exact": ok, "tokens": len(cv), "matched_tokens": sum(1 for x, y in zip(cv, rv) if x == y),
                        "per_c": per_c, "repeat_ok": meta[mode]["repeat_ok"], "first_diff": P.first_diff(cv, rv)}
        (out_root / f"{mode}_parity.json").write_text(json.dumps({
            "mode": "spec_8", "arm": mode, "token_ids": cv, "reference_token_ids": rv,
            "total_tokens": len(cv), "matched_exact": ok, "first_diff": P.first_diff(cv, rv)}) + "\n")
        overall = overall and ok
    summary = {"schema": "item276-draft-width-parity/1", "reference": ref, "overall_pass": overall,
               "tokens_per_mode": N_EXPECT, "modes": {m: f for m, f in MODES.items()}, "checks": checks,
               "repeat_ok": {m: meta[m]["repeat_ok"] for m in meta}, "errors": errors, "engine_meta": meta}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode, c in checks.items():
        if "per_c" not in c:
            print(f"{mode}: ERROR {c.get('error')}", flush=True)
            continue
        print(f"{mode} vs spec0: exact={c['exact']} {c['matched_tokens']}/{c['tokens']} " +
              " ".join(f"{k}={v['matched']}/{v['tokens']}" for k, v in c["per_c"].items() if isinstance(v, dict)), flush=True)
    print("OVERALL_PASS" if overall else "OVERALL_FAIL", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
