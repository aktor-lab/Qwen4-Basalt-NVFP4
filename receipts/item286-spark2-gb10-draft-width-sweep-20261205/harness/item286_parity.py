#!/usr/bin/env python3
"""Item #286 (spark2 GB10, sm_121a): exact greedy token-ID parity of every draft-width arm vs --spec 0 on
Unified RC2 6278d542 (one binary, CAS f9ed871f). Modes: spec0 (reference), DF2 --spec 8/4/3/2, MTP (--drafter mtp --spec 8).
Per mode one engine session: c=1 solo conv/struct/prose/conv/struct @256 tok (repeat check) + one overlapping
BGEN c=4 round (4 slots x 128 tok). T=0, seed=42, EOS disabled. (--answer-room is a serve.server flag, not an engine flag.) Every engine runs under memguard.sh 2.5 GiB / 4 s / 1.0 GiB.
Driver reuses run_engine_suite() from the Item #259 parity harness (item259_parity_lib.py, unchanged).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import item259_parity_lib as P  # noqa: E402

HOME = Path.home()
SRC = HOME / "qwen4-work/wt-item251-6278d542"
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
P.COMMON_NO_EXP = [
    "--model", P.MODEL, "--max-context", "8848", "--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
    "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
    "--expert-cache", "10240", "--expert-profile", str(SRC / "data/profiles/qwen4exp-40x256.prof"),
    "--eos-ids", "2147483647",
]
MODES = {
    "spec0": ["--spec", "0"],
    "df2_s8": ["--spec", "8", "--dflash2", P.DRAFTER],
    "df2_s4": ["--spec", "4", "--dflash2", P.DRAFTER],
    "df2_s3": ["--spec", "3", "--dflash2", P.DRAFTER],
    "df2_s2": ["--spec", "2", "--dflash2", P.DRAFTER],
    "mtp_s8": ["--spec", "8", "--drafter", "mtp"],
}
N_EXPECT = 5 * 256 + 4 * 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--modes", default=",".join(MODES), help="subset (spec0 always first); used for the determinism repeat")
    a = ap.parse_args()
    root = a.out_dir
    root.mkdir(parents=True, exist_ok=True)
    bench = SRC / "data/bench"
    conv, struct, prose, prefill = (P.load_ids(bench / f"{n}.ids") for n in ("conv", "struct", "prose", "prefill"))
    cp = {"conv": ",".join(conv), "struct": ",".join(struct), "prose": ",".join(prose)}
    c1_prompts = [(n, cp[n]) for n in ("conv", "struct", "prose", "conv", "struct")]
    fixtures = [("f0_8k", ",".join(prefill[:8192])), ("f1_conv", cp["conv"]), ("f2_struct", cp["struct"]),
                ("f3_prose", cp["prose"])]
    bgen = [("c4", [(i, fixtures[i][0], fixtures[i][1]) for i in range(4)])]

    res: dict = {}
    errors: dict = {}
    sel = [m for m in MODES if m in a.modes.split(",")]
    for mode in sel:
        flags = MODES[mode]
        print(f"=== {mode} {' '.join(flags)} ===", flush=True)
        try:
            res[mode] = P.run_engine_suite(mode, a.bin, EXP, flags, c1_prompts, 256, bgen, 128, root)
        except Exception as e:  # noqa: BLE001
            errors[mode] = repr(e)[:2000]
            print(f"MODE {mode} FAILED: {errors[mode]}", flush=True)

    def split(r):
        c1 = [t for row in r["c1_rows"] for t in row["ids"]]
        slots = [r["rounds"]["c4"]["slots"][str(i)]["ids"] for i in range(4)]
        return c1, slots

    def repeat_ok(r):
        rows = r["c1_rows"]
        return rows[0]["ids"] == rows[3]["ids"] and rows[1]["ids"] == rows[4]["ids"]

    if "spec0" not in res:
        (root / "parity_summary.json").write_text(json.dumps({"overall_pass": False, "errors": errors}, indent=2) + "\n")
        print("OVERALL_FAIL (no spec0 reference)", flush=True)
        return 1
    r_c1, r_slots = split(res["spec0"])
    ref_flat = r_c1 + [t for s in r_slots for t in s]
    overall = len(ref_flat) == N_EXPECT and repeat_ok(res["spec0"]) and res["spec0"]["rounds"]["c4"]["overlap"]
    (root / "spec0_self_parity.json").write_text(json.dumps({
        "mode": "spec_0", "arm": "spec0", "token_ids": ref_flat, "reference_token_ids": ref_flat,
        "total_tokens": len(ref_flat), "matched_exact": overall}) + "\n")
    checks: dict = {}
    for mode in sel:
        if mode == "spec0":
            continue
        if mode not in res:
            overall = False
            checks[mode] = {"exact": False, "error": errors.get(mode)}
            continue
        c1, slots = split(res[mode])
        flat = c1 + [t for s in slots for t in s]
        ok = flat == ref_flat and len(flat) == N_EXPECT and repeat_ok(res[mode])
        checks[mode] = {
            "exact": ok, "tokens": len(flat), "matched_tokens": sum(1 for x, y in zip(flat, ref_flat) if x == y),
            "c1": {"tokens": len(c1), "exact": c1 == r_c1, "diff": P.first_diff(c1, r_c1)},
            "c4": {"tokens": sum(map(len, slots)), "exact": slots == r_slots,
                   "overlap": res[mode]["rounds"]["c4"]["overlap"],
                   "slots_diverged": [i for i, (x, y) in enumerate(zip(slots, r_slots)) if x != y]},
            "repeat_ok": repeat_ok(res[mode]), "engine_meta": res[mode]["engine_meta"],
        }
        (root / f"{mode}_parity.json").write_text(json.dumps({
            "mode": "spec_8", "arm": mode, "token_ids": flat, "reference_token_ids": ref_flat,
            "total_tokens": len(flat), "matched_exact": ok, "first_diff": P.first_diff(flat, ref_flat)}) + "\n")
        overall = overall and ok
        print(f"{mode} vs spec0: exact={ok} {checks[mode]['matched_tokens']}/{len(flat)} "
              f"c1={checks[mode]['c1']['exact']} c4={checks[mode]['c4']['exact']} "
              f"overlap={checks[mode]['c4']['overlap']}", flush=True)
    summary = {"schema": "item286-draft-width-parity/1", "reference": "spec0", "overall_pass": overall,
               "tokens_per_mode": N_EXPECT, "exp": EXP, "modes": MODES, "checks": checks, "errors": errors,
               "spec0_repeat_ok": repeat_ok(res["spec0"]), "spec0_c4_overlap": res["spec0"]["rounds"]["c4"]["overlap"]}
    (root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("OVERALL_PASS" if overall else "OVERALL_FAIL", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
