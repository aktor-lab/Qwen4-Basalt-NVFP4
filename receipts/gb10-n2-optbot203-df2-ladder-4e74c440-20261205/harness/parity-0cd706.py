#!/usr/bin/env python3
"""Item #209 (Optbot #203 T1, DGX Spark #2 sm_121a): exact greedy token-ID parity for the zero-code graduated
DFlash2 ladder on ONE 4e74c440 CAS binary. Arms differ only in --exp:
  A  : df2_busy_slots=8,df2_busy_window=1 (GB10 default)
  B1 : df2_busy_slots=8,df2_busy_window=3
  B2 : df2_busy_slots=8,df2_busy_window=4
  B3 : df2_busy_slots=16,df2_busy_window=1,df2_c8_cap=24
Each arm: BGEN c=4 / c=8 / c=16 cold batches (128 tok/slot, 8K fixture in slot 0) at spec=0 and spec=8 --dflash2.
Checks: arm spec0 == A spec0, arm spec8 == A spec0 (lossless) and arm spec8 == A spec8.
Reuses item186_parity.run_bgen_session (memguard.sh 2.5 GiB soft / 4s hold / 1.0 GiB hard around every engine).
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "qwen4-work/item186"))
import item186_parity as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item209_run_arm import ARM_EXP  # noqa: E402

CONCS = (4, 8, 16)
BGEN_NTOK = 128


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    bench_dir = P.SRC / "data/bench"
    conv, struct, prose = (P.load_ids(bench_dir / f"{n}.ids") for n in ("conv", "struct", "prose"))
    prefill = P.load_ids(bench_dir / "prefill.ids")
    fixtures = [
        ("f0_8k", ",".join(prefill[:8192])),
        ("f1_conv", ",".join(conv)),
        ("f2_struct", ",".join(struct)),
        ("f3_prose", ",".join(prose)),
    ]
    for idx in range(4, 16):
        start = 8192 + (idx - 4) * 256
        fixtures.append((f"f{idx}_slice{idx - 3}", ",".join(prefill[start : start + 256])))

    modes = {"spec0": ["--spec", "0"], "spec8": ["--spec", "8", "--dflash2", P.DRAFTER]}
    res: dict[str, dict[str, dict[int, dict]]] = {}
    for arm in ("A", "B1", "B2", "B3"):
        res[arm] = {}
        for mode, flags in modes.items():
            res[arm][mode] = {}
            for c in CONCS:
                batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(c)]
                res[arm][mode][c] = P.run_bgen_session(
                    f"c{c}_{arm}_{mode}", args.bin, c, ARM_EXP[arm], flags, [(f"c{c}", batch)], BGEN_NTOK, out_root
                )

    def flat(arm: str, mode: str, c: int) -> list[int]:
        d = res[arm][mode][c]
        return [t for i in range(c) for t in d["rounds"][f"c{c}"]["slots"][str(i)]["ids"]]

    expected = sum(c * BGEN_NTOK for c in CONCS)
    summary = {"schema": "item209-parity/1", "binary": args.bin, "arm_exp": ARM_EXP, "expected_tokens_per_mode": expected, "arms": {}}
    overall = True
    ref_s0 = [t for c in CONCS for t in flat("A", "spec0", c)]
    ref_s8 = [t for c in CONCS for t in flat("A", "spec8", c)]
    for arm in ("A", "B1", "B2", "B3"):
        per_c = {}
        for c in CONCS:
            s0, s8 = flat(arm, "spec0", c), flat(arm, "spec8", c)
            a0, a8 = flat("A", "spec0", c), flat("A", "spec8", c)
            per_c[f"c{c}"] = {
                "tokens": len(s8),
                "spec0_vs_A_spec0": s0 == a0,
                "spec8_vs_A_spec0": s8 == a0,
                "spec8_vs_A_spec8": s8 == a8,
                "first_diff_spec8_vs_A_spec0": P.first_diff(s8, a0),
                "overlap": res[arm]["spec8"][c]["rounds"][f"c{c}"]["overlap"],
                "engine_meta_spec8": res[arm]["spec8"][c]["engine_meta"],
            }
        cand_s0 = [t for c in CONCS for t in flat(arm, "spec0", c)]
        cand_s8 = [t for c in CONCS for t in flat(arm, "spec8", c)]
        ok = (
            len(cand_s8) == expected and len(cand_s0) == expected
            and cand_s0 == ref_s0 and cand_s8 == ref_s0 and cand_s8 == ref_s8
        )
        overall &= ok
        summary["arms"][arm] = {"pass": ok, "per_conc": per_c}
        # fast_gate --parity-cmd-spec{0,8} payloads (reference = control arm A greedy spec0 / spec8)
        (out_root / f"{arm}_spec0_parity.json").write_text(json.dumps({
            "mode": "spec_0", "token_ids": cand_s0, "reference_token_ids": ref_s0,
            "total_tokens": len(cand_s0), "first_diff": P.first_diff(cand_s0, ref_s0)}) + "\n")
        (out_root / f"{arm}_spec8_parity.json").write_text(json.dumps({
            "mode": "spec_8", "token_ids": cand_s8, "reference_token_ids": ref_s0,
            "total_tokens": len(cand_s8), "first_diff": P.first_diff(cand_s8, ref_s0)}) + "\n")
    summary["overall_pass"] = overall
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({a: {"pass": v["pass"], **{c: {k: v["per_conc"][c][k] for k in ("spec0_vs_A_spec0", "spec8_vs_A_spec0", "spec8_vs_A_spec8")} | {"offered": v["per_conc"][c]["engine_meta_spec8"].get("serve_drafts_offered"), "accepted": v["per_conc"][c]["engine_meta_spec8"].get("serve_drafts_accepted")} for c in v["per_conc"]}} for a, v in summary["arms"].items()}, indent=1), flush=True)
    print(f"PARITY overall_pass={overall}", flush=True)
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
