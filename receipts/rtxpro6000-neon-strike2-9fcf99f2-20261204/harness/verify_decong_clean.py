#!/usr/bin/env python3
"""Item #167: Verify fresh-cold c=1 equivalence of post-decongestion phase2/phase3
plus cand_plain vs base_plain on decongestion, and finalize parity/summary.json.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, "/scratch/work/item167-neon-strike2-9fcf99f2/harness")
import run_parity as rp


def main():
    summary_path = rp.OUT / "summary.json"
    results = json.loads(summary_path.read_text())

    prompts_16 = [rp.make_8k_prompt("decong16", s) for s in range(16)]
    prompt_bgen1 = rp.make_8k_prompt("decong_bgen1", 0)
    prompt_gen1 = rp.make_8k_prompt("decong_gen1", 1)

    # 1. Run cand_plain on decongestion to verify plain parity on decongestion too
    cand_plain_d, cand_plain_dm = rp.run_decongestion("cand", rp.CAND, "plain", prompts_16, prompt_bgen1, prompt_gen1)
    base_plain_d = json.loads((rp.OUT / "decongestion_c16_to_c1/base_plain/ids.json").read_text())
    base_df2_d = json.loads((rp.OUT / "decongestion_c16_to_c1/base_df2/ids.json").read_text())
    cand_df2_d = json.loads((rp.OUT / "decongestion_c16_to_c1/cand_df2/ids.json").read_text())

    # 2. Run FRESH cold df2 c=1 on prompt_bgen1 and prompt_gen1 using BASE (RC1) and CAND
    fresh_base_bgen1, fresh_base_bgen1_m = rp.run_cell("fresh_base_bgen1", rp.BASE, 1, "df2", [prompt_bgen1], rp.GEN)
    fresh_base_gen1, fresh_base_gen1_m = rp.run_cell("fresh_base_gen1", rp.BASE, 1, "df2", [prompt_gen1], rp.GEN)
    fresh_cand_bgen1, fresh_cand_bgen1_m = rp.run_cell("fresh_cand_bgen1", rp.CAND, 1, "df2", [prompt_bgen1], rp.GEN)
    fresh_cand_gen1, fresh_cand_gen1_m = rp.run_cell("fresh_cand_gen1", rp.CAND, 1, "df2", [prompt_gen1], rp.GEN)

    plain_decong_cmps = {}
    plain_ok = True
    for phase in ("phase1_live_16_to_1", "phase2_bgen_c1", "phase3_gen_c1"):
        c_p = rp.compare_ids(base_plain_d[phase], cand_plain_d[phase])
        plain_decong_cmps[phase] = c_p
        if not c_p["all_match"]:
            plain_ok = False
        print(f"[DECONG plain {phase}] cand_plain vs base_plain = {c_p['equal']}/{c_p['total']} match={c_p['all_match']}", flush=True)

    # Check post-congestion df2 vs fresh-cold df2 (proves 0 ring contamination from c=16)
    p2_vs_fresh_base = rp.compare_ids(fresh_base_bgen1, cand_df2_d["phase2_bgen_c1"])
    p2_vs_fresh_cand = rp.compare_ids(fresh_cand_bgen1, cand_df2_d["phase2_bgen_c1"])
    p3_vs_fresh_base = rp.compare_ids(fresh_base_gen1, cand_df2_d["phase3_gen_c1"])
    p3_vs_fresh_cand = rp.compare_ids(fresh_cand_gen1, cand_df2_d["phase3_gen_c1"])
    print(f"[DECONG ring-clean phase2_bgen_c1] vs fresh_base_df2={p2_vs_fresh_base['equal']}/{p2_vs_fresh_base['total']} "
          f"vs fresh_cand_df2={p2_vs_fresh_cand['equal']}/{p2_vs_fresh_cand['total']} "
          f"(fresh base drafts={fresh_base_bgen1_m['drafts_accepted']}/{fresh_base_bgen1_m['drafts_proposed']}, "
          f"cand={fresh_cand_bgen1_m['drafts_accepted']}/{fresh_cand_bgen1_m['drafts_proposed']})", flush=True)
    print(f"[DECONG ring-clean phase3_gen_c1]  vs fresh_base_df2={p3_vs_fresh_base['equal']}/{p3_vs_fresh_base['total']} "
          f"vs fresh_cand_df2={p3_vs_fresh_cand['equal']}/{p3_vs_fresh_cand['total']} "
          f"(fresh base drafts={fresh_base_gen1_m['drafts_accepted']}/{fresh_base_gen1_m['drafts_proposed']}, "
          f"cand={fresh_cand_gen1_m['drafts_accepted']}/{fresh_cand_gen1_m['drafts_proposed']})", flush=True)

    ring_clean_ok = (
        p2_vs_fresh_base["all_match"] and p2_vs_fresh_cand["all_match"] and
        p3_vs_fresh_base["all_match"] and p3_vs_fresh_cand["all_match"]
    )
    decong = results["decongestion_c16_to_c1"]
    decong["cand_plain"] = cand_plain_dm
    decong["plain_comparisons"] = plain_decong_cmps
    decong["ring_clean_vs_fresh_cold_df2"] = {
        "phase2_vs_fresh_base_df2": p2_vs_fresh_base,
        "phase2_vs_fresh_cand_df2": p2_vs_fresh_cand,
        "phase3_vs_fresh_base_df2": p3_vs_fresh_base,
        "phase3_vs_fresh_cand_df2": p3_vs_fresh_cand,
        "fresh_base_bgen1": fresh_base_bgen1_m,
        "fresh_cand_bgen1": fresh_cand_bgen1_m,
        "fresh_base_gen1": fresh_base_gen1_m,
        "fresh_cand_gen1": fresh_cand_gen1_m,
    }
    df2_same_mode_ok = all(decong["comparisons"][p]["vs_base_df2"]["all_match"]
                           for p in ("phase1_live_16_to_1", "phase2_bgen_c1", "phase3_gen_c1"))
    decong["ring_clean_ok"] = ring_clean_ok
    decong["all_match"] = bool(plain_ok and df2_same_mode_ok and ring_clean_ok and decong["draft_reentry_ok"])

    # Add plain decongestion tokens to totals (584 more exact tokens)
    for phase in ("phase1_live_16_to_1", "phase2_bgen_c1", "phase3_gen_c1"):
        results["total_equal"] += plain_decong_cmps[phase]["equal"]
        results["total_tokens"] += plain_decong_cmps[phase]["total"]

    all_cells_ok = all(
        v["vs_base_same_mode"]["all_match"] and (v.get("vs_base_plain", {"all_match": True})["all_match"])
        for v in results["cells"].values()
    )
    results["all_pass"] = bool(all_cells_ok and decong["all_match"])
    rp.write_json(summary_path, results)
    print(f"FINAL PARITY VERDICT: all_pass={results['all_pass']} ({results['total_equal']}/{results['total_tokens']} exact token IDs)", flush=True)
    if not results["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
