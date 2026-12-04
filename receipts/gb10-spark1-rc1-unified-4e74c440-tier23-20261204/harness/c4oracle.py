"""Item #107: c=4 spec-0 batched oracle. Base 1a4c7f07 c=4 arms (spec0, DF2, MTP) vs RC 4e74c440 c=4 arms from Item #93,
and spec-8 c=4 vs c=4 spec-0 per binary."""
import json, pathlib, sys
sys.path.insert(0, "/home/lasse/qwen4/rc1-tier1")
import tier1
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rc = json.loads(pathlib.Path("/home/lasse/qwen4/rc1-tier1/out/c4_report.json").read_text())["arms"]
tier1.BINS["rc_4e74c440"] = tier1.BINS["base_1a4c7f07"]   # run_c4 uses this key; point it at base
rep = {"arms": {}}
for arm in ("spec0", "spec8_dflash2_dir", "spec8_mtp"):
    lab = f"base_1a4c7f07__c4__{arm}__A1"
    r = tier1.run_c4(out, lab, tier1.DRAFT_ARMS[arm] + ["--batch", "4"]); rep["arms"][lab] = r  # base serve needs explicit --batch for BGEN slots
    print(lab, r["status"], tier1.hist_key(r["round_groups"]), flush=True)
B = {a: rep["arms"][f"base_1a4c7f07__c4__{a}__A1"]["ids"] for a in ("spec0", "spec8_dflash2_dir", "spec8_mtp")}
R = {a: rc[f"rc_4e74c440__c4__{a}__A1"]["ids"] for a in B}
s = {}
for a in B:
    s[f"rc_vs_base_c4_{a}"] = tier1.cmp_sets(B[a], R[a])
    s[f"base_{a}_vs_base_c4spec0"] = tier1.cmp_sets(B["spec0"], B[a])
    s[f"rc_{a}_vs_rc_c4spec0"] = tier1.cmp_sets(R["spec0"], R[a])
rep["summary"] = s
(out / "c4oracle_report.json").write_text(json.dumps(rep, indent=1) + "\n")
print(json.dumps(s, indent=1))
