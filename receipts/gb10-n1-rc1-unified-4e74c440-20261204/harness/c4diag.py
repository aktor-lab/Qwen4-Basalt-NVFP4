"""Internal run c=4 divergence localization (RC 4e74c440, spec 0, --deterministic-parity, 512 tokens).
 alone:    --max-running 4 engine, each prompt alone in slot 0 (BGEN, no more=1)  -> separates slot-pool layout from batching
 together: same engine, then slots 0-3 together (more=1 on first three)
 noq80p_*: same pair plus c=1 solo with q80p_2048 dropped from --exp"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import tier1 as T
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
oracle = json.loads((out.parent / "out/c1_report.json").read_text())["arms"]["rc_4e74c440__spec0__A1"]["ids"]

def alone_then_together(label, common):
    cmd = [T.BINS["rc_4e74c440"], "--serve", "--model", T.MODEL, "--max-context", "8192", "--max-running", "4", *common, "--spec", "0"]
    eng = T.Engine(cmd, out, label)
    alone = {}
    for name in T.PROMPTS:
        eng.send(f"BGEN 0 {T.TOKENS} temperature=0 {T.ids_of(name)}")
        toks = []
        while True:
            l = eng.read(); f = l.split()
            if not f: continue
            if f[0] == "T": toks.append(int(f[1]))
            elif f[0] == "BT" and f[1] == "0": toks.extend(int(x) for x in f[2:])
            elif f[0] == "BDONE" or (f[0] == "BADM" and f[2] == "0"): break
            elif f[0] == "ERR": raise RuntimeError(l)
        alone[name] = toks
    eng.stop()
    return alone

rep = {}
rep["alone_in_slot0_maxrun4"] = T.cmp_sets(oracle, alone_then_together("diag_alone_maxrun4", T.COMMON))
print("alone vs c1 oracle", rep["alone_in_slot0_maxrun4"], flush=True)
exp_noq = "a3b_down_stream_min=65,df2_busy_slots=8,df2_busy_window=1"
common_noq = [x if x != T.EXP else exp_noq for x in T.COMMON]
T.COMMON[:] = common_noq
c1 = T.run_c1(out, "diag_noq80p_c1_spec0", T.BINS["rc_4e74c440"], ["--spec", "0"], order=T.PROMPTS)
c4 = T.run_c4(out, "diag_noq80p_c4_spec0", ["--spec", "0"])
rep["noq80p_c1_vs_q80p_c1"] = T.cmp_sets(oracle, c1["ids"])
rep["noq80p_c4_vs_noq80p_c1"] = T.cmp_sets(c1["ids"], c4["ids"])
rep["noq80p_c4_overlap"] = c4["slots_overlap"]; rep["noq80p_c4_hist"] = T.hist_key(c4["round_groups"])
print(json.dumps(rep, indent=1))
(out / "c4diag_report.json").write_text(json.dumps(rep, indent=1) + "\n")
