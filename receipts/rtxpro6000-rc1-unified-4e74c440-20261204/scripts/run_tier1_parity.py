#!/usr/bin/env python3
"""Item #94 Tier-1 Full-Residency Exact Greedy Parity on RTX PRO 6000 Blackwell (RTX PRO 6000 box).
Candidate RC1: 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc (SHA256 72cc3331...)
Baseline:      1a4c7f073aabe5f684a9faf156c2b479f0999675 (SHA256 0c1c45f4...)
Model:         Official #1263 pack Qwen4-35B-A3B-NVFP4.basalt (SHA256 1352133c...)
Drafter:       RadixArk--Qwen4-35B-A3B-Dflash2 (SHA256 50dd263e...)
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json, os, pathlib, re, subprocess as sp, sys, time

OUT = pathlib.Path("/scratch/work/item94-rc1-pro6000/tier1_parity")
OUT.mkdir(parents=True, exist_ok=True)

BIN_BASE = "/scratch/cas/0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be/basalt"
BIN_RC1  = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"

MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")

EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8"

ENV = os.environ.copy()
ENV["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ENV["CUDA_VISIBLE_DEVICES"] = "0"

def wait_gpu_idle():
    for _ in range(120):
        out = sp.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")

def probe_cli_error(tag, bin_path, extra_args):
    cmd = [
        bin_path, "--serve", "--model", MODEL,
        "--max-context", "8448", "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE,
        "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--suffix-draft", "0", "--exp", EXP_FIXED,
    ] + extra_args
    p = sp.run(cmd, input="QUIT\n", text=True, capture_output=True, env=ENV, timeout=60)
    return {"tag": tag, "returncode": p.returncode, "stderr": p.stderr.strip()[-400:]}

def parse_engine_meta(log_text, wire_text):
    round_groups = re.findall(r"basalt batch: round groups:\s*(.+)", log_text)
    misses_matches = re.findall(r"misses?=(\d+)", log_text)
    cpu_miss_lines = [l for l in log_text.splitlines() if ("miss" in l.lower()) or ("cpu" in l.lower() and "expert" in l.lower())]
    draft_matches = re.findall(r"drafts accepted (\d+) of (\d+)", log_text)
    running_vals = [int(x) for x in re.findall(r"INFO running=(\d+)", wire_text)]
    bt_slots = [int(x) for x in re.findall(r"^BT (\d+) ", wire_text, re.M)]
    slot_switches = sum(1 for a, b in zip(bt_slots, bt_slots[1:]) if a != b)
    free_vram = re.findall(r"(\d+) MiB of VRAM free with everything loaded", log_text)
    prefilled = re.findall(r"pre-filled (\d+) of (\d+) slots", log_text)
    return {
        "round_groups": round_groups,
        "drafts_accepted_total": sum(int(a) for a, _ in draft_matches),
        "drafts_proposed_total": sum(int(b) for _, b in draft_matches),
        "max_running_observed": max(running_vals) if running_vals else 0,
        "bt_slot_switches": slot_switches,
        "free_vram_mib_loaded": int(free_vram[0]) if free_vram else None,
        "expert_prefilled": list(prefilled[0]) if prefilled else None,
        "misses_values": [int(x) for x in misses_matches],
        "cpu_miss_sample_lines": cpu_miss_lines[:5],
    }

def run_cell(tag, bin_path, extra_args, kind, max_context=8448, gen_tokens=128):
    cell_dir = OUT / f"{tag}-{kind}"
    rows_path = cell_dir / "rows.json"
    meta_path = cell_dir / "meta.json"
    if rows_path.exists() and meta_path.exists():
        print(f"  [cached] {tag}-{kind}", flush=True)
        return json.loads(rows_path.read_text()), json.loads(meta_path.read_text())
    wait_gpu_idle()
    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        bin_path, "--serve", "--model", MODEL,
        "--max-context", str(max_context),
        "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE,
        "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--suffix-draft", "0",
        "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--max-running", "4" if kind == "batch" else "1",
        "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
        "--decode-timing", "--deterministic-parity",
        "--exp", EXP_FIXED,
    ] + extra_args
    (cell_dir / "cmd.json").write_text(json.dumps(cmd, indent=2))
    t0 = time.time()
    proc = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=(cell_dir / "engine.log").open("w"), bufsize=1, text=True, env=ENV)
    wire = (cell_dir / "wire.log").open("w", buffering=1)
    def rline():
        s = proc.stdout.readline()
        if not s:
            err = (cell_dir / "engine.log").read_text()[-1500:]
            raise RuntimeError(f"engine exit {proc.poll()} in {tag}-{kind}:\n{err}")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"{tag}-{kind}: {s.strip()}")
        return s.strip().split()
    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()
    try:
        while rline()[:1] != ["READY"]:
            pass
        rows = {}
        if kind == "solo_zeroslot":
            seq = ["conv", "struct", "prose", "code", "conv", "struct", "prose", "code"]
            for idx, name in enumerate(seq):
                ids_txt = (FIXTURES / f"{name}.ids").read_text().strip()
                send(f"GEN {gen_tokens} temperature=0 seed=42 {ids_txt}")
                ids = []
                while True:
                    t = rline()
                    if t[:1] == ["T"]:
                        ids += list(map(int, t[1:]))
                    if t[:1] == ["DONE"]:
                        assert len(ids) == int(t[1]) and ids, t
                        rows[f"{idx}_{name}"] = {"ids": ids, "done": t}
                        break
        elif kind == "batch":
            names = ["conv", "struct", "prose", "code"]
            for i, name in enumerate(names):
                ids_txt = (FIXTURES / f"{name}.ids").read_text().strip()
                hold = " more=1" if i < 3 else ""
                send(f"BGEN {i} {gen_tokens} temperature=0 seed=42{hold} {ids_txt}")
            rows = {n: {"ids": []} for n in names}
            finished = set()
            first = []
            while len(finished) < 4:
                t = rline()
                if t[:1] == ["T"]:
                    first.extend(map(int, t[1:]))
                if t[:1] == ["BADM"]:
                    rows[names[int(t[1])]]["ids"].extend(first)
                    first = []
                if t[:1] == ["BT"]:
                    rows[names[int(t[1])]]["ids"] += list(map(int, t[2:]))
                if t[:1] == ["BDONE"]:
                    idx = int(t[1])
                    finished.add(idx)
                    rows[names[idx]]["done"] = t
                    assert len(rows[names[idx]]["ids"]) == int(t[2]) and int(t[2]) > 0, t
        elif kind == "qsa32k":
            for name in ["32768-prose", "32768-code"]:
                ids_txt = (FIXTURES / f"{name}.ids").read_text().strip()
                send(f"GEN {gen_tokens} temperature=0 seed=42 {ids_txt}")
                ids = []
                while True:
                    t = rline()
                    if t[:1] == ["T"]:
                        ids += list(map(int, t[1:]))
                    if t[:1] == ["DONE"]:
                        assert len(ids) == int(t[1]) and ids, t
                        rows[name] = {"ids": ids, "done": t}
                        break
        send("QUIT")
        try:
            proc.wait(timeout=15)
        except sp.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        wire.close()
        wait_gpu_idle()
    log_txt = (cell_dir / "engine.log").read_text()
    wire_txt = (cell_dir / "wire.log").read_text()
    meta = parse_engine_meta(log_txt, wire_txt)
    meta["wall_s"] = round(time.time() - t0, 2)
    rows_path.write_text(json.dumps(rows))
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"  [done] {tag}-{kind} in {meta['wall_s']}s | drafts={meta['drafts_accepted_total']}/{meta['drafts_proposed_total']} | groups={meta['round_groups']} | bt_sw={meta['bt_slot_switches']}", flush=True)
    return rows, meta

def cmp_dict(ref, cand, keys):
    total = matched = 0
    details = {}
    for k in keys:
        r, c = ref[k]["ids"], cand[k]["ids"]
        n = min(len(r), len(c))
        fd = next((i for i in range(n) if r[i] != c[i]), None)
        m = n if fd is None else fd
        total += len(r)
        matched += m
        details[k] = {"matched_prefix": m, "total": len(r), "first_diff": fd}
    return {"matched": matched, "total": total, "exact": matched == total, "details": details}

def main():
    summary = {
        "exp_fixed": EXP_FIXED,
        "rc1_commit": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        "base_commit": "1a4c7f073aabe5f684a9faf156c2b479f0999675",
        "cli_probes": {
            "rc1_drafter_dflash2_no_ext": probe_cli_error("rc1_drafter_dflash2_no_ext", BIN_RC1, ["--drafter", "dflash2"]),
            "rc1_drafter_dflash2_nvfp4_no_ext": probe_cli_error("rc1_drafter_dflash2_nvfp4_no_ext", BIN_RC1, ["--drafter", "dflash2-nvfp4"]),
        },
        "meta": {},
        "checks": {},
    }

    solo_keys = ["0_conv", "1_struct", "2_prose", "3_code", "4_conv", "5_struct", "6_prose", "7_code"]
    batch_keys = ["conv", "struct", "prose", "code"]

    # 1. Cold A/A self-check on RC1 spec 0 (solo_zeroslot + batch)
    print("=== 1. Cold A/A self-check on RC1 spec-0 ===", flush=True)
    rc1_s0_aa1_solo, m1 = run_cell("rc1_s0_aa1", BIN_RC1, ["--spec", "0"], "solo_zeroslot")
    rc1_s0_aa2_solo, m2 = run_cell("rc1_s0_aa2", BIN_RC1, ["--spec", "0"], "solo_zeroslot")
    rc1_s0_aa1_batch, m3 = run_cell("rc1_s0_aa1", BIN_RC1, ["--spec", "0"], "batch")
    rc1_s0_aa2_batch, m4 = run_cell("rc1_s0_aa2", BIN_RC1, ["--spec", "0"], "batch")
    summary["meta"]["rc1_s0_aa1_solo"] = m1
    summary["meta"]["rc1_s0_aa2_solo"] = m2
    summary["meta"]["rc1_s0_aa1_batch"] = m3
    summary["meta"]["rc1_s0_aa2_batch"] = m4

    aa_solo_cmp = cmp_dict(rc1_s0_aa1_solo, rc1_s0_aa2_solo, solo_keys)
    aa_batch_cmp = cmp_dict(rc1_s0_aa1_batch, rc1_s0_aa2_batch, batch_keys)
    aa_hist_match = (len(m3["round_groups"]) > 0 and m3["round_groups"] == m4["round_groups"])
    aa_overlap = (m3["bt_slot_switches"] > 0 and m4["bt_slot_switches"] > 0)
    summary["checks"]["cold_aa_rc1_solo"] = aa_solo_cmp
    summary["checks"]["cold_aa_rc1_batch"] = aa_batch_cmp
    summary["checks"]["cold_aa_rc1_batch_hist_match"] = aa_hist_match
    summary["checks"]["cold_aa_rc1_batch_overlap"] = aa_overlap
    print(f"COLD A/A RC1: solo={aa_solo_cmp['matched']}/{aa_solo_cmp['total']} batch={aa_batch_cmp['matched']}/{aa_batch_cmp['total']} hist_match={aa_hist_match} overlap={aa_overlap}", flush=True)
    if not (aa_solo_cmp["exact"] and aa_batch_cmp["exact"] and aa_hist_match and aa_overlap):
        (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
        print("FAIL FAST: Cold A/A self-check failed!", flush=True)
        sys.exit(1)

    # 2. Baseline 1a4c7f07 (solo_zeroslot) + RC1 drafter modes (solo_zeroslot & batch)
    print("=== 2. Cross-check RC1 vs Baseline 1a4c7f07 + Drafter modes ===", flush=True)
    configs = [
        ("base_1a4c_s0", BIN_BASE, ["--spec", "0"], True, False),
        ("base_1a4c_df2_ext", BIN_BASE, ["--spec", "8", "--dflash2", DFLASH2], True, False),
        ("rc1_mtp", BIN_RC1, ["--spec", "8", "--drafter", "mtp"], True, True),
        ("rc1_drafter_df2_ext", BIN_RC1, ["--spec", "8", "--drafter", "dflash2", "--dflash2", DFLASH2], True, True),
        ("rc1_df2_ext", BIN_RC1, ["--spec", "8", "--dflash2", DFLASH2], True, True),
    ]
    res = {"rc1_s0_aa1": {"solo": rc1_s0_aa1_solo, "batch": rc1_s0_aa1_batch}}
    for tag, bpath, args, do_solo, do_batch in configs:
        res[tag] = {}
        if do_solo:
            rows, meta = run_cell(tag, bpath, args, "solo_zeroslot")
            res[tag]["solo"] = rows
            summary["meta"][f"{tag}_solo"] = meta
        if do_batch:
            rows, meta = run_cell(tag, bpath, args, "batch")
            res[tag]["batch"] = rows
            summary["meta"][f"{tag}_batch"] = meta

    ref_base_solo = res["base_1a4c_s0"]["solo"]
    ref_rc1_solo = rc1_s0_aa1_solo
    ref_rc1_batch = rc1_s0_aa1_batch
    ref_rc1_solo_as_batch = {
        "conv": ref_rc1_solo["0_conv"],
        "struct": ref_rc1_solo["1_struct"],
        "prose": ref_rc1_solo["2_prose"],
        "code": ref_rc1_solo["3_code"],
    }

    all_ok = True
    for tag in ["rc1_s0_aa1", "base_1a4c_df2_ext", "rc1_mtp", "rc1_drafter_df2_ext", "rc1_df2_ext"]:
        scmp = cmp_dict(ref_base_solo, res[tag]["solo"], solo_keys)
        rep_ref = {f"{i}_{n}": res[tag]["solo"][f"{i}_{n}"] for i, n in enumerate(["conv", "struct", "prose", "code"])}
        rep_cand = {f"{i}_{n}": res[tag]["solo"][f"{i+4}_{n}"] for i, n in enumerate(["conv", "struct", "prose", "code"])}
        rcmp = cmp_dict(rep_ref, rep_cand, ["0_conv", "1_struct", "2_prose", "3_code"])
        summary["checks"][f"{tag}_solo_vs_base_s0"] = scmp
        summary["checks"][f"{tag}_zeroslot_repeat"] = rcmp
        if not (scmp["exact"] and rcmp["exact"]):
            all_ok = False
        if tag != "rc1_s0_aa1":
            drafts = summary["meta"][f"{tag}_solo"]["drafts_proposed_total"]
            if drafts <= 0:
                all_ok = False
            print(f"SOLO {tag}: vs_base_s0={scmp['matched']}/{scmp['total']} zeroslot_rep={rcmp['matched']}/{rcmp['total']} drafts={drafts}", flush=True)
        else:
            print(f"SOLO {tag}: vs_base_s0={scmp['matched']}/{scmp['total']} zeroslot_rep={rcmp['matched']}/{rcmp['total']}", flush=True)

    for tag in ["rc1_s0_aa1", "rc1_mtp", "rc1_drafter_df2_ext", "rc1_df2_ext"]:
        bcmp_vs_solo = cmp_dict(ref_rc1_solo_as_batch, res[tag]["batch"], batch_keys)
        bcmp_vs_batch = cmp_dict(ref_rc1_batch, res[tag]["batch"], batch_keys)
        meta = summary["meta"][f"{tag}_batch"]
        has_hist = len(meta["round_groups"]) > 0
        has_overlap = meta["bt_slot_switches"] > 0
        drafts = meta["drafts_proposed_total"]
        summary["checks"][f"{tag}_batch_vs_rc1_solo_s0"] = bcmp_vs_solo
        summary["checks"][f"{tag}_batch_vs_rc1_batch_s0"] = bcmp_vs_batch
        if not (bcmp_vs_solo["exact"] and bcmp_vs_batch["exact"] and has_hist and has_overlap):
            all_ok = False
        if tag != "rc1_s0_aa1" and drafts <= 0:
            all_ok = False
        print(f"BATCH {tag}: vs_solo_s0={bcmp_vs_solo['matched']}/{bcmp_vs_solo['total']} hist={meta['round_groups']} bt_sw={meta['bt_slot_switches']} drafts={drafts}", flush=True)

    # 3. Calibrated 32K int8 QSA fixture parity
    print("=== 3. Calibrated 32K int8 QSA fixture parity ===", flush=True)
    qsa_keys = ["32768-prose", "32768-code"]
    q_base_s0, qm1 = run_cell("base_1a4c_s0", BIN_BASE, ["--spec", "0"], "qsa32k", max_context=36864, gen_tokens=64)
    q_rc1_s0, qm2  = run_cell("rc1_s0", BIN_RC1, ["--spec", "0"], "qsa32k", max_context=36864, gen_tokens=64)
    q_rc1_df2, qm3 = run_cell("rc1_df2_ext", BIN_RC1, ["--spec", "8", "--dflash2", DFLASH2], "qsa32k", max_context=36864, gen_tokens=64)
    summary["meta"]["qsa32k_base_s0"] = qm1
    summary["meta"]["qsa32k_rc1_s0"] = qm2
    summary["meta"]["qsa32k_rc1_df2"] = qm3

    qcmp_s0 = cmp_dict(q_base_s0, q_rc1_s0, qsa_keys)
    qcmp_df2 = cmp_dict(q_base_s0, q_rc1_df2, qsa_keys)
    summary["checks"]["qsa32k_rc1_s0_vs_base"] = qcmp_s0
    summary["checks"]["qsa32k_rc1_df2_vs_base"] = qcmp_df2
    print(f"QSA 32K: rc1_s0={qcmp_s0['matched']}/{qcmp_s0['total']} rc1_df2={qcmp_df2['matched']}/{qcmp_df2['total']} drafts={qm3['drafts_proposed_total']}", flush=True)
    if not (qcmp_s0["exact"] and qcmp_df2["exact"] and qm3["drafts_proposed_total"] > 0):
        all_ok = False

    summary["all_passed"] = all_ok
    (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
    if not all_ok:
        print("TIER-1 PARITY FAILED", flush=True)
        sys.exit(1)
    print("TIER-1 PARITY PASSED 100% EXACT!", flush=True)

if __name__ == "__main__":
    main()
