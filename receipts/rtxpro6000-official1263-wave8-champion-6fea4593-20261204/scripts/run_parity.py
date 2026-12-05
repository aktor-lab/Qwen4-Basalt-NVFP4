#!/usr/bin/env python3
"""Item #70 Step 2: Exact greedy token-ID parity on RTX PRO 6000 Blackwell (RTX PRO 6000 box).
Compares candidate 6fea459319 vs baseline 6bd4e41480 on official #1263 pack with:
  - --deterministic-parity --kv int8 --prompt-cache 0
  - --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0
  - static expert tiers (--expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0)
  - --spec 0, explicit --dflash2 <path>, --drafter dflash2 --dflash2 <path>, --drafter mtp
  - consecutive position-zero requests (conv/struct/prose x2 = 6 requests) on reused solo slot (zero_slot)
  - c=4 BGEN batch parity (conv/struct/prose/code)
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json, os, pathlib, subprocess as sp, sys, time

OUT = pathlib.Path("/scratch/work/item70-wave8-champion-pro6000/parity")
OUT.mkdir(parents=True, exist_ok=True)

BIN_BASE = "/scratch/work/optbot52/reference-portable/basalt"
BIN_CAND = "/scratch/cas/13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05/basalt"

MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/item65-wave8-pro6000/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")

EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0"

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

def probe_embedded_dflash2(tag, bin_path):
    """Verify --drafter dflash2 without --dflash2 returns expected error on official #1263 pack (no embedded dflash2)."""
    cmd = [
        bin_path, "--serve", "--model", MODEL,
        "--max-context", "8448", "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE,
        "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--drafter", "dflash2", "--exp", EXP_FIXED,
    ]
    p = sp.run(cmd, input="QUIT\n", text=True, capture_output=True, env=ENV, timeout=60)
    return {"tag": tag, "returncode": p.returncode, "stderr": p.stderr.strip()[-500:]}

def run_cell(tag, bin_path, extra_args, kind, det_parity=True):
    cell_dir = OUT / f"{tag}-{kind}"
    rows_path = cell_dir / "rows.json"
    if rows_path.exists():
        print(f"  [cached] {tag}-{kind}", flush=True)
        return json.loads(rows_path.read_text())
    wait_gpu_idle()
    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        bin_path, "--serve", "--model", MODEL,
        "--max-context", "8448",
        "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE,
        "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prompt-cache", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--max-running", "8" if kind == "batch" else "1",
        "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
        "--exp", EXP_FIXED,
    ]
    if det_parity:
        cmd.append("--deterministic-parity")
    cmd += extra_args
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
            # 6 consecutive position-zero GEN requests on reused solo slot: conv, struct, prose x2
            seq = ["conv", "struct", "prose", "conv", "struct", "prose"]
            for idx, name in enumerate(seq):
                ids_txt = (FIXTURES / f"{name}.ids").read_text().strip()
                send(f"GEN 128 temperature=0 seed=42 {ids_txt}")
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
                send(f"BGEN {i} 128 temperature=0 seed=42{hold} {ids_txt}")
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
        rows_path.write_text(json.dumps(rows))
        print(f"  [done] {tag}-{kind} in {time.time()-t0:.1f}s", flush=True)
        return rows
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except sp.TimeoutExpired:
            proc.kill()
            proc.wait()
        wire.close()
        wait_gpu_idle()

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
        "embedded_dflash2_probe": {
            "base_6bd4": probe_embedded_dflash2("base_6bd4", BIN_BASE),
            "cand_6fea": probe_embedded_dflash2("cand_6fea", BIN_CAND),
        },
        "solo_zeroslot_vs_base_s0": {},
        "solo_zeroslot_repeat_3_5_vs_0_2": {},
        "batch_vs_base_s0": {},
    }
    configs = [
        ("base_6bd4_s0", BIN_BASE, ["--spec", "0"]),
        ("base_6bd4_df2_ext", BIN_BASE, ["--spec", "8", "--dflash2", DFLASH2]),
        ("cand_6fea_s0", BIN_CAND, ["--spec", "0"]),
        ("cand_6fea_df2_ext", BIN_CAND, ["--spec", "8", "--dflash2", DFLASH2]),
        ("cand_6fea_drafter_df2_ext", BIN_CAND, ["--spec", "8", "--drafter", "dflash2", "--dflash2", DFLASH2]),
        ("cand_6fea_mtp", BIN_CAND, ["--spec", "8", "--drafter", "mtp"]),
    ]
    res = {}
    for tag, bpath, args in configs:
        print(f"=== Running {tag} ===", flush=True)
        res[tag] = {
            "solo": run_cell(tag, bpath, args, "solo_zeroslot", det_parity=True),
            "batch": run_cell(tag, bpath, args, "batch", det_parity=False),
        }

    ref_solo = res["base_6bd4_s0"]["solo"]
    ref_batch = res["base_6bd4_s0"]["batch"]
    solo_keys = ["0_conv", "1_struct", "2_prose", "3_conv", "4_struct", "5_prose"]
    batch_keys = ["conv", "struct", "prose", "code"]

    all_exact = True
    for tag, _, _ in configs:
        # Check zero_slot repeat [3..5] vs [0..2]
        rep_ref = {f"{i}_{n}": res[tag]["solo"][f"{i}_{n}"] for i, n in enumerate(["conv", "struct", "prose"])}
        rep_cand = {f"{i}_{n}": res[tag]["solo"][f"{i+3}_{n}"] for i, n in enumerate(["conv", "struct", "prose"])}
        rep_cmp = cmp_dict(rep_ref, rep_cand, ["0_conv", "1_struct", "2_prose"])
        summary["solo_zeroslot_repeat_3_5_vs_0_2"][tag] = rep_cmp
        if not rep_cmp["exact"]:
            all_exact = False
        if tag == "base_6bd4_s0":
            continue
        scmp = cmp_dict(ref_solo, res[tag]["solo"], solo_keys)
        bcmp = cmp_dict(ref_batch, res[tag]["batch"], batch_keys)
        summary["solo_zeroslot_vs_base_s0"][tag] = scmp
        summary["batch_vs_base_s0"][tag] = bcmp
        print(f"PARITY {tag}: solo+zeroslot={scmp['matched']}/{scmp['total']} (rep={rep_cmp['matched']}/{rep_cmp['total']}), batch={bcmp['matched']}/{bcmp['total']}", flush=True)
        if not (scmp["exact"] and bcmp["exact"]):
            all_exact = False

    summary["all_exact"] = all_exact
    (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2))
    if not all_exact:
        print("PARITY FAILURE DETECTED", flush=True)
        sys.exit(1)
    print("ALL PARITY CHECKS PASSED 100% EXACT", flush=True)

if __name__ == "__main__":
    main()
