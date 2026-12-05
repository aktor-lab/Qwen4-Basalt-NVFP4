#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #292 (card 003-optbot201-cr1-smalln-gemv-gates-160sm-screen) on system-a (RTX 5090 32 GB, 170 SMs, sm_120a):
exact greedy token-ID parity of CR-1 59d80849 per-lever arms vs A_base on the same binary, spec_0 and spec_8 DFlash2.
Zero builds on system-a: pre-built CAS binaries (omarchy-itxed CCD1, nvidia/cuda:13.0.2-devel-ubuntu24.04).
  A   = cand 59d80849 + EXP + dense_tc_one_splitk=0,gates_wide_grid=0   (reference)
  B1  = cand + dense_tc_one_splitk=1   B2 = cand + gates_wide_grid=1   B12 = both
  P   = parent e9cbba9f + EXP (control: candidate default-off == parent)
Adapted from the Item #282 driver (raw --serve GEN/BGEN protocol, --deterministic-parity). No sudo, stock clocks.
"""
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ITEM292_ROOT", "/home/lasse/qwen4-work/item292-cr1-160sm-59d80849"))
W = Path("/home/lasse/qwen4-work")
LOCK = W / "wave3/gpu.lock"
MODEL = "/home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = str(W / "qwen4exp-40x256.prof")
DF2_DIR = "/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2"
BINS = json.loads((ROOT / "bins.json").read_text())        # {"parent": path, "cand": path}
BASE_EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"   # Item #247 production exp
LEVERS = {
    "A": "dense_tc_one_splitk=0,gates_wide_grid=0",
    "B1": "dense_tc_one_splitk=1,gates_wide_grid=0",
    "B2": "dense_tc_one_splitk=0,gates_wide_grid=1",
    "B12": "dense_tc_one_splitk=1,gates_wide_grid=1",
}
ARMS = {k: (BINS["cand"], BASE_EXP + "," + v) for k, v in LEVERS.items()}
ARMS["P"] = (BINS["parent"], BASE_EXP)
REF = "A"
CANDS = ["B1", "B2", "B12", "P"]
CTRL_EXP = BASE_EXP
DELTAS = LEVERS

N_TOK = 128
CTX = 8192
SOLO_FIXTURES = [0, 1, 2, 3, 4]                    # 5 x 8K solo c=1 rounds
BATCH_WIDTHS = [4, 8, 4, 8]                        # c=4/c=8, repeated to exercise slot reuse
COMMON = [
    "--kv", "int8", "--ple-io", "direct", "--prompt-cache", "0", "--adapt-swaps", "0",
    "--suffix-draft", "0", "--expert-cache", "10240", "--expert-profile", PROFILE,
    "--resident-experts", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--pool-workers", "4",
    "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
    "--deterministic-parity",
]


def load_fixtures():
    d = ROOT / "fixtures"
    return [p.read_text().strip() for p in sorted(d.glob("f*.ids"))]


FIX = load_fixtures()


def run_solo_session(tag, arm, mode_flags):
    binary, exp_str = ARMS[arm]
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True, file=sys.stderr)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary, "--serve", "--model", MODEL,
        "--max-context", str(CTX + N_TOK + 384), "--max-running", "1",
    ] + COMMON + ["--exp", exp_str] + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        busy = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if busy:
            raise RuntimeError(f"GPU busy: {busy}")
        err_f = (out / "engine.log").open("w")
        wire_f = (out / "wire.log").open("w", buffering=1)
        mon = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free,power.draw,power.limit",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=(out / "board.csv").open("w"),
        )
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)

        def readline():
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                raise RuntimeError(f"engine exited rc={rc}: {(out / 'engine.log').read_text()[-1500:]}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith("ERR"):
                raise RuntimeError(f"engine error: {s.strip()}")
            return s.strip().split()

        try:
            while readline()[:1] != ["READY"]:
                pass
            for idx, fx in enumerate(SOLO_FIXTURES):
                t_req = time.monotonic()
                proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {FIX[fx]}\n")
                proc.stdin.flush()
                ids = []
                done = None
                while True:
                    t = readline()
                    if t[:1] == ["T"]:
                        ids.extend(map(int, t[1:]))
                    elif t[:1] == ["DONE"]:
                        done = t
                        break
                el = round(time.monotonic() - t_req, 3)
                rows.append({
                    "key": f"solo_{idx:02d}_f{fx:02d}",
                    "round": f"solo_{idx:02d}",
                    "width": 1,
                    "slot": 0,
                    "fixture": fx,
                    "elapsed_s": el,
                    "done": done,
                    "ids": ids,
                    "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
                })
                print(f"  {tag} solo_{idx:02d}_f{fx:02d} n={len(ids)} {el}s done={' '.join(done[:10])}", flush=True, file=sys.stderr)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            mon.terminate()
            mon.wait()
            err_f.close()
            wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def run_batch_session(tag, arm, mode_flags, widths):
    binary, exp_str = ARMS[arm]
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True, file=sys.stderr)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary, "--serve", "--model", MODEL,
        "--max-context", str(CTX + N_TOK + 384), "--max-running", str(max(2, max(widths))),
    ] + COMMON + ["--exp", exp_str] + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        busy = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        if busy:
            raise RuntimeError(f"GPU busy: {busy}")
        err_f = (out / "engine.log").open("w")
        wire_f = (out / "wire.log").open("w", buffering=1)
        mon = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free,power.draw,power.limit",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=(out / "board.csv").open("w"),
        )
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)

        def readline():
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                raise RuntimeError(f"engine exited rc={rc}: {(out / 'engine.log').read_text()[-1500:]}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith("ERR"):
                raise RuntimeError(f"engine error: {s.strip()}")
            return s.strip().split()

        try:
            while readline()[:1] != ["READY"]:
                pass
            for ri, w in enumerate(widths):
                rname = f"r{ri}w{w}"
                plan = [(s, s) for s in range(w)]
                t_req = time.monotonic()
                fix_of = dict(plan)
                for k, (slot, fx) in enumerate(plan):
                    hold = " more=1" if k < len(plan) - 1 else ""
                    proc.stdin.write(f"BGEN {slot} {N_TOK} temperature=0 seed=42{hold} {FIX[fx]}\n")
                proc.stdin.flush()
                b = {s: {"ids": [], "adm": None, "done": None} for s, _ in plan}
                pending = []
                finished = set()
                events = []
                waits = []
                requeue = []
                while len(finished) < len(plan):
                    t = readline()
                    if t[:1] == ["T"]:
                        pending.extend(map(int, t[1:]))
                    elif t[:1] == ["BADM"]:
                        s = int(t[1])
                        b[s]["ids"].extend(pending)
                        pending = []
                        b[s]["adm"] = t
                        events.append(("adm", s))
                    elif t[:1] == ["BWAIT"]:
                        s = int(t[1])
                        waits.append(s)
                        requeue.append(s)
                        pending = []
                    elif t[:1] == ["BT"]:
                        b[int(t[1])]["ids"].extend(map(int, t[2:]))
                    elif t[:1] == ["BDONE"]:
                        s = int(t[1])
                        finished.add(s)
                        b[s]["done"] = t
                        events.append(("done", s))
                        if requeue:
                            r = requeue.pop(0)
                            proc.stdin.write(f"BGEN {r} {N_TOK} temperature=0 seed=42 {FIX[fix_of[r]]}\n")
                            proc.stdin.flush()
                first_done = next(k for k, e in enumerate(events) if e[0] == "done")
                adm_before = {e[1] for e in events[:first_done] if e[0] == "adm"}
                el = round(time.monotonic() - t_req, 3)
                for slot, fx in plan:
                    ids = b[slot]["ids"]
                    rows.append({
                        "key": f"{rname}_s{slot}",
                        "round": rname,
                        "width": w,
                        "slot": slot,
                        "fixture": fx,
                        "elapsed_s": el,
                        "adm": b[slot]["adm"],
                        "done": b[slot]["done"],
                        "ids": ids,
                        "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
                    })
                rows.append({
                    "key": f"{rname}_meta",
                    "meta": {
                        "round": rname, "width": w, "admitted_before_first_done": len(adm_before),
                        "bwait": waits, "overlap_full": len(adm_before) == w, "elapsed_s": el,
                    },
                })
                print(f"  {tag} {rname} overlap={len(adm_before)}/{w} bwait={len(waits)} n={sorted({len(b[s]['ids']) for s in b})} {el}s", flush=True, file=sys.stderr)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            mon.terminate()
            mon.wait()
            err_f.close()
            wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def data(rows):
    return [r for r in rows if "meta" not in r]


def metas(rows):
    return [r["meta"] for r in rows if "meta" in r]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return [i, x, y]
    return None if len(a) == len(b) else [min(len(a), len(b)), len(a), len(b)]


def parse_drafts(rows, width_filter=None):
    acc = off = 0
    raw = []
    for r in data(rows):
        if width_filter is not None and r["width"] != width_filter:
            continue
        d = r.get("done") or []
        raw.append(d)
        if d and d[0] in ("DONE", "BDONE") and len(d) > 7:
            try:
                acc += int(d[6])
                off += int(d[7])
            except ValueError:
                pass
    rate = round(100.0 * acc / off, 3) if off > 0 else None
    return {"accepted": acc, "offered": off, "accept_pct": rate, "sample_done": raw[0] if raw else None}


def parse_engine_info(tag):
    log = (ROOT / "parity" / tag / "engine.log").read_text()
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", log)]
    cpu = [float(n) for n in re.findall(r"([0-9.]+) CPU experts", log)]
    ple_lines = [l.strip() for l in log.splitlines() if re.search(r"\bPLE\b|PleReader|ple-io|ple_io", l)]
    vrams = []
    bp = ROOT / "parity" / tag / "board.csv"
    if bp.exists():
        for line in bp.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    vrams.append(float(parts[1]))
                except ValueError:
                    pass
    return {
        "min_slots": min(cache) if cache else None,
        "max_slots": max(cache) if cache else None,
        "max_cpu_experts": max(cpu, default=0.0),
        "full_10240": (min(cache) == 10240) if cache else False,
        "ple_ram_staged": any("staged in anonymous RAM" in l for l in ple_lines),
        "ple_file_mapping_fallback": any("falling back to file mapping" in l for l in ple_lines),
        "ple_lock_incomplete": any("lock incomplete" in l for l in ple_lines),
        "ple_log": ple_lines[:20],
        "peak_vram_mib": round(max(vrams), 1) if vrams else None,
    }


def summarize_pair(base_rows, cand_rows):
    bm = {r["key"]: r for r in data(base_rows)}
    by_width = {}
    mismatches = []
    for rc in data(cand_rows):
        rb = bm[rc["key"]]
        d = first_diff(rc["ids"], rb["ids"])
        w = str(rc["width"])
        ent = by_width.setdefault(w, {"matched_tokens": 0, "total_tokens": 0, "rows": 0, "mismatches": 0})
        ent["rows"] += 1
        ent["total_tokens"] += len(rb["ids"])
        if d is None and len(rc["ids"]) == N_TOK:
            ent["matched_tokens"] += len(rc["ids"])
        else:
            ent["mismatches"] += 1
            mismatches.append({"key": rc["key"], "first_diff": d})
    return {"by_width": by_width, "mismatches": mismatches, "passed": len(mismatches) == 0}


def main():
    mode = sys.argv[1]
    sp = ROOT / "parity"
    sp.mkdir(parents=True, exist_ok=True)
    if mode == "spec0":
        flags, sfx = ["--spec", "0"], "spec0"
    elif mode == "spec8":
        flags, sfx = ["--spec", "8", "--dflash2", DF2_DIR], "df2"
    else:
        raise ValueError(f"Unknown mode: {mode}")
    solo = {a: run_solo_session(f"{a}-solo-{sfx}", a, flags) for a in ARMS}
    batch = {a: run_batch_session(f"{a}-batch-{sfx}", a, flags, BATCH_WIDTHS) for a in ARMS}
    info = {f"{a}-{k}-{sfx}": parse_engine_info(f"{a}-{k}-{sfx}") for a in ARMS for k in ("solo", "batch")}
    cmp = {}
    for a in CANDS:
        cmp[f"{a}_solo_vs_A_{sfx}"] = summarize_pair(solo[REF], solo[a])
        cmp[f"{a}_batch_vs_A_{sfx}"] = summarize_pair(batch[REF], batch[a])
    summary = {
        "mode": sfx,
        "oracle": f"A (cand 59d80849 + BASE_EXP + levers 0/0) --{sfx} (same mode)",
        "base_exp": BASE_EXP, "levers": LEVERS, "bins": BINS,
        "comparisons": cmp,
        "overlap": {a: metas(batch[a]) for a in ARMS},
        "engine_info": info,
        "passed": all(v["passed"] for v in cmp.values()),
    }
    if sfx == "df2":
        drafts = {}
        for a in ARMS:
            drafts[f"solo_{a}"] = parse_drafts(solo[a])
            for w in sorted(set(BATCH_WIDTHS)):
                drafts[f"w{w}_{a}"] = parse_drafts(batch[a], width_filter=w)
        for k, v in drafts.items():
            if v["offered"] == 0 and k.startswith("solo_"):
                raise RuntimeError(f"DFlash2 {k} offered 0 drafts")
        summary["drafts"] = drafts
        s0 = sp / "A-solo-spec0" / "rows.json"
        if s0.exists():
            summary["info_A_solo_df2_vs_A_solo_spec0"] = summarize_pair(json.loads(s0.read_text()), solo[REF])
    (sp / f"{mode}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    ref_all = [tok for r in data(solo[REF]) + data(batch[REF]) for tok in r["ids"]]
    for a in CANDS:
        cand = [tok for r in data(solo[a]) + data(batch[a]) for tok in r["ids"]]
        (sp / f"{a}_{mode}_parity.json").write_text(json.dumps({"token_ids": cand, "reference_token_ids": ref_all}) + "\n")
    print(json.dumps({"passed": summary["passed"],
                      "per_arm": {k: {"mismatches": len(v["mismatches"]),
                                      "matched": sum(e["matched_tokens"] for e in v["by_width"].values()),
                                      "total": sum(e["total_tokens"] for e in v["by_width"].values())} for k, v in cmp.items()}}))


if __name__ == "__main__":
    main()
