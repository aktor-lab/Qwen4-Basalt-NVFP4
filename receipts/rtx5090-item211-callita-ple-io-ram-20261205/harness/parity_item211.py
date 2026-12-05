#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #211 (P1 #198) exact greedy parity on system-a (RTX 5090 32 GB, 170 SMs, sm_120a).
Untouched RC1 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc, CAS binary sha256 72cc3331...0c4a (zero builds).
Arms (identical binary): A_direct (--ple-io direct, oracle), B_ram (--ple-io ram),
C_ram_cap8_busy8 (--ple-io ram + df2_c4_cap=8,df2_busy_slots=8).
spec=0 and spec=8 (c=1 solo, c=4 and c=8 batched, 8K prompts, 128 greedy tokens).
Zero-compile lever audited from CallitaCrushes/blackwell-builder-lab (MIT). NO sudo / prlimit.
"""
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/lasse/qwen4-work/item211-callita-ple-io-ram")
W = Path("/home/lasse/qwen4-work")
LOCK = W / "wave3/gpu.lock"
MODEL = "/home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = str(W / "qwen4exp-40x256.prof")
DF2_DIR = "/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2"
BIN = str(ROOT / "bins/basalt-4e74c440")
BASE_EXP = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
ARMS = {
    "A": ("direct", BASE_EXP),
    "B": ("ram", BASE_EXP),
    "C": ("ram", f"{BASE_EXP},df2_c4_cap=8,df2_busy_slots=8"),
}

N_TOK = 128
CTX = 8192
SOLO_FIXTURES = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]  # 2 rounds x 5 8K prompts = 1,280 tok
BATCH_WIDTHS = [4, 8]                            # (4 + 8) x 128 = 1,536 tok
COMMON = [
    "--kv", "int8", "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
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
    ple, exp_str = ARMS[arm]
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True, file=sys.stderr)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        BIN, "--serve", "--model", MODEL,
        "--max-context", str(CTX + N_TOK + 384), "--max-running", "1",
    ] + COMMON + ["--ple-io", ple, "--exp", exp_str] + mode_flags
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
    ple, exp_str = ARMS[arm]
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True, file=sys.stderr)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        BIN, "--serve", "--model", MODEL,
        "--max-context", str(CTX + N_TOK + 384), "--max-running", str(max(2, max(widths))),
    ] + COMMON + ["--ple-io", ple, "--exp", exp_str] + mode_flags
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
            for w in widths:
                rname = f"w{w}"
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


def check_ple(info, tag, arm):
    if ARMS[arm][0] == "ram":
        if not info["ple_ram_staged"] or info["ple_file_mapping_fallback"]:
            raise RuntimeError(f"{tag}: expected PLE table staged in anonymous RAM, got {info['ple_log']}")
    elif info["ple_ram_staged"]:
        raise RuntimeError(f"{tag}: --ple-io direct unexpectedly staged PLE in RAM")


def main():
    mode = sys.argv[1]
    sp = ROOT / "parity"
    sp.mkdir(parents=True, exist_ok=True)
    df2 = ["--spec", "8", "--dflash2", DF2_DIR]
    if mode == "spec0":
        solo = {a: run_solo_session(f"{a}-solo-spec0", a, ["--spec", "0"]) for a in ARMS}
        batch = {a: run_batch_session(f"{a}-batch-spec0", a, ["--spec", "0"], BATCH_WIDTHS) for a in ARMS}
        info = {}
        for a in ARMS:
            for kind in ("solo", "batch"):
                t = f"{a}-{kind}-spec0"
                info[t] = parse_engine_info(t)
                check_ple(info[t], t, a)
        cmp = {}
        for a in ("B", "C"):
            cmp[f"{a}_solo_vs_A_spec0"] = summarize_pair(solo["A"], solo[a])
            cmp[f"{a}_batch_vs_A_spec0"] = summarize_pair(batch["A"], batch[a])
        summary = {
            "mode": "spec0",
            "oracle": "A_direct --spec 0",
            "comparisons": cmp,
            "overlap": {a: metas(batch[a]) for a in ARMS},
            "engine_info": info,
            "passed": all(v["passed"] for v in cmp.values()),
        }
        (sp / "spec0-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        ref = [tok for a in ("B", "C") for r in data(solo["A"]) + data(batch["A"]) for tok in r["ids"]]
        cand = [tok for a in ("B", "C") for r in data(solo[a]) + data(batch[a]) for tok in r["ids"]]
        print(json.dumps({"token_ids": cand, "reference_token_ids": ref}))
    elif mode == "spec8":
        oracle = run_solo_session("A-solo-spec0", "A", ["--spec", "0"])
        solo = {a: run_solo_session(f"{a}-solo-df2", a, df2) for a in ARMS}
        batch = {a: run_batch_session(f"{a}-batch-df2", a, df2, BATCH_WIDTHS) for a in ARMS}
        info = {}
        for a in ARMS:
            for kind in ("solo", "batch"):
                t = f"{a}-{kind}-df2"
                info[t] = parse_engine_info(t)
                check_ple(info[t], t, a)
        cmp = {"A_solo_df2_vs_A_spec0_oracle": summarize_pair(oracle, solo["A"])}
        for a in ("B", "C"):
            cmp[f"{a}_solo_df2_vs_A_df2"] = summarize_pair(solo["A"], solo[a])
            cmp[f"{a}_solo_df2_vs_A_spec0_oracle"] = summarize_pair(oracle, solo[a])
            cmp[f"{a}_batch_df2_vs_A_df2"] = summarize_pair(batch["A"], batch[a])
        drafts = {}
        for a in ARMS:
            drafts[f"solo_{a}"] = parse_drafts(solo[a])
            for w in BATCH_WIDTHS:
                drafts[f"w{w}_{a}"] = parse_drafts(batch[a], width_filter=w)
        for k, v in drafts.items():
            if v["offered"] == 0:
                raise RuntimeError(f"DFlash2 {k} offered 0 drafts")
        summary = {
            "mode": "spec8_df2",
            "oracle": "A_direct --spec 0 (solo) / A_direct --spec 8 (batched)",
            "comparisons": cmp,
            "overlap": {a: metas(batch[a]) for a in ARMS},
            "drafts": drafts,
            "engine_info": info,
            "passed": all(v["passed"] for v in cmp.values()),
        }
        (sp / "spec8-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        ref = [tok for a in ("B", "C") for r in data(solo["A"]) + data(batch["A"]) for tok in r["ids"]]
        cand = [tok for a in ("B", "C") for r in data(solo[a]) + data(batch[a]) for tok in r["ids"]]
        if not cmp["A_solo_df2_vs_A_spec0_oracle"]["passed"] or not all(
                cmp[f"{a}_solo_df2_vs_A_spec0_oracle"]["passed"] for a in ("B", "C")):
            cand = cand + [-1]  # force gate failure on oracle mismatch
        print(json.dumps({"token_ids": cand, "reference_token_ids": ref}))
    else:
        raise ValueError(f"Unknown mode: {mode}")


if __name__ == "__main__":
    main()
