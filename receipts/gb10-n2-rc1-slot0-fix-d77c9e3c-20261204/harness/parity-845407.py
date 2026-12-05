#!/usr/bin/env python3
"""Item #154 (DGX Spark #2, sm_121a): Exact greedy parity + slot-0 deferred-commit admission parity.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Runs under memguard.sh (2.5 GiB soft / 4s hold / 1.0 GiB hard) for every GPU process:
  1. c=1 solo + zero-slot repeat (conv, struct, prose, conv, struct; 256 tokens each)
     for --spec 0 and --spec 8 --dflash2 on both RC1 4e74c440 and cand d77c9e3c4a.
  2. Slot-0 deferred-commit admission parity (8192-token fixture 0):
     - After-solo session (--max-running 8):
       Round 0: lone BGEN 0 (solo) -> leaves deferred solo commit on slot 0
       Round 1: c=8 BGEN 0..7 with fixture 0 in slot 0
       Round 2: c=8 BGEN 0..7 reversed with fixture 0 in slot 7
     - Cold control session (--max-running 8, NO prior solo BGEN 0):
       Round 0: c=8 BGEN 0..7 with fixture 0 in slot 0
     Proves whether slot 0 after solo matches clean cold c=8 slot 0 bit-for-bit on both
     --spec 0 and --spec 8 --dflash2.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SRC = HOME / "qwen4-work/wt-item154-d77c9e3c"
PROFILE = str(SRC / "data/profiles/qwen4exp-40x256.prof")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_STR = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
COMMON = [
    "--model", MODEL,
    "--max-context", "8848",
    "--kv", "int8",
    "--ple-io", "mapped",
    "--prompt-cache", "0",
    "--adapt-swaps", "0",
    "--peer-adapt-swaps", "0",
    "--suffix-draft", "0",
    "--expert-cache", "10240",
    "--expert-profile", PROFILE,
    "--eos-ids", "2147483647",
    "--deterministic-parity",
    "--exp", EXP_STR,
]


def load_ids(path: Path) -> list[str]:
    return [tok for tok in path.read_text(encoding="utf-8").replace(",", " ").split() if tok]


def first_diff(a: list[int], b: list[int]) -> dict | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"idx": i, "a": x, "b": y}
    if len(a) != len(b):
        return {"idx": min(len(a), len(b)), "len_a": len(a), "len_b": len(b)}
    return None


def start_memguard(pid: int, out_dir: Path) -> Path:
    pf = out_dir / "memguard.pid"
    subprocess.run(
        [MEMGUARD, "start", f"pid:{pid}", "2.5", str(out_dir / "memguard.log"), str(pf), "4", "1.0"],
        check=True,
    )
    return pf


def stop_memguard(pf: Path) -> None:
    subprocess.run([MEMGUARD, "stop", str(pf)], check=False)


def run_c1_session(tag: str, binary: str, mode_flags: list[str], prompts: dict[str, str], order: list[str], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "1", *COMMON, *mode_flags]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    err_f = (out / "engine.log").open("w", encoding="utf-8")
    wire_f = (out / "wire.log").open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True, bufsize=1, start_new_session=True)
    pf = start_memguard(proc.pid, out)
    rows = []
    t0 = time.monotonic()
    try:
        def readline() -> list[str]:
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                tail = (out / "engine.log").read_text(errors="replace")[-1500:]
                raise RuntimeError(f"{tag}: engine closed stdout rc={rc}: {tail}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{tag}: engine error: {s.strip()}")
            return s.strip().split()

        while readline()[:1] != ["READY"]:
            pass
        for idx, name in enumerate(order):
            ids_s = prompts[name]
            t_req = time.monotonic()
            proc.stdin.write(f"GEN {n_tok} temperature=0 seed=42 {ids_s}\n")
            proc.stdin.flush()
            toks: list[int] = []
            done = []
            while True:
                t = readline()
                if t[:1] == ["T"]:
                    toks.extend(map(int, t[1:]))
                elif t[:1] == ["DONE"]:
                    done = t
                    break
            rows.append({
                "idx": idx,
                "name": name,
                "n_tokens": len(toks),
                "elapsed_s": round(time.monotonic() - t_req, 3),
                "done": done,
                "ids": toks,
            })
            print(f"  [c1] {tag} #{idx} {name}: {len(toks)} tok in {rows[-1]['elapsed_s']}s", flush=True)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        stop_memguard(pf)
        err_f.close()
        wire_f.close()

    res = {"tag": tag, "elapsed_s": round(time.monotonic() - t0, 2), "rows": rows}
    (out / "rows.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_bgen_session(tag: str, binary: str, mode_flags: list[str], round_specs: list[tuple[str, list[tuple[int, str, str]]]], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "8", *COMMON, *mode_flags]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    err_f = (out / "engine.log").open("w", encoding="utf-8")
    wire_f = (out / "wire.log").open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True, bufsize=1, start_new_session=True)
    pf = start_memguard(proc.pid, out)
    rounds = {}
    t0 = time.monotonic()
    try:
        def readline() -> list[str]:
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                tail = (out / "engine.log").read_text(errors="replace")[-1500:]
                raise RuntimeError(f"{tag}: engine closed stdout rc={rc}: {tail}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{tag}: engine error: {s.strip()}")
            return s.strip().split()

        while readline()[:1] != ["READY"]:
            pass

        for rname, batch in round_specs:
            t_req = time.monotonic()
            for k, (slot, name, ids_s) in enumerate(batch):
                hold = " more=1" if k < len(batch) - 1 else ""
                proc.stdin.write(f"BGEN {slot} {n_tok} temperature=0 seed=42{hold} {ids_s}\n")
            proc.stdin.flush()
            slots = {slot: {"name": name, "ids": [], "adm": None, "done": None} for slot, name, _ in batch}
            pending: list[int] = []
            finished: set[int] = set()
            events = []
            while len(finished) < len(batch):
                t = readline()
                if t[:1] == ["T"]:
                    pending.extend(map(int, t[1:]))
                elif t[:1] == ["BADM"]:
                    s_id = int(t[1])
                    slots[s_id]["ids"].extend(pending)
                    pending = []
                    slots[s_id]["adm"] = t
                    events.append(("adm", s_id))
                elif t[:1] == ["BT"]:
                    slots[int(t[1])]["ids"].extend(map(int, t[2:]))
                elif t[:1] == ["BDONE"]:
                    s_id = int(t[1])
                    finished.add(s_id)
                    slots[s_id]["done"] = t
                    events.append(("done", s_id))
            first_done = next(i for i, e in enumerate(events) if e[0] == "done")
            admitted_before = sorted({e[1] for e in events[:first_done] if e[0] == "adm"})
            elapsed = round(time.monotonic() - t_req, 3)
            print(f"  [bgen] {tag} {rname}: slots={len(batch)} overlap={len(admitted_before)}/{len(batch)} lens={[len(slots[s]['ids']) for s, _, _ in batch]} {elapsed}s", flush=True)
            rounds[rname] = {
                "elapsed_s": elapsed,
                "overlap": len(admitted_before) == len(batch),
                "admitted_before_first_done": admitted_before,
                "slots": {str(k): v for k, v in slots.items()},
            }

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        stop_memguard(pf)
        err_f.close()
        wire_f.close()

    res = {"tag": tag, "elapsed_s": round(time.monotonic() - t0, 2), "rounds": rounds}
    (out / "rows.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    bench_dir = SRC / "data/bench"
    conv = load_ids(bench_dir / "conv.ids")
    struct = load_ids(bench_dir / "struct.ids")
    prose = load_ids(bench_dir / "prose.ids")
    prefill = load_ids(bench_dir / "prefill.ids")

    c1_prompts = {"conv": ",".join(conv), "struct": ",".join(struct), "prose": ",".join(prose)}
    c1_order = ["conv", "struct", "prose", "conv", "struct"]
    c1_ntok = 256

    slot0_fixtures = [
        ("f0_8k", ",".join(prefill[:8192])),
        ("f1_conv", ",".join(conv)),
        ("f2_struct", ",".join(struct)),
        ("f3_prose", ",".join(prose)),
        ("f4_slice1", ",".join(prefill[8192:8448])),
        ("f5_slice2", ",".join(prefill[8448:8704])),
        ("f6_slice3", ",".join(prefill[8704:8960])),
        ("f7_slice4", ",".join(prefill[8960:9216])),
    ]
    slot0_ntok = 128

    fwd_batch = [(i, slot0_fixtures[i][0], slot0_fixtures[i][1]) for i in range(8)]
    rev = list(reversed(slot0_fixtures))
    rev_batch = [(i, rev[i][0], rev[i][1]) for i in range(8)]
    after_solo_specs = [
        ("solo_slot0", [(0, slot0_fixtures[0][0], slot0_fixtures[0][1])]),
        ("c8_forward", fwd_batch),
        ("c8_reversed", rev_batch),
    ]
    cold_fwd_specs = [("c8_forward_cold", fwd_batch)]

    modes = {
        "spec_0": ["--spec", "0"],
        "spec_8": ["--spec", "8", "--dflash2", DRAFTER],
    }

    print("=== Suite 1: c=1 exact greedy parity & zero-slot repeat ===", flush=True)
    c1_results = {}
    for mname, mflags in modes.items():
        c1_results[f"base_{mname}"] = run_c1_session(f"c1_base_{mname}", args.base_bin, mflags, c1_prompts, c1_order, c1_ntok, out_root)
        c1_results[f"cand_{mname}"] = run_c1_session(f"c1_cand_{mname}", args.cand_bin, mflags, c1_prompts, c1_order, c1_ntok, out_root)

    print("=== Suite 2: Slot-0 deferred-commit admission parity (after-solo vs clean cold c=8) ===", flush=True)
    slot0_checks = {}
    c1_checks = {}
    for mname, mflags in modes.items():
        b_after = run_bgen_session(f"slot0_base_{mname}", args.base_bin, mflags, after_solo_specs, slot0_ntok, out_root)
        c_after = run_bgen_session(f"slot0_cand_{mname}", args.cand_bin, mflags, after_solo_specs, slot0_ntok, out_root)
        b_cold = run_bgen_session(f"cold_c8_base_{mname}", args.base_bin, mflags, cold_fwd_specs, slot0_ntok, out_root)
        c_cold = run_bgen_session(f"cold_c8_cand_{mname}", args.cand_bin, mflags, cold_fwd_specs, slot0_ntok, out_root)

        def flat_slots(rnd_dict: dict) -> list[int]:
            return [tok for i in range(8) for tok in rnd_dict["slots"][str(i)]["ids"]]

        b_cold_s0 = b_cold["rounds"]["c8_forward_cold"]["slots"]["0"]["ids"]
        c_cold_s0 = c_cold["rounds"]["c8_forward_cold"]["slots"]["0"]["ids"]
        b_after_s0 = b_after["rounds"]["c8_forward"]["slots"]["0"]["ids"]
        c_after_s0 = c_after["rounds"]["c8_forward"]["slots"]["0"]["ids"]

        b_cold_all = flat_slots(b_cold["rounds"]["c8_forward_cold"])
        c_cold_all = flat_slots(c_cold["rounds"]["c8_forward_cold"])
        b_after_all = flat_slots(b_after["rounds"]["c8_forward"])
        c_after_all = flat_slots(c_after["rounds"]["c8_forward"])
        b_rev_all = flat_slots(b_after["rounds"]["c8_reversed"])
        c_rev_all = flat_slots(c_after["rounds"]["c8_reversed"])
        b_solo = b_after["rounds"]["solo_slot0"]["slots"]["0"]["ids"]
        c_solo = c_after["rounds"]["solo_slot0"]["slots"]["0"]["ids"]

        slot0_checks[mname] = {
            "cold_c8_cand_eq_base_all8": c_cold_all == b_cold_all and len(c_cold_all) == 8 * slot0_ntok,
            "cold_c8_cand_vs_base_diff": first_diff(c_cold_all, b_cold_all),
            "base_4e74c440_after_solo_slot0_eq_cold_slot0": b_after_s0 == b_cold_s0,
            "base_4e74c440_after_solo_slot0_vs_cold_diff": first_diff(b_after_s0, b_cold_s0),
            "cand_d77c9e3c_after_solo_slot0_eq_cold_slot0": c_after_s0 == c_cold_s0 and len(c_after_s0) == slot0_ntok,
            "cand_d77c9e3c_after_solo_slot0_vs_cold_diff": first_diff(c_after_s0, c_cold_s0),
            "cand_d77c9e3c_after_solo_all8_eq_base_cold_all8": c_after_all == b_cold_all and len(c_after_all) == 8 * slot0_ntok,
            "cand_d77c9e3c_after_solo_all8_vs_base_cold_diff": first_diff(c_after_all, b_cold_all),
            "cand_solo_eq_base_solo": c_solo == b_solo and len(c_solo) == slot0_ntok,
            "cand_rev_all8_eq_base_rev_all8": c_rev_all == b_rev_all and len(c_rev_all) == 8 * slot0_ntok,
        }

        # Combined exact token stream for fast_gate.py: c1 (1280 tok) + solo_8k (128 tok) + c8_after_solo all 8 slots (1024 tok) + c8_reversed all 8 slots (1024 tok) = 3456 tokens!
        # Reference is clean 4e74c440: c1 (1280) + solo_8k (128) + cold c8_forward all 8 slots (1024) + c8_reversed all 8 slots (1024) = 3456 tokens!
        base_c1_flat = [tok for r in c1_results[f"base_{mname}"]["rows"] for tok in r["ids"]]
        cand_c1_flat = [tok for r in c1_results[f"cand_{mname}"]["rows"] for tok in r["ids"]]
        repeat_ok = (c1_results[f"cand_{mname}"]["rows"][3]["ids"] == c1_results[f"cand_{mname}"]["rows"][0]["ids"]) and (
            c1_results[f"cand_{mname}"]["rows"][4]["ids"] == c1_results[f"cand_{mname}"]["rows"][1]["ids"]
        )
        c1_checks[mname] = {
            "cand_vs_base_exact": cand_c1_flat == base_c1_flat and len(cand_c1_flat) == len(c1_order) * c1_ntok,
            "tokens_total": len(cand_c1_flat),
            "first_diff": first_diff(cand_c1_flat, base_c1_flat),
            "zero_slot_repeat_ok": repeat_ok,
        }
        cand_gate_ids = cand_c1_flat + c_solo + c_after_all + c_rev_all
        ref_gate_ids = base_c1_flat + b_solo + b_cold_all + b_rev_all
        payload = {
            "mode": mname,
            "token_ids": cand_gate_ids,
            "reference_token_ids": ref_gate_ids,
            "total_tokens": len(cand_gate_ids),
            "matched_exact": cand_gate_ids == ref_gate_ids and len(cand_gate_ids) == 3456,
            "first_diff": first_diff(cand_gate_ids, ref_gate_ids),
        }
        fname = "spec0_parity.json" if mname == "spec_0" else "spec8_parity.json"
        (out_root / fname).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Cross-mode check: cand spec_8 vs cand spec_0 across all 3456 tokens
    s0_ids = json.loads((out_root / "spec0_parity.json").read_text())["token_ids"]
    s8_ids = json.loads((out_root / "spec8_parity.json").read_text())["token_ids"]
    cross_mode = {"exact": s0_ids == s8_ids and len(s0_ids) == 3456, "total_tokens": len(s0_ids), "first_diff": first_diff(s0_ids, s8_ids)}

    overall_pass = (
        c1_checks["spec_0"]["cand_vs_base_exact"]
        and c1_checks["spec_0"]["zero_slot_repeat_ok"]
        and c1_checks["spec_8"]["cand_vs_base_exact"]
        and c1_checks["spec_8"]["zero_slot_repeat_ok"]
        and cross_mode["exact"]
        and slot0_checks["spec_0"]["cold_c8_cand_eq_base_all8"]
        and slot0_checks["spec_0"]["cand_d77c9e3c_after_solo_all8_eq_base_cold_all8"]
        and slot0_checks["spec_0"]["cand_rev_all8_eq_base_rev_all8"]
        and slot0_checks["spec_8"]["cold_c8_cand_eq_base_all8"]
        and slot0_checks["spec_8"]["cand_d77c9e3c_after_solo_all8_eq_base_cold_all8"]
        and slot0_checks["spec_8"]["cand_rev_all8_eq_base_rev_all8"]
    )
    summary = {
        "schema": "item154-parity/2",
        "overall_pass": overall_pass,
        "c1_checks": c1_checks,
        "slot0_checks": slot0_checks,
        "cand_spec8_vs_spec0_all3456": cross_mode,
    }
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
