#!/usr/bin/env python3
"""Item #171 (DGX Spark #2, sm_121a): Exact greedy token-ID parity for NVFP4 DFlash2 2-bit draft head screen.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Runs every GPU process under memguard.sh (2.5 GiB soft / 4s hold / 1.0 GiB hard):
  1. c=1 solo + zero-slot repeat (conv, struct, prose, conv, struct; 256 tok each = 1,280 tok)
     - 4e74c440 (spec_0, spec_8 --dflash2) [external RC1 reference]
     - 02399f7b df2_nvfp4_head_screen=0 (spec_8 --dflash2)
     - 02399f7b df2_nvfp4_head_screen=1 (spec_0, spec_8 --dflash2)
  2. c=4 batched DFlash2 (4 slots x 128 tok = 512 tok; exercises 16-col 40 KiB wide-chunk screen kernel!)
     - 4e74c440 (spec_0, spec_8 --dflash2)
     - 02399f7b df2_nvfp4_head_screen=0 (spec_8 --dflash2)
     - 02399f7b df2_nvfp4_head_screen=1 (spec_0, spec_8 --dflash2)
  3. c=8 cold batch (8 slots x 128 tok = 1,024 tok; 8K fixture 0 in slot 0)
     - 4e74c440 (spec_0, spec_8 --dflash2)
     - 02399f7b df2_nvfp4_head_screen=0 (spec_8 --dflash2)
     - 02399f7b df2_nvfp4_head_screen=1 (spec_0, spec_8 --dflash2)

Also extracts runtime proof of active 2-bit screen (drafter MiB line) and acceptance stats from engine.log.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

HOME = Path.home()
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SRC = HOME / "qwen4-work/wt-item171-02399f7b"
PROFILE = str(SRC / "data/profiles/qwen4exp-40x256.prof")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_BASE = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
EXP_SCREEN0 = EXP_BASE + ",df2_nvfp4_head_screen=0"
EXP_SCREEN1 = EXP_BASE + ",df2_nvfp4_head_screen=1"

COMMON_NO_EXP = [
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


def parse_engine_meta(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    m_head = re.search(r"drafter: DFlash 2 (.*?) \+ scratch ready \(total ([0-9.]+) MiB\)", txt)
    acc_matches = re.findall(r"(\d+) generated in (\d+) ms.*?drafts accepted (\d+) of (\d+)", txt)
    tot_gen = sum(int(x[0]) for x in acc_matches)
    tot_acc = sum(int(x[2]) for x in acc_matches)
    tot_off = sum(int(x[3]) for x in acc_matches)
    return {
        "drafter_head_mode": m_head.group(1) if m_head else None,
        "drafter_total_mib": float(m_head.group(2)) if m_head else None,
        "serve_total_generated": tot_gen,
        "serve_drafts_accepted": tot_acc,
        "serve_drafts_offered": tot_off,
        "serve_accept_rate": round(tot_acc / tot_off, 4) if tot_off > 0 else None,
    }


def start_memguard(pid: int, out_dir: Path) -> Path:
    pf = out_dir / "memguard.pid"
    subprocess.run(
        [MEMGUARD, "start", f"pid:{pid}", "2.5", str(out_dir / "memguard.log"), str(pf), "4", "1.0"],
        check=True,
    )
    return pf


def stop_memguard(pf: Path) -> None:
    subprocess.run([MEMGUARD, "stop", str(pf)], check=False)


def run_c1_session(tag: str, binary: str, exp_str: str, mode_flags: list[str], prompts: dict[str, str], order: list[str], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "1", *COMMON_NO_EXP, "--exp", exp_str, *mode_flags]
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

    res = {
        "tag": tag,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "engine_meta": parse_engine_meta(out / "engine.log"),
        "rows": rows,
    }
    (out / "rows.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_bgen_session(tag: str, binary: str, exp_str: str, mode_flags: list[str], round_specs: list[tuple[str, list[tuple[int, str, str]]]], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "8", *COMMON_NO_EXP, "--exp", exp_str, *mode_flags]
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

    res = {
        "tag": tag,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "engine_meta": parse_engine_meta(out / "engine.log"),
        "rounds": rounds,
    }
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

    fixtures = [
        ("f0_8k", ",".join(prefill[:8192])),
        ("f1_conv", ",".join(conv)),
        ("f2_struct", ",".join(struct)),
        ("f3_prose", ",".join(prose)),
        ("f4_slice1", ",".join(prefill[8192:8448])),
        ("f5_slice2", ",".join(prefill[8448:8704])),
        ("f6_slice3", ",".join(prefill[8704:8960])),
        ("f7_slice4", ",".join(prefill[8960:9216])),
    ]
    bgen_ntok = 128
    c4_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(4)]
    c8_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(8)]

    modes = {
        "spec_0": ["--spec", "0"],
        "spec_8": ["--spec", "8", "--dflash2", DRAFTER],
    }

    print("=== Suite 1: c=1 exact greedy parity & zero-slot repeat (8-col 20 KiB screen kernel) ===", flush=True)
    c1_res = {
        "base_spec_0": run_c1_session("c1_base_4e74_spec0", args.base_bin, EXP_BASE, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root),
        "base_spec_8": run_c1_session("c1_base_4e74_spec8", args.base_bin, EXP_BASE, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
        "screen0_spec_8": run_c1_session("c1_cand_screen0_spec8", args.cand_bin, EXP_SCREEN0, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
        "screen1_spec_0": run_c1_session("c1_cand_screen1_spec0", args.cand_bin, EXP_SCREEN1, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root),
        "screen1_spec_8": run_c1_session("c1_cand_screen1_spec8", args.cand_bin, EXP_SCREEN1, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
    }

    print("=== Suite 2: c=4 batched DFlash2 (16-col 40 KiB wide-chunk screen kernel) & c=8 cold batch ===", flush=True)
    c4_res = {
        "base_spec_0": run_bgen_session("c4_base_4e74_spec0", args.base_bin, EXP_BASE, modes["spec_0"], [("c4", c4_batch)], bgen_ntok, out_root),
        "base_spec_8": run_bgen_session("c4_base_4e74_spec8", args.base_bin, EXP_BASE, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
        "screen0_spec_8": run_bgen_session("c4_cand_screen0_spec8", args.cand_bin, EXP_SCREEN0, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
        "screen1_spec_0": run_bgen_session("c4_cand_screen1_spec0", args.cand_bin, EXP_SCREEN1, modes["spec_0"], [("c4", c4_batch)], bgen_ntok, out_root),
        "screen1_spec_8": run_bgen_session("c4_cand_screen1_spec8", args.cand_bin, EXP_SCREEN1, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
    }

    c8_res = {
        "base_spec_0": run_bgen_session("c8_base_4e74_spec0", args.base_bin, EXP_BASE, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root),
        "base_spec_8": run_bgen_session("c8_base_4e74_spec8", args.base_bin, EXP_BASE, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
        "screen0_spec_8": run_bgen_session("c8_cand_screen0_spec8", args.cand_bin, EXP_SCREEN0, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
        "screen1_spec_0": run_bgen_session("c8_cand_screen1_spec0", args.cand_bin, EXP_SCREEN1, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root),
        "screen1_spec_8": run_bgen_session("c8_cand_screen1_spec8", args.cand_bin, EXP_SCREEN1, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
    }

    def flat_c1(d: dict) -> list[int]:
        return [tok for r in d["rows"] for tok in r["ids"]]

    def flat_bgen(d: dict, rname: str, n_slots: int) -> list[int]:
        return [tok for i in range(n_slots) for tok in d["rounds"][rname]["slots"][str(i)]["ids"]]

    # Active-path proof
    s0_meta = c1_res["screen0_spec_8"]["engine_meta"]
    s1_meta = c1_res["screen1_spec_8"]["engine_meta"]
    active_path_ok = (
        s0_meta.get("drafter_head_mode") == "NVFP4 head"
        and s1_meta.get("drafter_head_mode") == "2-bit head screen"
        and s0_meta.get("drafter_total_mib") is not None
        and s1_meta.get("drafter_total_mib") is not None
        and s1_meta["drafter_total_mib"] < s0_meta["drafter_total_mib"] - 100.0
    )

    # Compute checks
    b_c1_s0, b_c1_s8 = flat_c1(c1_res["base_spec_0"]), flat_c1(c1_res["base_spec_8"])
    c0_c1_s8 = flat_c1(c1_res["screen0_spec_8"])
    c1_c1_s0, c1_c1_s8 = flat_c1(c1_res["screen1_spec_0"]), flat_c1(c1_res["screen1_spec_8"])

    b_c4_s0, b_c4_s8 = flat_bgen(c4_res["base_spec_0"], "c4", 4), flat_bgen(c4_res["base_spec_8"], "c4", 4)
    c0_c4_s8 = flat_bgen(c4_res["screen0_spec_8"], "c4", 4)
    c1_c4_s0, c1_c4_s8 = flat_bgen(c4_res["screen1_spec_0"], "c4", 4), flat_bgen(c4_res["screen1_spec_8"], "c4", 4)

    b_c8_s0, b_c8_s8 = flat_bgen(c8_res["base_spec_0"], "c8", 8), flat_bgen(c8_res["base_spec_8"], "c8", 8)
    c0_c8_s8 = flat_bgen(c8_res["screen0_spec_8"], "c8", 8)
    c1_c8_s0, c1_c8_s8 = flat_bgen(c8_res["screen1_spec_0"], "c8", 8), flat_bgen(c8_res["screen1_spec_8"], "c8", 8)

    c1_repeat_s0 = (
        c1_res["screen1_spec_0"]["rows"][3]["ids"] == c1_res["screen1_spec_0"]["rows"][0]["ids"]
        and c1_res["screen1_spec_0"]["rows"][4]["ids"] == c1_res["screen1_spec_0"]["rows"][1]["ids"]
    )
    c1_repeat_s8 = (
        c1_res["screen1_spec_8"]["rows"][3]["ids"] == c1_res["screen1_spec_8"]["rows"][0]["ids"]
        and c1_res["screen1_spec_8"]["rows"][4]["ids"] == c1_res["screen1_spec_8"]["rows"][1]["ids"]
    )

    checks = {
        "active_path_ok": active_path_ok,
        "drafter_mib_screen0": s0_meta.get("drafter_total_mib"),
        "drafter_mib_screen1": s1_meta.get("drafter_total_mib"),
        "drafter_mib_delta": round(s1_meta["drafter_total_mib"] - s0_meta["drafter_total_mib"], 2)
        if (s0_meta.get("drafter_total_mib") and s1_meta.get("drafter_total_mib")) else None,
        "c1_spec0_vs_rc1": {"exact": c1_c1_s0 == b_c1_s0, "tokens": len(c1_c1_s0), "diff": first_diff(c1_c1_s0, b_c1_s0), "repeat_ok": c1_repeat_s0},
        "c1_spec8_screen0_vs_rc1": {"exact": c0_c1_s8 == b_c1_s8, "tokens": len(c0_c1_s8), "diff": first_diff(c0_c1_s8, b_c1_s8)},
        "c1_spec8_screen1_vs_rc1": {"exact": c1_c1_s8 == b_c1_s8, "tokens": len(c1_c1_s8), "diff": first_diff(c1_c1_s8, b_c1_s8), "repeat_ok": c1_repeat_s8},
        "c1_spec8_screen1_vs_spec0": {"exact": c1_c1_s8 == b_c1_s0, "tokens": len(c1_c1_s8), "diff": first_diff(c1_c1_s8, b_c1_s0)},
        "c4_spec0_vs_rc1": {"exact": c1_c4_s0 == b_c4_s0, "tokens": len(c1_c4_s0), "diff": first_diff(c1_c4_s0, b_c4_s0)},
        "c4_spec8_screen0_vs_rc1": {"exact": c0_c4_s8 == b_c4_s8, "tokens": len(c0_c4_s8), "diff": first_diff(c0_c4_s8, b_c4_s8)},
        "c4_spec8_screen1_vs_rc1": {"exact": c1_c4_s8 == b_c4_s8, "tokens": len(c1_c4_s8), "diff": first_diff(c1_c4_s8, b_c4_s8)},
        "c4_spec8_screen1_vs_spec0": {"exact": c1_c4_s8 == b_c4_s0, "tokens": len(c1_c4_s8), "diff": first_diff(c1_c4_s8, b_c4_s0)},
        "c8_spec0_vs_rc1": {"exact": c1_c8_s0 == b_c8_s0, "tokens": len(c1_c8_s0), "diff": first_diff(c1_c8_s0, b_c8_s0)},
        "c8_spec8_screen0_vs_rc1": {"exact": c0_c8_s8 == b_c8_s8, "tokens": len(c0_c8_s8), "diff": first_diff(c0_c8_s8, b_c8_s8)},
        "c8_spec8_screen1_vs_rc1": {"exact": c1_c8_s8 == b_c8_s8, "tokens": len(c1_c8_s8), "diff": first_diff(c1_c8_s8, b_c8_s8)},
        "c8_spec8_screen1_vs_spec0": {"exact": c1_c8_s8 == b_c8_s0, "tokens": len(c1_c8_s8), "diff": first_diff(c1_c8_s8, b_c8_s0)},
        "engine_meta": {
            "c1_base_spec8": c1_res["base_spec_8"]["engine_meta"],
            "c1_screen0_spec8": s0_meta,
            "c1_screen1_spec8": s1_meta,
            "c4_screen0_spec8": c4_res["screen0_spec_8"]["engine_meta"],
            "c4_screen1_spec8": c4_res["screen1_spec_8"]["engine_meta"],
            "c8_screen0_spec8": c8_res["screen0_spec_8"]["engine_meta"],
            "c8_screen1_spec8": c8_res["screen1_spec_8"]["engine_meta"],
        },
    }

    # Gate payloads (c1 + c4 + c8 = 2,816 tokens per mode against external RC1 4e74c440 reference)
    cand_s0_ids = c1_c1_s0 + c1_c4_s0 + c1_c8_s0
    ref_s0_ids = b_c1_s0 + b_c4_s0 + b_c8_s0
    cand_s8_ids = c1_c1_s8 + c1_c4_s8 + c1_c8_s8
    ref_s8_ids = b_c1_s8 + b_c4_s8 + b_c8_s8

    (out_root / "spec0_parity.json").write_text(json.dumps({
        "mode": "spec_0",
        "token_ids": cand_s0_ids,
        "reference_token_ids": ref_s0_ids,
        "total_tokens": len(cand_s0_ids),
        "matched_exact": cand_s0_ids == ref_s0_ids and len(cand_s0_ids) == 2816,
        "first_diff": first_diff(cand_s0_ids, ref_s0_ids),
    }, indent=2) + "\n", encoding="utf-8")

    (out_root / "spec8_parity.json").write_text(json.dumps({
        "mode": "spec_8",
        "token_ids": cand_s8_ids,
        "reference_token_ids": ref_s8_ids,
        "total_tokens": len(cand_s8_ids),
        "matched_exact": cand_s8_ids == ref_s8_ids and len(cand_s8_ids) == 2816,
        "first_diff": first_diff(cand_s8_ids, ref_s8_ids),
    }, indent=2) + "\n", encoding="utf-8")

    overall_pass = (
        active_path_ok
        and cand_s0_ids == ref_s0_ids and len(cand_s0_ids) == 2816
        and cand_s8_ids == ref_s8_ids and len(cand_s8_ids) == 2816
        and c1_repeat_s0 and c1_repeat_s8
        and checks["c1_spec8_screen0_vs_rc1"]["exact"]
        and checks["c4_spec8_screen0_vs_rc1"]["exact"]
        and checks["c8_spec8_screen0_vs_rc1"]["exact"]
        and checks["c1_spec8_screen1_vs_spec0"]["exact"]
    )
    summary = {
        "schema": "item171-parity/1",
        "overall_pass": overall_pass,
        "checks": checks,
    }
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
