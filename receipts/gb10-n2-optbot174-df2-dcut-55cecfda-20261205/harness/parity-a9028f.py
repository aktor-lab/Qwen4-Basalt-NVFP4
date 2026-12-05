#!/usr/bin/env python3
"""Item #186 (DGX Spark #2, sm_121a): Exact greedy token-ID parity for D-cut uniform adaptive verify width
(55cecfda --exp df2_max_t=40,df2_busy_slots=0,df2_dcut=1 vs RC1 4e74c440 default df2_busy_slots=8).
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Runs every GPU process under memguard.sh (2.5 GiB soft / 4s hold / 1.0 GiB hard):
  1. c=1 solo + zero-slot repeat (conv, struct, prose, conv, struct; 256 tok each = 1,280 tok)
  2. c=4 batched (4 slots x 128 tok = 512 tok)
  3. c=8 cold batch (8 slots x 128 tok = 1,024 tok; 8K fixture 0 in slot 0)
  4. c=16 cold batch (16 slots x 128 tok = 2,048 tok; 8K fixture 0 in slot 0)

Total: 4,864 tokens per mode (9,728 tokens total across spec=0 and spec=8 --dflash2).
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
SRC = HOME / "qwen4-work/wt-item186-55cecfda"
PROFILE = str(SRC / "data/profiles/qwen4exp-40x256.prof")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_BASE = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"
EXP_CAND = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=0,df2_busy_window=1,df2_max_t=40,df2_dcut=1"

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
    m_dcut = re.search(r"df2_dcut enabled:.*", txt)
    all_res = "100% VRAM resident: zero-doorbell graph" in txt
    mapped_ple = "GB10 mapped PLE:" in txt
    acc_matches = re.findall(r"(\d+) generated in (\d+) ms.*?drafts accepted (\d+) of (\d+)", txt)
    tot_gen = sum(int(x[0]) for x in acc_matches)
    tot_acc = sum(int(x[2]) for x in acc_matches)
    tot_off = sum(int(x[3]) for x in acc_matches)
    return {
        "all_resident_zero_doorbell": all_res,
        "mapped_ple": mapped_ple,
        "df2_dcut_log": m_dcut.group(0) if m_dcut else None,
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


def run_bgen_session(tag: str, binary: str, max_running: int, exp_str: str, mode_flags: list[str], round_specs: list[tuple[str, list[tuple[int, str, str]]]], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", str(max_running), *COMMON_NO_EXP, "--exp", exp_str, *mode_flags]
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
    ]
    for idx in range(4, 16):
        start = 8192 + (idx - 4) * 256
        fixtures.append((f"f{idx}_slice{idx - 3}", ",".join(prefill[start : start + 256])))

    bgen_ntok = 128
    c4_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(4)]
    c8_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(8)]
    c16_batch = [(i, fixtures[i][0], fixtures[i][1]) for i in range(16)]

    modes = {
        "spec_0": ["--spec", "0"],
        "spec_8": ["--spec", "8", "--dflash2", DRAFTER],
    }

    print("=== Suite 1: c=1 exact greedy parity & zero-slot repeat ===", flush=True)
    c1_res = {
        "base_spec_0": run_c1_session("c1_base_4e74_spec0", args.base_bin, EXP_BASE, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root),
        "base_spec_8": run_c1_session("c1_base_4e74_spec8", args.base_bin, EXP_BASE, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
        "cand_spec_0": run_c1_session("c1_cand_55ce_spec0", args.cand_bin, EXP_CAND, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root),
        "cand_spec_8": run_c1_session("c1_cand_55ce_spec8", args.cand_bin, EXP_CAND, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
    }

    print("=== Suite 2: c=4, c=8, c=16 batched exact greedy parity (D-cut active) ===", flush=True)
    c4_res = {
        "base_spec_0": run_bgen_session("c4_base_4e74_spec0", args.base_bin, 4, EXP_BASE, modes["spec_0"], [("c4", c4_batch)], bgen_ntok, out_root),
        "base_spec_8": run_bgen_session("c4_base_4e74_spec8", args.base_bin, 4, EXP_BASE, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
        "cand_spec_0": run_bgen_session("c4_cand_55ce_spec0", args.cand_bin, 4, EXP_CAND, modes["spec_0"], [("c4", c4_batch)], bgen_ntok, out_root),
        "cand_spec_8": run_bgen_session("c4_cand_55ce_spec8", args.cand_bin, 4, EXP_CAND, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
    }

    c8_res = {
        "base_spec_0": run_bgen_session("c8_base_4e74_spec0", args.base_bin, 8, EXP_BASE, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root),
        "base_spec_8": run_bgen_session("c8_base_4e74_spec8", args.base_bin, 8, EXP_BASE, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
        "cand_spec_0": run_bgen_session("c8_cand_55ce_spec0", args.cand_bin, 8, EXP_CAND, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root),
        "cand_spec_8": run_bgen_session("c8_cand_55ce_spec8", args.cand_bin, 8, EXP_CAND, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
    }

    c16_res = {
        "base_spec_0": run_bgen_session("c16_base_4e74_spec0", args.base_bin, 16, EXP_BASE, modes["spec_0"], [("c16", c16_batch)], bgen_ntok, out_root),
        "base_spec_8": run_bgen_session("c16_base_4e74_spec8", args.base_bin, 16, EXP_BASE, modes["spec_8"], [("c16", c16_batch)], bgen_ntok, out_root),
        "cand_spec_0": run_bgen_session("c16_cand_55ce_spec0", args.cand_bin, 16, EXP_CAND, modes["spec_0"], [("c16", c16_batch)], bgen_ntok, out_root),
        "cand_spec_8": run_bgen_session("c16_cand_55ce_spec8", args.cand_bin, 16, EXP_CAND, modes["spec_8"], [("c16", c16_batch)], bgen_ntok, out_root),
    }

    def flat_c1(d: dict) -> list[int]:
        return [tok for r in d["rows"] for tok in r["ids"]]

    def flat_bgen(d: dict, rname: str, n_slots: int) -> list[int]:
        return [tok for i in range(n_slots) for tok in d["rounds"][rname]["slots"][str(i)]["ids"]]

    b_c1_s0, b_c1_s8 = flat_c1(c1_res["base_spec_0"]), flat_c1(c1_res["base_spec_8"])
    c_c1_s0, c_c1_s8 = flat_c1(c1_res["cand_spec_0"]), flat_c1(c1_res["cand_spec_8"])

    b_c4_s0, b_c4_s8 = flat_bgen(c4_res["base_spec_0"], "c4", 4), flat_bgen(c4_res["base_spec_8"], "c4", 4)
    c_c4_s0, c_c4_s8 = flat_bgen(c4_res["cand_spec_0"], "c4", 4), flat_bgen(c4_res["cand_spec_8"], "c4", 4)

    b_c8_s0, b_c8_s8 = flat_bgen(c8_res["base_spec_0"], "c8", 8), flat_bgen(c8_res["base_spec_8"], "c8", 8)
    c_c8_s0, c_c8_s8 = flat_bgen(c8_res["cand_spec_0"], "c8", 8), flat_bgen(c8_res["cand_spec_8"], "c8", 8)

    b_c16_s0, b_c16_s8 = flat_bgen(c16_res["base_spec_0"], "c16", 16), flat_bgen(c16_res["base_spec_8"], "c16", 16)
    c_c16_s0, c_c16_s8 = flat_bgen(c16_res["cand_spec_0"], "c16", 16), flat_bgen(c16_res["cand_spec_8"], "c16", 16)

    c1_repeat_s0 = (
        c1_res["cand_spec_0"]["rows"][3]["ids"] == c1_res["cand_spec_0"]["rows"][0]["ids"]
        and c1_res["cand_spec_0"]["rows"][4]["ids"] == c1_res["cand_spec_0"]["rows"][1]["ids"]
    )
    c1_repeat_s8 = (
        c1_res["cand_spec_8"]["rows"][3]["ids"] == c1_res["cand_spec_8"]["rows"][0]["ids"]
        and c1_res["cand_spec_8"]["rows"][4]["ids"] == c1_res["cand_spec_8"]["rows"][1]["ids"]
    )

    c8_cand_meta = c8_res["cand_spec_8"]["engine_meta"]
    c8_base_meta = c8_res["base_spec_8"]["engine_meta"]
    c4_cand_meta = c4_res["cand_spec_8"]["engine_meta"]
    c16_cand_meta = c16_res["cand_spec_8"]["engine_meta"]
    dcut_active_ok = (
        c4_cand_meta.get("df2_dcut_log") is not None
        and c8_cand_meta.get("df2_dcut_log") is not None
        and c16_cand_meta.get("df2_dcut_log") is not None
        and (c8_cand_meta.get("serve_drafts_offered") or 0) > 0
    )

    checks = {
        "dcut_active_ok": dcut_active_ok,
        "c1_spec0_vs_rc1": {"exact": c_c1_s0 == b_c1_s0, "tokens": len(c_c1_s0), "diff": first_diff(c_c1_s0, b_c1_s0), "repeat_ok": c1_repeat_s0},
        "c1_spec8_vs_rc1": {"exact": c_c1_s8 == b_c1_s8, "tokens": len(c_c1_s8), "diff": first_diff(c_c1_s8, b_c1_s8), "repeat_ok": c1_repeat_s8},
        "c1_spec8_vs_spec0": {"exact": c_c1_s8 == b_c1_s0, "tokens": len(c_c1_s8), "diff": first_diff(c_c1_s8, b_c1_s0)},
        "c4_spec0_vs_rc1": {"exact": c_c4_s0 == b_c4_s0, "tokens": len(c_c4_s0), "diff": first_diff(c_c4_s0, b_c4_s0)},
        "c4_spec8_vs_rc1": {"exact": c_c4_s8 == b_c4_s8, "tokens": len(c_c4_s8), "diff": first_diff(c_c4_s8, b_c4_s8)},
        "c4_spec8_vs_spec0": {"exact": c_c4_s8 == b_c4_s0, "tokens": len(c_c4_s8), "diff": first_diff(c_c4_s8, b_c4_s0)},
        "c8_spec0_vs_rc1": {"exact": c_c8_s0 == b_c8_s0, "tokens": len(c_c8_s0), "diff": first_diff(c_c8_s0, b_c8_s0)},
        "c8_spec8_vs_rc1": {"exact": c_c8_s8 == b_c8_s8, "tokens": len(c_c8_s8), "diff": first_diff(c_c8_s8, b_c8_s8)},
        "c8_spec8_vs_spec0": {"exact": c_c8_s8 == b_c8_s0, "tokens": len(c_c8_s8), "diff": first_diff(c_c8_s8, b_c8_s0)},
        "c16_spec0_vs_rc1": {"exact": c_c16_s0 == b_c16_s0, "tokens": len(c_c16_s0), "diff": first_diff(c_c16_s0, b_c16_s0)},
        "c16_spec8_vs_rc1": {"exact": c_c16_s8 == b_c16_s8, "tokens": len(c_c16_s8), "diff": first_diff(c_c16_s8, b_c16_s8)},
        "c16_spec8_vs_spec0": {"exact": c_c16_s8 == b_c16_s0, "tokens": len(c_c16_s8), "diff": first_diff(c_c16_s8, b_c16_s0)},
        "engine_meta": {
            "c1_base_spec8": c1_res["base_spec_8"]["engine_meta"],
            "c1_cand_spec8": c1_res["cand_spec_8"]["engine_meta"],
            "c4_base_spec8": c4_res["base_spec_8"]["engine_meta"],
            "c4_cand_spec8": c4_cand_meta,
            "c8_base_spec8": c8_base_meta,
            "c8_cand_spec8": c8_cand_meta,
            "c16_base_spec8": c16_res["base_spec_8"]["engine_meta"],
            "c16_cand_spec8": c16_cand_meta,
        },
    }

    cand_s0_ids = c_c1_s0 + c_c4_s0 + c_c8_s0 + c_c16_s0
    ref_s0_ids = b_c1_s0 + b_c4_s0 + b_c8_s0 + b_c16_s0
    cand_s8_ids = c_c1_s8 + c_c4_s8 + c_c8_s8 + c_c16_s8
    ref_s8_ids = b_c1_s8 + b_c4_s8 + b_c8_s8 + b_c16_s8
    expected_toks = 1280 + 512 + 1024 + 2048

    (out_root / "spec0_parity.json").write_text(json.dumps({
        "mode": "spec_0",
        "token_ids": cand_s0_ids,
        "reference_token_ids": ref_s0_ids,
        "total_tokens": len(cand_s0_ids),
        "matched_exact": cand_s0_ids == ref_s0_ids and len(cand_s0_ids) == expected_toks,
        "first_diff": first_diff(cand_s0_ids, ref_s0_ids),
    }, indent=2) + "\n", encoding="utf-8")

    (out_root / "spec8_parity.json").write_text(json.dumps({
        "mode": "spec_8",
        "token_ids": cand_s8_ids,
        "reference_token_ids": ref_s8_ids,
        "total_tokens": len(cand_s8_ids),
        "matched_exact": cand_s8_ids == ref_s8_ids and len(cand_s8_ids) == expected_toks,
        "first_diff": first_diff(cand_s8_ids, ref_s8_ids),
    }, indent=2) + "\n", encoding="utf-8")

    overall_pass = (
        dcut_active_ok
        and cand_s0_ids == ref_s0_ids and len(cand_s0_ids) == expected_toks
        and cand_s8_ids == ref_s8_ids and len(cand_s8_ids) == expected_toks
        and c1_repeat_s0 and c1_repeat_s8
        and checks["c1_spec8_vs_spec0"]["exact"]
        and checks["c4_spec8_vs_spec0"]["exact"]
        and checks["c8_spec8_vs_spec0"]["exact"]
        and checks["c16_spec8_vs_spec0"]["exact"]
    )
    summary = {
        "schema": "item186-parity/1",
        "overall_pass": overall_pass,
        "expected_tokens_per_mode": expected_toks,
        "checks": checks,
    }
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
