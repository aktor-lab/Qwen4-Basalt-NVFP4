#!/usr/bin/env python3
"""Item #245 (RTX PRO 4500 box RTX PRO 4500, sm_120a): exact greedy token-ID parity for 87f04e88 vs parent 20031013
(toolchain-matched rebuild = REF) plus cross-check vs CAS parent 0b47770d. Adapted from Item #229 harness.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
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

QB = Path("./qwen4-basalt/qwen4-basalt")
MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(QB / "dflash2")
SRC = QB / "src-item214"
PROFILE = str(QB / "qwen4exp-40x256.prof")

EXP_STR = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40"

COMMON_FLAGS = [
    "--model", MODEL,
    "--max-context", "8704",
    "--kv", "int8",
    "--ple-io", "direct",
    "--expert-cache", "10240",
    "--expert-profile", PROFILE,
    "--resident-experts",
    "--ram-reserve-mib", "4096",
    "--vram-reserve-mib", "1024",
    "--pool-workers", "4",
    "--prefill-cpu-share", "0",
    "--checkpoint-pool-mib", "0",
    "--prompt-cache", "0",
    "--adapt-swaps", "0",
    "--peer-adapt-swaps", "0",
    "--suffix-draft", "0",
    "--eos-ids", "2147483647",
    "--deterministic-parity",
    "--exp", EXP_STR,
]


def gpu_env() -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{QB}/overlay/lib64"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["XDG_CACHE_HOME"] = f"{QB}/cache"
    env["CUDA_CACHE_PATH"] = f"{QB}/cache/cuda"
    return env


def wait_gpu_idle(timeout_s: int = 90) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 still busy")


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
    return out_dir / "memguard.none"   # discrete 32 GB card: no unified-memory guard needed


def stop_memguard(pf: Path) -> None:
    return None


def run_c1_session(tag: str, binary: str, mode_flags: list[str], prompts: dict[str, str], order: list[str], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "1", *COMMON_FLAGS, *mode_flags]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    err_f = (out / "engine.log").open("w", encoding="utf-8")
    wire_f = (out / "wire.log").open("w", encoding="utf-8", buffering=1)
    wait_gpu_idle()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True, bufsize=1, start_new_session=True, env=gpu_env())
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


def run_bgen_session(tag: str, binary: str, mode_flags: list[str], round_specs: list[tuple[str, list[tuple[int, str, str]]]], n_tok: int, out_root: Path) -> dict:
    out = out_root / tag
    if (out / "rows.json").is_file():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "8", *COMMON_FLAGS, *mode_flags]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    err_f = (out / "engine.log").open("w", encoding="utf-8")
    wire_f = (out / "wire.log").open("w", encoding="utf-8", buffering=1)
    wait_gpu_idle()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, text=True, bufsize=1, start_new_session=True, env=gpu_env())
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
    ap.add_argument("--parent-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    ap.add_argument("--xparent-bin", default=None, help="CAS parent built with other toolchain (informational cross-check)")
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

    print("=== Suite 1: c=1 exact greedy parity & zero-slot repeat (20031013 vs 87f04e88) ===", flush=True)
    c1_res = {
        "parent_spec_0": run_c1_session("c1_parent_20031013_spec0", args.parent_bin, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root),
        "parent_spec_8": run_c1_session("c1_parent_20031013_spec8", args.parent_bin, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
        "cand_spec_0": run_c1_session("c1_cand_87f04e88_spec0", args.cand_bin, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root),
        "cand_spec_8": run_c1_session("c1_cand_87f04e88_spec8", args.cand_bin, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root),
    }

    print("=== Suite 2: c=4 & c=8 cold batch exact greedy parity (20031013 vs 87f04e88) ===", flush=True)
    c4_res = {
        "parent_spec_0": run_bgen_session("c4_parent_20031013_spec0", args.parent_bin, modes["spec_0"], [("c4", c4_batch)], bgen_ntok, out_root),
        "parent_spec_8": run_bgen_session("c4_parent_20031013_spec8", args.parent_bin, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
        "cand_spec_0": run_bgen_session("c4_cand_87f04e88_spec0", args.cand_bin, modes["spec_0"], [("c4", c4_batch)], bgen_ntok, out_root),
        "cand_spec_8": run_bgen_session("c4_cand_87f04e88_spec8", args.cand_bin, modes["spec_8"], [("c4", c4_batch)], bgen_ntok, out_root),
    }

    c8_res = {
        "parent_spec_0": run_bgen_session("c8_parent_20031013_spec0", args.parent_bin, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root),
        "parent_spec_8": run_bgen_session("c8_parent_20031013_spec8", args.parent_bin, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
        "cand_spec_0": run_bgen_session("c8_cand_87f04e88_spec0", args.cand_bin, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root),
        "cand_spec_8": run_bgen_session("c8_cand_87f04e88_spec8", args.cand_bin, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root),
    }

    def flat_c1(d: dict) -> list[int]:
        return [tok for r in d["rows"] for tok in r["ids"]]

    def flat_bgen(d: dict, rname: str, n_slots: int) -> list[int]:
        return [tok for i in range(n_slots) for tok in d["rounds"][rname]["slots"][str(i)]["ids"]]

    p_c1_s0, p_c1_s8 = flat_c1(c1_res["parent_spec_0"]), flat_c1(c1_res["parent_spec_8"])
    c_c1_s0, c_c1_s8 = flat_c1(c1_res["cand_spec_0"]), flat_c1(c1_res["cand_spec_8"])
    p_c4_s0, p_c4_s8 = flat_bgen(c4_res["parent_spec_0"], "c4", 4), flat_bgen(c4_res["parent_spec_8"], "c4", 4)
    c_c4_s0, c_c4_s8 = flat_bgen(c4_res["cand_spec_0"], "c4", 4), flat_bgen(c4_res["cand_spec_8"], "c4", 4)
    p_c8_s0, p_c8_s8 = flat_bgen(c8_res["parent_spec_0"], "c8", 8), flat_bgen(c8_res["parent_spec_8"], "c8", 8)
    c_c8_s0, c_c8_s8 = flat_bgen(c8_res["cand_spec_0"], "c8", 8), flat_bgen(c8_res["cand_spec_8"], "c8", 8)

    c1_repeat_s0 = (
        c1_res["cand_spec_0"]["rows"][0]["ids"] == c1_res["cand_spec_0"]["rows"][3]["ids"]
        and c1_res["cand_spec_0"]["rows"][1]["ids"] == c1_res["cand_spec_0"]["rows"][4]["ids"]
    )
    c1_repeat_s8 = (
        c1_res["cand_spec_8"]["rows"][0]["ids"] == c1_res["cand_spec_8"]["rows"][3]["ids"]
        and c1_res["cand_spec_8"]["rows"][1]["ids"] == c1_res["cand_spec_8"]["rows"][4]["ids"]
    )

    checks = {
        "c1_spec0_vs_parent": {"exact": c_c1_s0 == p_c1_s0, "tokens": len(c_c1_s0), "diff": first_diff(c_c1_s0, p_c1_s0), "repeat_ok": c1_repeat_s0},
        "c1_spec8_vs_parent": {"exact": c_c1_s8 == p_c1_s8, "tokens": len(c_c1_s8), "diff": first_diff(c_c1_s8, p_c1_s8), "repeat_ok": c1_repeat_s8},
        "c1_cand_spec8_vs_spec0": {"exact": c_c1_s8 == c_c1_s0, "tokens": len(c_c1_s8), "diff": first_diff(c_c1_s8, c_c1_s0)},
        "c4_spec0_vs_parent": {"exact": c_c4_s0 == p_c4_s0, "tokens": len(c_c4_s0), "diff": first_diff(c_c4_s0, p_c4_s0)},
        "c4_spec8_vs_parent": {"exact": c_c4_s8 == p_c4_s8, "tokens": len(c_c4_s8), "diff": first_diff(c_c4_s8, p_c4_s8)},
        "c4_cand_spec8_vs_spec0": {"exact": c_c4_s8 == c_c4_s0, "tokens": len(c_c4_s8), "diff": first_diff(c_c4_s8, c_c4_s0)},
        "c8_spec0_vs_parent": {"exact": c_c8_s0 == p_c8_s0, "tokens": len(c_c8_s0), "diff": first_diff(c_c8_s0, p_c8_s0)},
        "c8_spec8_vs_parent": {"exact": c_c8_s8 == p_c8_s8, "tokens": len(c_c8_s8), "diff": first_diff(c_c8_s8, p_c8_s8)},
        "c8_cand_spec8_vs_spec0": {"exact": c_c8_s8 == c_c8_s0, "tokens": len(c_c8_s8), "diff": first_diff(c_c8_s8, c_c8_s0)},
        "engine_meta": {
            "c1_parent_spec8": c1_res["parent_spec_8"]["engine_meta"],
            "c1_cand_spec8": c1_res["cand_spec_8"]["engine_meta"],
            "c4_parent_spec8": c4_res["parent_spec_8"]["engine_meta"],
            "c4_cand_spec8": c4_res["cand_spec_8"]["engine_meta"],
            "c8_parent_spec8": c8_res["parent_spec_8"]["engine_meta"],
            "c8_cand_spec8": c8_res["cand_spec_8"]["engine_meta"],
        },
    }

    cand_s0_ids = c_c1_s0 + c_c4_s0 + c_c8_s0
    ref_s0_ids = p_c1_s0 + p_c4_s0 + p_c8_s0
    cand_s8_ids = c_c1_s8 + c_c4_s8 + c_c8_s8
    ref_s8_ids = p_c1_s8 + p_c4_s8 + p_c8_s8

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
        cand_s0_ids == ref_s0_ids and len(cand_s0_ids) == 2816
        and cand_s8_ids == ref_s8_ids and len(cand_s8_ids) == 2816
        and c1_repeat_s0 and c1_repeat_s8
        and checks["c1_cand_spec8_vs_spec0"]["exact"]
        and checks["c4_cand_spec8_vs_spec0"]["exact"]
        and checks["c8_cand_spec8_vs_spec0"]["exact"]
    )
    xparent = {}
    if args.xparent_bin:
        xc1_s0 = run_c1_session("c1_xparent_0b47770d_spec0", args.xparent_bin, modes["spec_0"], c1_prompts, c1_order, c1_ntok, out_root)
        xc1_s8 = run_c1_session("c1_xparent_0b47770d_spec8", args.xparent_bin, modes["spec_8"], c1_prompts, c1_order, c1_ntok, out_root)
        xc8_s0 = run_bgen_session("c8_xparent_0b47770d_spec0", args.xparent_bin, modes["spec_0"], [("c8", c8_batch)], bgen_ntok, out_root)
        xc8_s8 = run_bgen_session("c8_xparent_0b47770d_spec8", args.xparent_bin, modes["spec_8"], [("c8", c8_batch)], bgen_ntok, out_root)
        for name, a_ids, b_ids in (
            ("c1_spec0_xparent_vs_parent", flat_c1(xc1_s0), p_c1_s0),
            ("c1_spec8_xparent_vs_parent", flat_c1(xc1_s8), p_c1_s8),
            ("c8_spec0_xparent_vs_parent", flat_bgen(xc8_s0, "c8", 8), p_c8_s0),
            ("c8_spec8_xparent_vs_parent", flat_bgen(xc8_s8, "c8", 8), p_c8_s8),
            ("c1_spec0_cand_vs_xparent", c_c1_s0, flat_c1(xc1_s0)),
            ("c8_spec0_cand_vs_xparent", c_c8_s0, flat_bgen(xc8_s0, "c8", 8)),
        ):
            xparent[name] = {"exact": a_ids == b_ids, "tokens": len(a_ids), "diff": first_diff(a_ids, b_ids)}
    summary = {
        "schema": "item245-parity/1",
        "xparent_informational": xparent,
        "overall_pass": overall_pass,
        "total_tokens_checked": len(cand_s0_ids) + len(cand_s8_ids),
        "checks": checks,
    }
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
