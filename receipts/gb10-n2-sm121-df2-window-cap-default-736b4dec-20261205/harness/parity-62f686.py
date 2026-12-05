#!/usr/bin/env python3
"""Item #254 (DGX Spark #2, sm_121a): Exact greedy token-ID parity for sm_121 DF2 window-cap default flip.

Verifies:
  1. spec_0 (--spec 0): cand default == parent 6278d542 across c=1,2,4,8 (100% bit-exact)
  2. spec_8 (--spec 8 --dflash2): cand default (no df2_c4_cap flag) == parent 6278d542 + df2_c4_cap=16
     across c=1,2,4,8 (100% bit-exact)
  3. override check: cand + df2_c4_cap=0 == parent 6278d542 default at c=4 (100% bit-exact)
  4. c=1 solo sanity: cand default spec_8 == cand default spec_0 (100% bit-exact)

Every engine runs under memguard.sh 2.5 GiB soft / 4s hold / 1.0 GiB hard.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path.home()
MODEL = str(HOME / "qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt")
DRAFTER = str(HOME / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
SRC = HOME / "qwen4-work/wt-item254-736b4dec"
PROFILE = str(SRC / "data/profiles/qwen4exp-40x256.prof")
MEMGUARD = str(HOME / "qwen4/fleet/memguard.sh")

EXP_DEFAULT = "a3b_down_stream_min=65,q80p_2048=1"
EXP_CAP16 = EXP_DEFAULT + ",df2_c4_cap=16"
EXP_CAP0 = EXP_DEFAULT + ",df2_c4_cap=0"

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


def parse_engine_meta(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    acc_matches = re.findall(r"(\d+) generated in (\d+) ms.*?drafts accepted (\d+) of (\d+)", txt)
    tot_gen = sum(int(x[0]) for x in acc_matches)
    tot_acc = sum(int(x[2]) for x in acc_matches)
    tot_off = sum(int(x[3]) for x in acc_matches)
    return {
        "serve_total_generated": tot_gen,
        "serve_drafts_accepted": tot_acc,
        "serve_drafts_offered": tot_off,
        "serve_accept_rate": round(tot_acc / tot_off, 4) if tot_off > 0 else None,
    }


def run_engine_suite(
    tag: str,
    binary: str,
    exp_str: str,
    mode_flags: list[str],
    c1_prompts: list[tuple[str, str]],
    c1_ntok: int,
    bgen_rounds: list[tuple[str, list[tuple[int, str, str]]]],
    bgen_ntok: int,
    out_root: Path,
) -> dict:
    out = out_root / tag
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--max-running", "8", *COMMON_NO_EXP, "--exp", exp_str, *mode_flags]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    err_f = (out / "engine.log").open("w", encoding="utf-8")
    wire_f = (out / "wire.log").open("w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
        text=True, bufsize=1, start_new_session=True,
    )
    pf = start_memguard(proc.pid, out)
    c1_rows: list[dict] = []
    rounds: dict[str, dict] = {}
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

        for idx, (name, ids_s) in enumerate(c1_prompts):
            t_req = time.monotonic()
            proc.stdin.write(f"GEN {c1_ntok} temperature=0 seed=42 {ids_s}\n")
            proc.stdin.flush()
            toks: list[int] = []
            while True:
                t = readline()
                if t[:1] == ["T"]:
                    toks.extend(map(int, t[1:]))
                elif t[:1] == ["DONE"]:
                    break
            c1_rows.append({
                "idx": idx,
                "name": name,
                "n_tokens": len(toks),
                "elapsed_s": round(time.monotonic() - t_req, 3),
                "ids": toks,
            })
            print(f"  [c1] {tag} #{idx} {name}: {len(toks)} tok in {c1_rows[-1]['elapsed_s']}s", flush=True)

        for rname, batch in bgen_rounds:
            t_req = time.monotonic()
            for k, (slot, name, ids_s) in enumerate(batch):
                hold = " more=1" if k < len(batch) - 1 else ""
                proc.stdin.write(f"BGEN {slot} {bgen_ntok} temperature=0 seed=42{hold} {ids_s}\n")
            proc.stdin.flush()
            slots = {slot: {"name": name, "ids": []} for slot, name, _ in batch}
            pending: list[int] = []
            finished: set[int] = set()
            events: list[tuple[str, int]] = []
            while len(finished) < len(batch):
                t = readline()
                if t[:1] == ["T"]:
                    pending.extend(map(int, t[1:]))
                elif t[:1] == ["BADM"]:
                    s_id = int(t[1])
                    slots[s_id]["ids"].extend(pending)
                    pending = []
                    events.append(("adm", s_id))
                elif t[:1] == ["BT"]:
                    slots[int(t[1])]["ids"].extend(map(int, t[2:]))
                elif t[:1] == ["BDONE"]:
                    s_id = int(t[1])
                    finished.add(s_id)
                    events.append(("done", s_id))
            first_done = next(i for i, e in enumerate(events) if e[0] == "done")
            admitted_before = sorted({e[1] for e in events[:first_done] if e[0] == "adm"})
            elapsed = round(time.monotonic() - t_req, 3)
            print(
                f"  [bgen] {tag} {rname}: slots={len(batch)} overlap={len(admitted_before)}/{len(batch)} "
                f"lens={[len(slots[s]['ids']) for s, _, _ in batch]} {elapsed}s",
                flush=True,
            )
            rounds[rname] = {
                "elapsed_s": elapsed,
                "overlap": len(admitted_before) == len(batch),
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
        "c1_rows": c1_rows,
        "rounds": rounds,
    }
    (out / "rows.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def flatten_ids(res: dict) -> list[int]:
    out: list[int] = []
    for r in res["c1_rows"]:
        out.extend(r["ids"])
    for rname in sorted(res["rounds"].keys()):
        rd = res["rounds"][rname]
        for s_key in sorted(rd["slots"].keys(), key=int):
            out.extend(rd["slots"][s_key]["ids"])
    return out


def compare_pair(name: str, cand: dict, ref: dict) -> dict:
    diffs = []
    c1_tot = 0
    for rc, rr in zip(cand["c1_rows"], ref["c1_rows"]):
        c1_tot += len(rr["ids"])
        d = first_diff(rc["ids"], rr["ids"])
        if d:
            diffs.append({"scope": f"c1:{rc['name']}", **d})
    bgen_tot = 0
    for rname in sorted(ref["rounds"].keys()):
        for s_key in sorted(ref["rounds"][rname]["slots"].keys(), key=int):
            a = cand["rounds"][rname]["slots"][s_key]["ids"]
            b = ref["rounds"][rname]["slots"][s_key]["ids"]
            bgen_tot += len(b)
            d = first_diff(a, b)
            if d:
                diffs.append({"scope": f"{rname}:slot{s_key}", **d})
    return {
        "name": name,
        "exact": len(diffs) == 0,
        "c1_tokens": c1_tot,
        "bgen_tokens": bgen_tot,
        "total_tokens": c1_tot + bgen_tot,
        "diffs": diffs,
    }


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

    c1_prompts = [
        ("conv", ",".join(conv)),
        ("struct", ",".join(struct)),
        ("prose", ",".join(prose)),
    ]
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
    bgen_all = [
        ("c2", [(i, fixtures[i][0], fixtures[i][1]) for i in range(2)]),
        ("c4", [(i, fixtures[i][0], fixtures[i][1]) for i in range(4)]),
        ("c8", [(i, fixtures[i][0], fixtures[i][1]) for i in range(8)]),
    ]
    bgen_c4_only = [("c4", [(i, fixtures[i][0], fixtures[i][1]) for i in range(4)])]

    spec0_flags = ["--spec", "0"]
    spec8_flags = ["--spec", "8", "--dflash2", DRAFTER]

    print("=== 1. spec_0 parity: parent 6278d542 vs cand default ===", flush=True)
    p_spec0 = run_engine_suite("parent_spec0", args.base_bin, EXP_DEFAULT, spec0_flags, c1_prompts, c1_ntok, bgen_all, bgen_ntok, out_root)
    c_spec0 = run_engine_suite("cand_spec0", args.cand_bin, EXP_DEFAULT, spec0_flags, c1_prompts, c1_ntok, bgen_all, bgen_ntok, out_root)

    print("=== 2. spec_8 parity: parent 6278d542 + df2_c4_cap=16 vs cand default ===", flush=True)
    p_df2_cap16 = run_engine_suite("parent_df2_cap16", args.base_bin, EXP_CAP16, spec8_flags, c1_prompts, c1_ntok, bgen_all, bgen_ntok, out_root)
    c_df2_default = run_engine_suite("cand_df2_default", args.cand_bin, EXP_DEFAULT, spec8_flags, c1_prompts, c1_ntok, bgen_all, bgen_ntok, out_root)

    print("=== 3. Override parity: parent 6278d542 default vs cand + df2_c4_cap=0 (c=4) ===", flush=True)
    p_df2_def = run_engine_suite("parent_df2_default_c4", args.base_bin, EXP_DEFAULT, spec8_flags, [], c1_ntok, bgen_c4_only, bgen_ntok, out_root)
    c_df2_cap0 = run_engine_suite("cand_df2_cap0_c4", args.cand_bin, EXP_CAP0, spec8_flags, [], c1_ntok, bgen_c4_only, bgen_ntok, out_root)

    cmp_spec0 = compare_pair("cand_spec0_vs_parent_spec0", c_spec0, p_spec0)
    cmp_spec8 = compare_pair("cand_default_vs_parent_cap16", c_df2_default, p_df2_cap16)
    cmp_cap0 = compare_pair("cand_cap0_vs_parent_default_c4", c_df2_cap0, p_df2_def)
    c1_df2_vs_spec0_diffs = []
    for rc, rr in zip(c_df2_default["c1_rows"], c_spec0["c1_rows"]):
        d = first_diff(rc["ids"], rr["ids"])
        if d:
            c1_df2_vs_spec0_diffs.append({"scope": f"c1:{rc['name']}", **d})
    cmp_c1_spec0 = {
        "name": "cand_df2_default_c1_vs_spec0",
        "exact": len(c1_df2_vs_spec0_diffs) == 0,
        "total_tokens": sum(len(r["ids"]) for r in c_spec0["c1_rows"]),
        "diffs": c1_df2_vs_spec0_diffs,
    }

    spec0_gate = {
        "token_ids": flatten_ids(c_spec0),
        "reference_token_ids": flatten_ids(p_spec0),
        "comparison": cmp_spec0,
    }
    spec8_gate = {
        "token_ids": flatten_ids(c_df2_default) + flatten_ids(c_df2_cap0),
        "reference_token_ids": flatten_ids(p_df2_cap16) + flatten_ids(p_df2_def),
        "comparison": cmp_spec8,
        "override_cap0_comparison": cmp_cap0,
        "c1_vs_spec0_comparison": cmp_c1_spec0,
    }
    (out_root / "spec0_parity.json").write_text(json.dumps(spec0_gate), encoding="utf-8")
    (out_root / "spec8_parity.json").write_text(json.dumps(spec8_gate), encoding="utf-8")

    summary = {
        "all_exact": bool(cmp_spec0["exact"] and cmp_spec8["exact"] and cmp_cap0["exact"] and cmp_c1_spec0["exact"]),
        "spec0": cmp_spec0,
        "spec8_default_vs_parent_cap16": cmp_spec8,
        "override_cap0_vs_parent_default_c4": cmp_cap0,
        "c1_df2_vs_spec0": cmp_c1_spec0,
    }
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["all_exact"] else 1


if __name__ == "__main__":
    sys.exit(main())
