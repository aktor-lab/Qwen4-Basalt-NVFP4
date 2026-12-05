#!/usr/bin/env python3
"""Internal run (P0 internal run) Arm A: Internal run slot-0 admission parity on RTX PRO 6000 (sm_120).
Candidate: 54714cdb4437eb21bda3a18f9800921ac6688f35 vs Baseline RC1: 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Runs one native `basalt --serve --deterministic-parity` process per (arm, mode, leg):
- Common flags: --kv int8 --ple-io direct --prompt-cache 0 --expert-cache 10240 --resident-experts
  --max-context 8704 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65
- 64 x 8,192 actual prompt tokens (f00..f63)
- Rounds per session:
  * spec0 (--spec 0 --max-running 64): w1 (fixture 0 in slot 0), w8, w16, w32, w64, w8perm (slot s <- fixture 7-s)
  * df2   (--spec 8 --dflash2 ... --max-running 8): w1, w8, w8perm
- Primary gate: candidate 54714cdb fixture 0 exact 128/128 match across
  c=8 slot 0 == c=1 == c=8 reversed slot 7 in BOTH spec 0 and DFlash2, plus cross-width,
  A/A, and DFlash2-vs-spec0 exact match, while reproducing baseline 4e74c440 w8_s0 divergence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DF2_DIR = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-slot0-fix/data/profiles/qwen4exp-40x256.prof"
EXP_STR = "df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65"
N_TOK = 128
CTX = 8192
MAX_CTX = 8704

COMMON = [
    "--kv", "int8",
    "--ple-io", "direct",
    "--prompt-cache", "0",
    "--adapt-swaps", "0",
    "--peer-adapt-swaps", "0",
    "--suffix-draft", "0",
    "--expert-cache", "10240",
    "--expert-profile", PROFILE,
    "--resident-experts",
    "--ram-reserve-mib", "4096",
    "--vram-reserve-mib", "6200",
    "--checkpoint-pool-mib", "0",
    "--pool-workers", "4",
    "--prefill-cpu-share", "0",
    "--eos-ids", "2147483647",
    "--deterministic-parity",
    "--exp", EXP_STR,
]

MODES = {
    "spec0": (["--spec", "0"], [1, 8, 16, 32, 64]),
    "df2": (["--spec", "8", "--dflash2", DF2_DIR], [1, 8]),
}

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_gpu_idle() -> None:
    for _ in range(60):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
            env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")


def load_or_build_fixtures(root: Path, lane1_dir: Path, big32k_path: Path) -> list[str]:
    fdir = root / "fixtures"
    fdir.mkdir(parents=True, exist_ok=True)
    existing = sorted(fdir.glob("f*.ids"))
    if len(existing) == 64:
        return [p.read_text().strip() for p in existing]

    fx: list[list[str]] = []
    for name in ("code", "prose", "structured"):
        toks = (lane1_dir / f"8192-{name}.ids").read_text().replace(",", " ").split()
        assert len(toks) == CTX, f"{name} len {len(toks)} != {CTX}"
        fx.append(toks)
    big = big32k_path.read_text().replace(",", " ").split()
    j = 0
    while len(fx) < 64:
        win = big[j * 384 : j * 384 + CTX]
        assert len(win) == CTX, f"32k window {j} short: {len(win)}"
        fx.append(win)
        j += 1

    meta = []
    out_strs = []
    for i, toks in enumerate(fx):
        s = ",".join(toks)
        (fdir / f"f{i:02d}.ids").write_text(s + "\n")
        meta.append({
            "fixture": i,
            "tokens": len(toks),
            "sha256": hashlib.sha256(s.encode()).hexdigest(),
        })
        out_strs.append(s)
    (fdir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_strs


def rounds_for(widths: list[int]) -> list[tuple[str, list[tuple[int, int]]]]:
    out = [(f"w{w}", [(s, s) for s in range(w)]) for w in widths]
    out.append(("w8perm", [(s, 7 - s) for s in range(8)]))
    return out


def first_diff(a: list[int], b: list[int]) -> dict | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return {"index": i, "left": x, "right": y}
    if len(a) != len(b):
        return {"index": min(len(a), len(b)), "len_left": len(a), "len_right": len(b)}
    return None


def cmp_ids(a: list[int], b: list[int]) -> dict:
    matches = sum(x == y for x, y in zip(a, b))
    return {
        "match": a == b,
        "positional_matches": matches,
        "n": len(a),
        "first_diff": first_diff(a, b),
    }


def data_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if "key" in r]


def meta_rows(rows: list[dict]) -> list[dict]:
    return [r for r in rows if "round_meta" in r]


def by_key(rows: list[dict]) -> dict[str, dict]:
    return {r["key"]: r for r in data_rows(rows)}


def run_session(root: Path, fixtures: list[str], tag: str, binary: str, mode_flags: list[str], widths: list[int]) -> list[dict]:
    out = root / "parity" / tag
    if (out / "rows.json").exists():
        print(f"[reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        binary, "--serve", "--model", MODEL,
        "--max-context", str(MAX_CTX),
        "--max-running", str(max(widths)),
        *COMMON,
        *mode_flags,
    ]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    wait_gpu_idle()

    rows: list[dict] = []
    err_f = (out / "engine.log").open("w")
    wire_f = (out / "wire.log").open("w", buffering=1)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
        bufsize=1, text=True, env=ENV,
    )

    def readline() -> list[str]:
        s = proc.stdout.readline()
        if not s:
            rc = proc.wait()
            raise RuntimeError(f"{tag}: engine exited rc={rc}: {(out / 'engine.log').read_text()[-1500:]}")
        wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
        if s.startswith("ERR"):
            raise RuntimeError(f"{tag}: engine error: {s.strip()}")
        return s.strip().split()

    try:
        while readline()[:1] != ["READY"]:
            pass
        for rname, plan in rounds_for(widths):
            t_req = time.monotonic()
            fix_of = dict(plan)
            for k, (slot, fx) in enumerate(plan):
                hold = " more=1" if k < len(plan) - 1 else ""
                proc.stdin.write(f"BGEN {slot} {N_TOK} temperature=0 seed=42{hold} {fixtures[fx]}\n")
            proc.stdin.flush()

            b = {s: {"ids": [], "adm": None, "done": None} for s, _ in plan}
            pending: list[int] = []
            finished: set[int] = set()
            admitted: set[int] = set()
            events: list[tuple[str, int]] = []
            waits: list[int] = []
            prompt_lens: list[int] = []
            while len(finished) < len(plan) or len(prompt_lens) < len(plan):
                t = readline()
                if not t:
                    continue
                head = t[0]
                if head == "T":
                    pending.extend(int(x) for x in t[1:])
                elif head == "BADM":
                    slot = int(t[1])
                    b[slot]["adm"] = t
                    if pending:
                        b[slot]["ids"].extend(pending)
                        pending.clear()
                    admitted.add(slot)
                    events.append(("BADM", slot))
                elif head == "BWAIT":
                    waits.append(int(t[1]))
                elif head == "BT":
                    slot = int(t[1])
                    b[slot]["ids"].extend(int(x) for x in t[2:])
                elif head == "BDONE":
                    slot = int(t[1])
                    b[slot]["done"] = t
                    finished.add(slot)
                    events.append(("BDONE", slot))
                elif head == "DONE":
                    prompt_lens.append(int(t[2]))
            elapsed_s = round(time.monotonic() - t_req, 3)

            first_done_idx = next((i for i, (ev, _) in enumerate(events) if ev == "BDONE"), len(events))
            adm_before_first_done = sum(1 for ev, _ in events[:first_done_idx] if ev == "BADM")
            rows.append({
                "round_meta": rname,
                "width": len(plan),
                "elapsed_s": elapsed_s,
                "admitted": len(admitted),
                "admitted_before_first_done": adm_before_first_done,
                "overlap_full": adm_before_first_done == len(plan),
                "bwaits": len(waits),
                "prompt_lens_all_8192": all(pl == CTX for pl in prompt_lens) and len(prompt_lens) == len(plan),
            })
            for slot, fx in plan:
                ids = b[slot]["ids"]
                assert len(ids) == N_TOK, f"{tag} {rname} slot {slot}: got {len(ids)}/{N_TOK} tokens"
                rows.append({
                    "key": f"{rname}_s{slot}",
                    "round": rname,
                    "width": len(plan),
                    "slot": slot,
                    "fixture": fx,
                    "elapsed_s": elapsed_s,
                    "adm": b[slot]["adm"],
                    "done": b[slot]["done"],
                    "ids": ids,
                    "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest(),
                })
            print(f"  {tag} {rname} (w={len(plan)}): {elapsed_s}s, overlap_full={adm_before_first_done == len(plan)}, bwaits={len(waits)}", flush=True)
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        err_f.close()
        wire_f.close()

    (out / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def fixture0_triplet(rows: list[dict]) -> dict:
    k = by_key(rows)
    c1, s0, r7 = k["w1_s0"]["ids"], k["w8_s0"]["ids"], k["w8perm_s7"]["ids"]
    assert k["w8perm_s7"]["fixture"] == 0 and k["w8_s0"]["fixture"] == 0 and k["w1_s0"]["fixture"] == 0
    return {
        "c8_slot0_vs_c1": cmp_ids(s0, c1),
        "c8rev_slot7_vs_c1": cmp_ids(r7, c1),
        "c8_slot0_vs_c8rev_slot7": cmp_ids(s0, r7),
        "pass": (s0 == c1 == r7 and len(c1) == N_TOK),
    }


def oracle_check(oracle: list[dict], rows: list[dict]) -> dict:
    first: dict[int, dict] = {}
    for r in data_rows(oracle):
        first.setdefault(r["fixture"], r)
    return {r["key"]: cmp_ids(r["ids"], first[r["fixture"]]["ids"]) for r in data_rows(rows)}


def compare(ref: list[dict], cand: list[dict]) -> dict:
    rm = by_key(ref)
    return {r["key"]: cmp_ids(r["ids"], rm[r["key"]]["ids"]) for r in data_rows(cand)}


def drafts(rows: list[dict]) -> list[int]:
    acc = off = 0
    for r in data_rows(rows):
        d = r["done"]
        if d and len(d) > 6:
            try:
                acc += int(d[5])
                off += int(d[6])
            except ValueError:
                pass
    return [acc, off]


def check_residency(root: Path, tag: str) -> dict:
    log = (root / "parity" / tag / "engine.log").read_text()
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", log)]
    cpu = [float(n) for n in re.findall(r"([0-9.]+) CPU experts", log)]
    return {
        "full_10240": bool(cache) and min(cache) == 10240,
        "min_slots": min(cache) if cache else None,
        "max_cpu_experts": max(cpu, default=0.0),
    }


def all_ok(d: dict) -> bool:
    return all(v["match"] for v in d.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--base-bin", required=True)
    ap.add_argument("--cand-bin", required=True)
    ap.add_argument("--lane1-fixtures", type=Path, default=Path("/scratch/work/lane1-pro6000/fixtures"))
    ap.add_argument("--big32k", type=Path, required=True)
    args = ap.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    fixtures = load_or_build_fixtures(args.root, args.lane1_fixtures, args.big32k)
    bins = {"base": args.base_bin, "cand": args.cand_bin}

    summary = {
        "schema": "arm-a-parity/1",
        "hardware": "NVIDIA RTX PRO 6000 Blackwell 96 GB (sm_120)",
        "collaborators": [
            "Lasse (Maxrio9 / @lasse_ai)",
            "Niklas Lenz (Nipale-ai / @niklaslenz_ai)",
        ],
        "baseline_commit": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        "baseline_sha256": sha256_file(args.base_bin),
        "candidate_commit": "54714cdb4437eb21bda3a18f9800921ac6688f35",
        "candidate_sha256": sha256_file(args.cand_bin),
        "exp": EXP_STR,
        "ctx": CTX,
        "n_tokens": N_TOK,
        "modes": {},
    }

    sess = {}
    for mode, (flags, widths) in MODES.items():
        legs = ["base-a", "cand-a"] + (["cand-b"] if mode == "spec0" else [])
        for leg in legs:
            sess[(mode, leg)] = run_session(args.root, fixtures, f"{leg}-{mode}", bins[leg.split("-")[0]], flags, widths)

    oracle_cand = sess[("spec0", "cand-a")]
    for mode in MODES:
        ba, ca = sess[(mode, "base-a")], sess[(mode, "cand-a")]
        m = {
            "fixture0_cand": fixture0_triplet(ca),
            "fixture0_base": fixture0_triplet(ba),
            "cand_vs_base": compare(ba, ca),
            "cross_width_cand_vs_cand_spec0_first": oracle_check(oracle_cand, ca),
            "cross_width_base_vs_base_spec0_first": oracle_check(sess[("spec0", "base-a")], ba),
            "drafts": {"base": drafts(ba), "cand": drafts(ca)},
            "overlap": {"base": meta_rows(ba), "cand": meta_rows(ca)},
            "residency": {t: check_residency(args.root, t) for t in (f"base-a-{mode}", f"cand-a-{mode}")},
        }
        if mode == "spec0":
            m["cand_aa"] = compare(ca, sess[(mode, "cand-b")])
            m["fixture0_cand_b"] = fixture0_triplet(sess[(mode, "cand-b")])
            m["cand_aa_ok"] = all_ok(m["cand_aa"])
            m["residency"]["cand-b-spec0"] = check_residency(args.root, "cand-b-spec0")
        m["cand_vs_base_mismatch_keys"] = [k for k, v in m["cand_vs_base"].items() if not v["match"]]
        m["cand_vs_base_matched_tokens"] = sum(v["n"] for v in m["cand_vs_base"].values() if v["match"])
        m["total_tokens"] = N_TOK * len(data_rows(ca))
        m["cross_width_cand_ok"] = all_ok(m["cross_width_cand_vs_cand_spec0_first"])
        m["cross_width_cand_mismatch_keys"] = [k for k, v in m["cross_width_cand_vs_cand_spec0_first"].items() if not v["match"]]
        m["cross_width_base_mismatch_keys"] = [k for k, v in m["cross_width_base_vs_base_spec0_first"].items() if not v["match"]]
        m["all_overlap_full"] = all(x["overlap_full"] for x in m["overlap"]["cand"] + m["overlap"]["base"])
        m["all_bwaits_zero"] = all(x["bwaits"] == 0 for x in m["overlap"]["cand"] + m["overlap"]["base"])
        m["all_prompt_lens_8192"] = all(x["prompt_lens_all_8192"] for x in m["overlap"]["cand"] + m["overlap"]["base"])
        m["all_resident_10240"] = all(v["full_10240"] for v in m["residency"].values())
        summary["modes"][mode] = m
        print(
            f"MODE {mode}: cand_f0={m['fixture0_cand']['pass']} "
            f"(s0={m['fixture0_cand']['c8_slot0_vs_c1']['positional_matches']}/128, "
            f"r7={m['fixture0_cand']['c8rev_slot7_vs_c1']['positional_matches']}/128) | "
            f"base_f0={m['fixture0_base']['pass']} "
            f"(s0={m['fixture0_base']['c8_slot0_vs_c1']['positional_matches']}/128 "
            f"fd={m['fixture0_base']['c8_slot0_vs_c1']['first_diff']}) | "
            f"cand_vs_base={m['cand_vs_base_matched_tokens']}/{m['total_tokens']} "
            f"diff={m['cand_vs_base_mismatch_keys']} | "
            f"cand_cw_ok={m['cross_width_cand_ok']} drafts={m['drafts']}",
            flush=True,
        )

    s0 = by_key(sess[("spec0", "cand-a")])
    d2 = by_key(sess[("df2", "cand-a")])
    summary["cand_df2_vs_spec0"] = {k: cmp_ids(d2[k]["ids"], s0[k]["ids"]) for k in d2}
    summary["cand_df2_vs_spec0_ok"] = all_ok(summary["cand_df2_vs_spec0"])

    sm = summary["modes"]["spec0"]
    dm = summary["modes"]["df2"]
    summary["primary_gate_pass"] = bool(
        sm["fixture0_cand"]["pass"]
        and sm["fixture0_cand_b"]["pass"]
        and dm["fixture0_cand"]["pass"]
    )
    summary["passed"] = bool(
        summary["primary_gate_pass"]
        and sm["cand_aa_ok"]
        and sm["cross_width_cand_ok"]
        and dm["cross_width_cand_ok"]
        and summary["cand_df2_vs_spec0_ok"]
        and set(sm["cand_vs_base_mismatch_keys"]) <= {"w8_s0"}
        and set(dm["cand_vs_base_mismatch_keys"]) <= {"w8_s0"}
        and dm["drafts"]["cand"][1] > 0
        and sm["all_resident_10240"]
        and dm["all_resident_10240"]
    )

    out_path = args.root / "parity" / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("ARM A OVERALL PARITY:", "PASS" if summary["passed"] else "FAIL", flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
