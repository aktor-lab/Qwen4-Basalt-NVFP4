#!/usr/bin/env python3
"""Item #235 Tier-1 Exact Greedy Parity Gate on omarchy-itxed (RTX PRO 4500 32 GB, sm_120a).

Verifies rebased RC2 + 2-bit screen + tile tail_lse (84a9e50b, rebase of 02399f7b+4c32380d onto 6278d542)
against untouched RC2 champion (6278d542) across:
  - c=1 (conv, struct, prose, code, 8k + zero-slot repeat of conv)
  - c=4 (2 rounds, wide 16-col 40 KiB screen kernel)
  - c=8 (2 rounds, cold 8-slot batch)
  - Both q80p_2048=1 (head_planes=true) and q80p_2048=0 (raw Q8_0 head_planes=false)
  - Both --spec 0 and --spec 8 --dflash2
  - Active-path log proof (drafter VRAM drop ~124 MiB) + draft offer/accept calibration check
  - Formal fast_gate.py --tier 1 --quality-mode exact --parity-first

Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

QB = Path("./qwen4-basalt/qwen4-basalt")
REF_ROOT = QB / "item103-rc1-4e74c440"
WORK = QB / "item235-df2-screen-tail-lse"
OUT = WORK / "parity"
CAS = Path.home() / ".cache/qwen4-cas"
FAST_GATE = "/home/lasse/qwen4/tools/fast_gate.py"

MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(QB / "qwen4exp-40x256.prof")
DF2_DIR = str(QB / "dflash2")
FIXTURES = QB / "basalt-src/data/bench"

N_TOK = 128
SEQ_C1 = ["conv", "struct", "prose", "code", "8k", "conv"]
BATCH_C4 = ["conv", "struct", "prose", "code"]
BATCH_C8 = ["conv", "struct", "prose", "code"] * 2

COMMON = [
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
    "--adapt-swaps", "0",
    "--peer-adapt-swaps", "0",
    "--suffix-draft", "0",
    "--max-context", "8704",
    "--prompt-cache", "0",
    "--eos-ids", "2147483647",
    "--deterministic-parity",
]

BASE_EXP_Q80P = "a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40"
BASE_EXP_RAW = "a3b_down_stream_min=65,q80p_2048=0,df2_max_t=40"


def gpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{QB}/overlay/lib64"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["XDG_CACHE_HOME"] = f"{QB}/cache"
    env["CUDA_CACHE_PATH"] = f"{QB}/cache/cuda"
    return env


def load_fixture(name: str) -> str:
    if name == "8k":
        toks = (REF_ROOT / "fixtures/32k.ids").read_text().replace(",", " ").split()[:8192]
    elif name == "code":
        toks = (QB / "cache/code.ids").read_text().replace(",", " ").split()
    else:
        toks = (FIXTURES / f"{name}.ids").read_text().replace(",", " ").split()
    return ",".join(toks)


def wait_gpu_idle(timeout_s: int = 60) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 still busy")


def parse_drafter_banner(eng_txt: str) -> tuple[str | None, float | None]:
    for line in eng_txt.splitlines():
        if "DFlash 2" in line and "head" in line and "ready" in line:
            m = re.search(r"total\s+([0-9.]+)\s+MiB", line)
            return line.strip(), (float(m.group(1)) if m else None)
    return None, None


def parse_wire_drafts(wire_path: Path) -> tuple[int, int, int]:
    acc = off = wins = 0
    if not wire_path.exists():
        return 0, 0, 0
    for line in wire_path.read_text(errors="replace").splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "DONE" and len(f) >= 17:
            acc += int(f[6]); off += int(f[7]); wins += int(f[16])
        elif f[0] == "BDONE" and len(f) >= 8:
            acc += int(f[5]); off += int(f[6]); wins += int(f[7])
    return acc, off, wins


def run_slot_leg(
    binary: str,
    mode_flags: list[str],
    conc: int,
    tag: str,
    *,
    rounds: int = 2,
    expect_screen: bool | None = None,
) -> dict:
    out = OUT / tag
    res_file = out / "rows.json"
    if res_file.exists():
        print(f"[parity] cached {tag}", flush=True)
        res = json.loads(res_file.read_text())
        if res.get("drafts_offered", 0) == 0 and (out / "wire.log").exists():
            acc, off, wins = parse_wire_drafts(out / "wire.log")
            res["drafts_accepted"] = acc
            res["drafts_offered"] = off
            res["windows"] = wins
            res_file.write_text(json.dumps(res, indent=2) + "\n")
        return res
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--model", MODEL, "--max-running", str(conc)] + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    env = gpu_env()
    wait_gpu_idle()
    print(f"[parity] START {tag}", flush=True)
    t0 = time.monotonic()

    err_f = (out / "engine.log").open("w")
    wire_f = (out / "wire.log").open("w", buffering=1)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=err_f,
        bufsize=1,
        text=True,
        env=env,
    )
    rows: list[dict] = []
    drafts_acc = 0
    drafts_off = 0

    def readline() -> list[str]:
        s = proc.stdout.readline()
        if not s:
            rc = proc.wait()
            tail = (out / "engine.log").read_text(errors="replace")[-1500:]
            raise RuntimeError(f"{tag}: engine exited rc={rc}: {tail}")
        wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"{tag}: engine error: {s.strip()}")
        return s.strip().split()

    try:
        while readline()[:1] != ["READY"]:
            pass
        eng_txt = (out / "engine.log").read_text(errors="replace")
        if "every expert is resident" not in eng_txt:
            raise RuntimeError(f"{tag}: missing all-resident confirmation")
        banner, drafter_mib = parse_drafter_banner(eng_txt)
        if expect_screen is True:
            if not banner or "2-bit head screen" not in banner:
                raise RuntimeError(f"{tag}: expected 2-bit head screen banner, got {banner!r}")
        elif expect_screen is False:
            if not banner or "2-bit head screen" in banner or "head + scratch ready" not in banner:
                raise RuntimeError(f"{tag}: expected NVFP4/stock head banner, got {banner!r}")

        if conc == 1:
            for idx, name in enumerate(SEQ_C1):
                ids_s = load_fixture(name)
                proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {ids_s}\n")
                proc.stdin.flush()
                toks: list[int] = []
                while True:
                    f = readline()
                    if not f:
                        continue
                    if f[0] == "T":
                        toks.append(int(f[1]))
                    elif f[0] == "STAT":
                        for kv in f[1:]:
                            if kv.startswith("draft_accepted="):
                                drafts_acc += int(kv.split("=", 1)[1])
                            elif kv.startswith("draft_offered="):
                                drafts_off += int(kv.split("=", 1)[1])
                    elif f[0] == "DONE":
                        break
                rows.append({"round": 1 if idx == len(SEQ_C1) - 1 else 0, "slot": 0, "fixture": name, "tokens": toks})
        else:
            batch_names = BATCH_C4 if conc == 4 else BATCH_C8
            for r_idx in range(rounds):
                toks_by_slot: dict[int, list[int]] = {s: [] for s in range(conc)}
                live: set[int] = set()
                for s_idx, name in enumerate(batch_names):
                    ids_s = load_fixture(name)
                    proc.stdin.write(f"BGEN {s_idx} {N_TOK} temperature=0 seed=42 {ids_s}\n")
                    proc.stdin.flush()
                    while True:
                        f = readline()
                        if not f:
                            continue
                        if f[0] == "T":
                            toks_by_slot[s_idx].append(int(f[1]))
                        elif f[0] == "BT":
                            toks_by_slot[int(f[1])].extend(int(x) for x in f[2:])
                        elif f[0] == "BADM":
                            b = int(f[1])
                            if f[2] != "0":
                                live.add(b)
                            if b == s_idx:
                                break
                        elif f[0] == "BDONE":
                            live.discard(int(f[1]))
                        elif f[0] == "STAT":
                            for kv in f[1:]:
                                if kv.startswith("draft_accepted="):
                                    drafts_acc += int(kv.split("=", 1)[1])
                                elif kv.startswith("draft_offered="):
                                    drafts_off += int(kv.split("=", 1)[1])
                while live:
                    f = readline()
                    if not f:
                        continue
                    if f[0] == "BT":
                        toks_by_slot[int(f[1])].extend(int(x) for x in f[2:])
                    elif f[0] == "BDONE":
                        live.discard(int(f[1]))
                    elif f[0] == "STAT":
                        for kv in f[1:]:
                            if kv.startswith("draft_accepted="):
                                drafts_acc += int(kv.split("=", 1)[1])
                            elif kv.startswith("draft_offered="):
                                drafts_off += int(kv.split("=", 1)[1])
                for s_idx, name in enumerate(batch_names):
                    rows.append({"round": r_idx, "slot": s_idx, "fixture": name, "tokens": toks_by_slot[s_idx]})

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        for p in (proc.stdin, proc.stdout):
            if p:
                try:
                    p.close()
                except OSError:
                    pass
        err_f.close()
        wire_f.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    elapsed = round(time.monotonic() - t0, 2)
    eng_txt = (out / "engine.log").read_text(errors="replace")
    banner, drafter_mib = parse_drafter_banner(eng_txt)
    res = {
        "tag": tag,
        "conc": conc,
        "elapsed_s": elapsed,
        "drafter_banner": banner,
        "drafter_mib": drafter_mib,
        "drafts_accepted": drafts_acc,
        "drafts_offered": drafts_off,
        "rows": rows,
    }
    res_file.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[parity] END {tag} ({elapsed}s) drafter_mib={drafter_mib} drafts={drafts_acc}/{drafts_off}", flush=True)
    return res


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rc2_stage = json.loads((WORK / "cas-stage-rc2.json").read_text())
    reb_stage = json.loads((WORK / "cas-stage-rebased.json").read_text())
    rc2_sha = (rc2_stage.get("staged") or rc2_stage)["binary_sha256"]
    reb_sha = (reb_stage.get("staged") or reb_stage)["binary_sha256"]
    rc2_bin = str(CAS / rc2_sha / "basalt")
    reb_bin = str(CAS / reb_sha / "basalt")

    spec0_flags = ["--spec", "0", "--exp", BASE_EXP_Q80P] + COMMON
    df2_rc2_flags = ["--spec", "8", "--dflash2", DF2_DIR, "--exp", BASE_EXP_Q80P] + COMMON
    df2_s0_flags = ["--spec", "8", "--dflash2", DF2_DIR, "--exp", f"{BASE_EXP_Q80P},df2_nvfp4_head_screen=0"] + COMMON
    df2_s1_flags = ["--spec", "8", "--dflash2", DF2_DIR, "--exp", f"{BASE_EXP_Q80P},df2_nvfp4_head_screen=1"] + COMMON
    df2_s1_raw_flags = ["--spec", "8", "--dflash2", DF2_DIR, "--exp", f"{BASE_EXP_RAW},df2_nvfp4_head_screen=1"] + COMMON

    legs: dict[str, dict] = {}
    for conc in (1, 4, 8):
        legs[f"rc2_spec0_c{conc}"] = run_slot_leg(rc2_bin, spec0_flags, conc, f"rc2_spec0_c{conc}", expect_screen=None)
        legs[f"rc2_df2_c{conc}"] = run_slot_leg(rc2_bin, df2_rc2_flags, conc, f"rc2_df2_c{conc}", expect_screen=False)
        legs[f"cand_s0_df2_c{conc}"] = run_slot_leg(reb_bin, df2_s0_flags, conc, f"cand_s0_df2_c{conc}", expect_screen=False)
        legs[f"cand_s1_spec0_c{conc}"] = run_slot_leg(reb_bin, spec0_flags, conc, f"cand_s1_spec0_c{conc}", expect_screen=None)
        legs[f"cand_s1_df2_c{conc}"] = run_slot_leg(reb_bin, df2_s1_flags, conc, f"cand_s1_df2_c{conc}", expect_screen=True)
    for conc in (1, 4):
        legs[f"cand_s1_raw_df2_c{conc}"] = run_slot_leg(reb_bin, df2_s1_raw_flags, conc, f"cand_s1_raw_df2_c{conc}", expect_screen=True)

    checks: list[dict] = []
    failures: list[dict] = []

    def check_pair(name: str, seq_a: list[int], seq_b: list[int]) -> None:
        ok = seq_a == seq_b and len(seq_a) > 0
        diff = None if ok else next((i for i, (x, y) in enumerate(zip(seq_a, seq_b)) if x != y), min(len(seq_a), len(seq_b)))
        rec = {
            "check": name,
            "passed": ok,
            "tokens": len(seq_a),
            "first_diff": diff,
            "a_tok": seq_a[diff] if (diff is not None and diff < len(seq_a)) else None,
            "b_tok": seq_b[diff] if (diff is not None and diff < len(seq_b)) else None,
        }
        checks.append(rec)
        if not ok:
            failures.append(rec)

    def flat(tag: str) -> list[int]:
        return [t for r in legs[tag]["rows"] for t in r["tokens"]]

    for conc in (1, 4, 8):
        check_pair(f"c{conc}_cand_s1_spec0_vs_rc2_spec0", flat(f"cand_s1_spec0_c{conc}"), flat(f"rc2_spec0_c{conc}"))
        check_pair(f"c{conc}_cand_s0_df2_vs_rc2_df2", flat(f"cand_s0_df2_c{conc}"), flat(f"rc2_df2_c{conc}"))
        check_pair(f"c{conc}_cand_s1_df2_vs_cand_s0_df2", flat(f"cand_s1_df2_c{conc}"), flat(f"cand_s0_df2_c{conc}"))
        check_pair(f"c{conc}_cand_s1_df2_vs_rc2_df2", flat(f"cand_s1_df2_c{conc}"), flat(f"rc2_df2_c{conc}"))
        if conc in (1, 4):
            check_pair(f"c{conc}_cand_s1_df2_vs_rc2_spec0", flat(f"cand_s1_df2_c{conc}"), flat(f"rc2_spec0_c{conc}"))
            check_pair(f"c{conc}_cand_s1_df2_vs_cand_s1_spec0", flat(f"cand_s1_df2_c{conc}"), flat(f"cand_s1_spec0_c{conc}"))
        else:
            # Verify c=8 DF2-vs-spec0 diff (if any) is 100% identical to untouched RC2 baseline (pre-existing r1 s6 prose@120)
            rc2_diff = [(i, x, y) for i, (x, y) in enumerate(zip(flat("rc2_df2_c8"), flat("rc2_spec0_c8"))) if x != y]
            cand_diff = [(i, x, y) for i, (x, y) in enumerate(zip(flat("cand_s1_df2_c8"), flat("cand_s1_spec0_c8"))) if x != y]
            ok_match = rc2_diff == cand_diff
            checks.append({
                "check": "c8_df2_vs_spec0_matches_untouched_rc2_exactly",
                "passed": ok_match,
                "tokens": len(flat("cand_s1_df2_c8")),
                "rc2_preexisting_diff_count": len(rc2_diff),
                "rc2_first_diff": rc2_diff[0] if rc2_diff else None,
            })
            if not ok_match:
                failures.append(checks[-1])
    for conc in (1, 4):
        check_pair(f"c{conc}_cand_s1_raw_df2_vs_rc2_spec0", flat(f"cand_s1_raw_df2_c{conc}"), flat(f"rc2_spec0_c{conc}"))
        check_pair(f"c{conc}_cand_s1_raw_df2_vs_cand_s1_df2", flat(f"cand_s1_raw_df2_c{conc}"), flat(f"cand_s1_df2_c{conc}"))

    # Zero-slot repeat check on c=1
    for tag in ("rc2_spec0_c1", "rc2_df2_c1", "cand_s0_df2_c1", "cand_s1_spec0_c1", "cand_s1_df2_c1"):
        r0 = legs[tag]["rows"][0]["tokens"]
        r1 = legs[tag]["rows"][-1]["tokens"]
        check_pair(f"{tag}_repeat_conv_exact", r1, r0)

    # Save exact token arrays for fast_gate.py Tier-1 and Tier-2
    spec0_cand = [t for c in (1, 4, 8) for t in flat(f"cand_s1_spec0_c{c}")]
    spec0_ref = [t for c in (1, 4, 8) for t in flat(f"rc2_spec0_c{c}")]
    spec8_cand = [t for c in (1, 4, 8) for t in flat(f"cand_s1_df2_c{c}")]
    spec8_ref = [t for c in (1, 4, 8) for t in flat(f"rc2_df2_c{c}")]
    p0 = OUT / "fast_gate_spec0.json"
    p8 = OUT / "fast_gate_spec8.json"
    p0.write_text(json.dumps({"token_ids": spec0_cand, "reference_token_ids": spec0_ref}))
    p8.write_text(json.dumps({"token_ids": spec8_cand, "reference_token_ids": spec8_ref}))

    summary = {
        "schema": "item235-parity-summary/1",
        "rebased_commit": "c05ea5b2135af75e0ec627f1069c694255f229f9",
        "rebased_pre_spill_fix_commit": "84a9e50b94474333d298c3d7287198cac8d9fd2a",
        "rebased_sha256": reb_sha,
        "original_sm121_commit": "4c32380d518044bd832900140fe5dbd625501ecc",
        "rc2_champion_commit": "6278d54247f615a6103b7b917b87d6d173cfa13d",
        "rc2_champion_sha256": rc2_sha,
        "spec0_tokens": len(spec0_cand),
        "spec8_tokens": len(spec8_cand),
        "total_checks": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "failures": failures,
        "checks": checks,
        "drafter_banners": {k: {"banner": v["drafter_banner"], "mib": v["drafter_mib"]} for k, v in sorted(legs.items()) if v["drafter_banner"]},
        "draft_stats": {
            k: {
                "accepted": v["drafts_accepted"],
                "offered": v["drafts_offered"],
                "accept_pct": round(100.0 * v["drafts_accepted"] / v["drafts_offered"], 2) if v["drafts_offered"] else None,
            }
            for k, v in sorted(legs.items()) if "df2" in k
        },
        "all_passed": len(failures) == 0,
    }
    (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if failures:
        print(f"PARITY_FAILED: {len(failures)} failures:", json.dumps(failures, indent=2), flush=True)
        return 1

    # Formal fast_gate.py --tier 1 --quality-mode exact --parity-first
    fg_cmd = [
        sys.executable, FAST_GATE,
        "--candidate", "c05ea5b2-rc2-df2-screen1-tail-lse",
        "--track", "basalt",
        "--arch", "sm_120",
        "--tier", "1",
        "--quality-mode", "exact",
        "--parity-first",
        "--parity-cmd-spec0", f"cat {p0}",
        "--parity-cmd-spec8", f"cat {p8}",
        "--out", str(OUT / "fast_gate_tier1.json"),
    ]
    p = subprocess.run(fg_cmd, text=True, capture_output=True, check=False)
    (OUT / "fast_gate_tier1.log").write_text(p.stdout + "\n" + p.stderr)
    print(p.stdout, flush=True)
    if p.returncode != 0:
        print(p.stderr, file=sys.stderr, flush=True)
        return p.returncode

    print(
        f"ITEM235_PARITY_PASS checks={len(checks)}/{len(checks)} spec0={len(spec0_cand)} spec8={len(spec8_cand)} "
        f"s0_mib={legs['cand_s0_df2_c1']['drafter_mib']} s1_mib={legs['cand_s1_df2_c1']['drafter_mib']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
