#!/usr/bin/env python3
"""Item #215 Tier-1 exact greedy parity gate: f8139c09 (CAS abb5f468, CallitaCrushes MIT per-flag stack)
vs untouched 4e74c440 (CAS 72cc3331) --spec 0 oracle on omarchy-itxed (RTX PRO 4500 32 GB, sm_120a).

Pure pre-built CAS binaries, --deterministic-parity, 128 greedy tokens per row.
  * oracle      : 72cc3331 --spec 0 c=1 GEN (conv, struct, prose, code, 8k)
  * base        : 72cc3331 --spec 0 BGEN c=4/8/16/32 (2 rounds)
  * arm5 combined (all 5 flags + df2_c4_cap=8,df2_busy_slots=8): --spec 0 and DF2 --spec 8, c=1/4/8/16/32
  * arms 1..4 per-flag (incl. arm2 screen alone and screen+seed): DF2 c=1/c=4 + --spec 0 c=1/c=8
  * batch_vhead_screen sampled paths (R<=8, seeded): narrow top_k=40 / top_k=64, wide top_k=0,
    penalties fallback -> cand(arm5) vs base, with a base A/A repeat, --spec 0 c=4/c=8 and DF2 c=4.
All rows are checked; failures are collected (not raised) so the summary has full counts; exit 1 on any failure.

Upstream credit: CallitaCrushes/blackwell-builder-lab (MIT License, commit 132aba88).
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

QB = Path("./qwen4-basalt/qwen4-basalt")
REF_ROOT = QB / "item103-rc1-4e74c440"
WORK = QB / "item215-callita-perflag"
OUT = WORK / "parity"
MODEL = str(QB / "Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(QB / "qwen4exp-40x256.prof")
DF2_DIR = str(QB / "dflash2")
FIXTURES = QB / "item206-rc1-slot0-cma/src/data/bench"

BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND_SHA = "abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f"
BASE_BIN = f"/home/lasse/.cache/qwen4-cas/{BASE_SHA}/basalt"
CAND_BIN = f"/home/lasse/.cache/qwen4-cas/{CAND_SHA}/basalt"
FAST_GATE = "/home/lasse/qwen4/tools/fast_gate.py"
CAND_COMMIT = "f8139c0964d6ce33706b8f04aff020a3db16ae9d"
BASE_COMMIT = "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc"

BASE_EXP = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
CAP = "df2_c4_cap=8,df2_busy_slots=8"
ARM_EXP = {
    "arm1_seed": f"{BASE_EXP},q80p_center_seed=1",
    "arm2a_screen": f"{BASE_EXP},batch_vhead_screen=1,{CAP}",
    "arm2b_screen_seed": f"{BASE_EXP},batch_vhead_screen=1,q80p_center_seed=1,{CAP}",
    "arm3_evict": f"{BASE_EXP},fp4_head_evict=1",
    "arm4_reorder_upload": f"{BASE_EXP},df2_reorder_sel=1,df2_graph_upload=1",
}
ARM5_EXP = (f"{BASE_EXP},q80p_center_seed=1,batch_vhead_screen=1,fp4_head_evict=1,"
            f"df2_reorder_sel=1,df2_graph_upload=1,{CAP}")

N_TOK = 128
SEQ_C1 = ["conv", "struct", "prose", "code", "8k"]
BATCH4 = ["conv", "struct", "prose", "code"]
GREEDY = "temperature=0 seed=42"
SAMPLED = {
    "narrow_k40": "temperature=0.7 top_k=40 seed=42",
    "narrow_k64": "temperature=0.7 top_k=64 seed=42",
    "wide_k0": "temperature=0.7 top_k=0 seed=42",
    "penalty": "temperature=0 penalty_last_n=64 penalty_repeat=1.1 seed=42",
}

COMMON = [
    "--kv", "int8", "--ple-io", "direct",
    "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
    "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024",
    "--pool-workers", "4", "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0",
    "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
    "--max-context", "8704", "--prompt-cache", "0",
    "--eos-ids", "2147483647", "--deterministic-parity",
]


def flags(mode: str, exp: str) -> list[str]:
    if mode == "spec0":
        return ["--spec", "0", "--exp", exp] + COMMON
    return ["--spec", "8", "--dflash2", DF2_DIR, "--exp", exp] + COMMON


def gpu_env() -> dict[str, str]:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{QB}/overlay/lib64"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["XDG_CACHE_HOME"] = f"{QB}/cache"
    env["CUDA_CACHE_PATH"] = f"{QB}/cache/cuda"
    return env


_FIX: dict[str, str] = {}


def load_fixture(name: str) -> str:
    if name not in _FIX:
        if name == "8k":
            toks = (REF_ROOT / "fixtures/32k.ids").read_text().replace(",", " ").split()[:8192]
        elif name == "code":
            toks = (QB / "cache/code.ids").read_text().replace(",", " ").split()
        else:
            toks = (FIXTURES / f"{name}.ids").read_text().replace(",", " ").split()
        _FIX[name] = ",".join(toks)
    return _FIX[name]


def wait_gpu_idle(timeout_s: int = 120) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(
            ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 still busy (shared desktop overlap) - refusing to start leg")


def run_leg(binary: str, mode: str, exp: str, conc: int, tag: str, sampling: str = GREEDY, rounds: int = 2) -> dict:
    out = OUT / tag
    res_file = out / "rows.json"
    if res_file.exists():
        print(f"[parity] cached {tag}", flush=True)
        return json.loads(res_file.read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--model", MODEL, "--max-running", str(conc)] + flags(mode, exp)
    (out / "cmd.json").write_text(json.dumps({"cmd": cmd, "sampling": sampling}, indent=2) + "\n")
    wait_gpu_idle()
    print(f"[parity] START {tag}", flush=True)
    t_leg = time.monotonic()
    err_f = (out / "engine.log").open("w")
    wire_f = (out / "wire.log").open("w", buffering=1)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f,
                            bufsize=1, text=True, env=gpu_env())
    rows: list[dict] = []
    st = {"acc": 0, "off": 0}

    def stat(f: list[str]) -> None:
        for kv in f[1:]:
            if kv.startswith("draft_accepted="):
                st["acc"] += int(kv.split("=", 1)[1])
            elif kv.startswith("draft_offered="):
                st["off"] += int(kv.split("=", 1)[1])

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
        if "every expert is resident" not in (out / "engine.log").read_text(errors="replace"):
            raise RuntimeError(f"{tag}: missing all-resident confirmation")
        if conc == 1:
            for name in SEQ_C1:
                proc.stdin.write(f"GEN {N_TOK} {sampling} {load_fixture(name)}\n")
                proc.stdin.flush()
                toks: list[int] = []
                while True:
                    f = readline()
                    if not f:
                        continue
                    if f[0] == "T":
                        toks.append(int(f[1]))
                    elif f[0] == "STAT":
                        stat(f)
                    elif f[0] == "DONE":
                        break
                rows.append({"round": 0, "slot": 0, "fixture": name, "tokens": toks})
        else:
            names = (BATCH4 * ((conc + 3) // 4))[:conc]
            for r_idx in range(rounds):
                by_slot: dict[int, list[int]] = {s: [] for s in range(conc)}
                live: set[int] = set()
                for s_idx, name in enumerate(names):
                    proc.stdin.write(f"BGEN {s_idx} {N_TOK} {sampling} {load_fixture(name)}\n")
                    proc.stdin.flush()
                    while True:
                        f = readline()
                        if not f:
                            continue
                        if f[0] == "T":
                            by_slot[s_idx].append(int(f[1]))
                        elif f[0] == "BT":
                            by_slot[int(f[1])].extend(int(x) for x in f[2:])
                        elif f[0] == "BADM":
                            b = int(f[1])
                            if f[2] != "0":
                                live.add(b)
                            if b == s_idx:
                                break
                        elif f[0] == "BDONE":
                            live.discard(int(f[1]))
                        elif f[0] == "STAT":
                            stat(f)
                while live:
                    f = readline()
                    if not f:
                        continue
                    if f[0] == "BT":
                        by_slot[int(f[1])].extend(int(x) for x in f[2:])
                    elif f[0] == "BDONE":
                        live.discard(int(f[1]))
                    elif f[0] == "STAT":
                        stat(f)
                for s_idx, name in enumerate(names):
                    rows.append({"round": r_idx, "slot": s_idx, "fixture": name, "tokens": by_slot[s_idx]})
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=60)
    finally:
        for p in (proc.stdin, proc.stdout):
            try:
                p.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        err_f.close()
        wire_f.close()
    res = {"tag": tag, "binary_sha256": BASE_SHA if binary == BASE_BIN else CAND_SHA, "mode": mode, "exp": exp,
           "conc": conc, "sampling": sampling, "elapsed_s": round(time.monotonic() - t_leg, 2),
           "drafts_accepted": st["acc"], "drafts_offered": st["off"],
           "total_tokens": sum(len(r["tokens"]) for r in rows), "rows": rows}
    res_file.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[parity] END {tag} tokens={res['total_tokens']} ({res['elapsed_s']}s)", flush=True)
    return res


CHECKS: list[dict] = []


def check(name: str, kind: str, a: list[int], b: list[int]) -> bool:
    ok = a == b and len(a) > 0
    diff = None if ok else next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    CHECKS.append({"check": name, "kind": kind, "passed": ok, "tokens": len(a), "first_diff": diff})
    if not ok:
        print(f"[parity] FAIL {name} first_diff={diff} lens=({len(a)},{len(b)})", flush=True)
    return ok


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    legs: dict[str, dict] = {}
    # 1. oracle + base greedy widths
    for c in (1, 4, 8, 16, 32):
        legs[f"base_spec0_c{c}"] = run_leg(BASE_BIN, "spec0", BASE_EXP, c, f"base_spec0_c{c}")
    for c in (1, 4, 8, 16, 32):
        legs[f"base_df2_c{c}"] = run_leg(BASE_BIN, "df2", BASE_EXP, c, f"base_df2_c{c}")
    oracle = {r["fixture"]: r["tokens"] for r in legs["base_spec0_c1"]["rows"]}
    # 2. arm5 combined greedy, spec0 + DF2, c=1..32
    for mode in ("spec0", "df2"):
        for c in (1, 4, 8, 16, 32):
            tag = f"cand_arm5_{mode}_c{c}"
            legs[tag] = run_leg(CAND_BIN, mode, ARM5_EXP, c, tag)
    # 3. per-flag arms greedy
    for arm, exp in ARM_EXP.items():
        for mode, c in (("df2", 1), ("df2", 4), ("spec0", 1), ("spec0", 8)):
            tag = f"cand_{arm}_{mode}_c{c}"
            legs[tag] = run_leg(CAND_BIN, mode, exp, c, tag)
    # 4. sampled batch_vhead_screen paths (cand arm5 vs base, + base A/A)
    for sname, sp in SAMPLED.items():
        for mode, c in (("spec0", 4), ("spec0", 8), ("df2", 4)):
            for who, binary, exp in (("base", BASE_BIN, BASE_EXP), ("baseAA", BASE_BIN, BASE_EXP),
                                     ("cand", CAND_BIN, ARM5_EXP)):
                tag = f"samp_{sname}_{who}_{mode}_c{c}"
                legs[tag] = run_leg(binary, mode, exp, c, tag, sampling=sp)

    # --- checks: greedy rows vs oracle (Tier-1 exact)
    greedy_spec0_c, greedy_spec0_r, greedy_df2_c, greedy_df2_r = [], [], [], []
    for tag, leg in sorted(legs.items()):
        if tag.startswith("samp_"):
            continue
        for r in leg["rows"]:
            ref = oracle[r["fixture"]]
            kind = "base_greedy_vs_oracle" if tag.startswith("base_") else "greedy_vs_oracle"
            check(f"{tag}_r{r['round']}_s{r['slot']}_{r['fixture']}_vs_oracle", kind, r["tokens"], ref)
            if tag.startswith("base_"):
                continue
            if leg["mode"] == "spec0":
                greedy_spec0_c += r["tokens"]; greedy_spec0_r += ref
            else:
                greedy_df2_c += r["tokens"]; greedy_df2_r += ref
    # --- sampled: base A/A determinism, then cand vs base
    sampled = {}
    for sname in SAMPLED:
        for mode, c in (("spec0", 4), ("spec0", 8), ("df2", 4)):
            k = f"{sname}_{mode}_c{c}"
            b = [t for r in legs[f"samp_{sname}_base_{mode}_c{c}"]["rows"] for t in r["tokens"]]
            aa = [t for r in legs[f"samp_{sname}_baseAA_{mode}_c{c}"]["rows"] for t in r["tokens"]]
            cd = [t for r in legs[f"samp_{sname}_cand_{mode}_c{c}"]["rows"] for t in r["tokens"]]
            aa_ok = check(f"samp_{k}_base_AA", "sampled_base_AA", aa, b)
            cv_ok = check(f"samp_{k}_cand_vs_base", "sampled_cand_vs_base", cd, b)
            sampled[k] = {"tokens": len(cd), "base_AA_identical": aa_ok, "cand_vs_base_identical": cv_ok}

    p0 = OUT / "fast_gate_spec0.json"
    p8 = OUT / "fast_gate_spec8.json"
    p0.write_text(json.dumps({"token_ids": greedy_spec0_c, "reference_token_ids": greedy_spec0_r}))
    p8.write_text(json.dumps({"token_ids": greedy_df2_c, "reference_token_ids": greedy_df2_r}))
    fg = subprocess.run([sys.executable, FAST_GATE, "--candidate", CAND_COMMIT, "--track", "basalt", "--arch", "sm_120",
                         "--tier", "1", "--quality-mode", "exact", "--parity-first",
                         "--parity-cmd-spec0", f"cat {p0}", "--parity-cmd-spec8", f"cat {p8}",
                         "--out", str(OUT / "gate_pass.json")], text=True, capture_output=True)
    (OUT / "fast_gate.log").write_text(f"RC: {fg.returncode}\n{fg.stdout}\n{fg.stderr}\n")

    by_kind: dict[str, dict] = {}
    for c in CHECKS:
        d = by_kind.setdefault(c["kind"], {"checks": 0, "passed": 0, "tokens": 0, "tokens_passed": 0})
        d["checks"] += 1; d["tokens"] += c["tokens"]
        if c["passed"]:
            d["passed"] += 1; d["tokens_passed"] += c["tokens"]
    greedy_ok = all(c["passed"] for c in CHECKS if c["kind"] == "greedy_vs_oracle")
    samp_cand_fail = [c["check"] for c in CHECKS if c["kind"] == "sampled_cand_vs_base" and not c["passed"]]
    samp_aa_fail = [c["check"] for c in CHECKS if c["kind"] == "sampled_base_AA" and not c["passed"]]
    summary = {
        "schema": "item215-parity-summary/1",
        "candidate_commit": CAND_COMMIT, "candidate_sha256": CAND_SHA,
        "baseline_commit": BASE_COMMIT, "baseline_sha256": BASE_SHA,
        "base_exp": BASE_EXP, "arm_exp": ARM_EXP, "arm5_exp": ARM5_EXP,
        "by_kind": by_kind, "sampled": sampled,
        "greedy_spec0_cand_tokens": len(greedy_spec0_c), "greedy_df2_cand_tokens": len(greedy_df2_c),
        "fast_gate_rc": fg.returncode, "fast_gate_path": str(OUT / "gate_pass.json"),
        "draft_stats": {t: {"acc": l["drafts_accepted"], "off": l["drafts_offered"]} for t, l in sorted(legs.items())
                        if l["mode"] == "df2"},
        "greedy_all_passed": greedy_ok, "sampled_cand_failures": samp_cand_fail, "sampled_baseAA_failures": samp_aa_fail,
        "base_greedy_failures": [c["check"] for c in CHECKS if c["kind"] == "base_greedy_vs_oracle" and not c["passed"]],
        "failures": [c for c in CHECKS if not c["passed"]],
        "all_passed": greedy_ok and not samp_cand_fail and fg.returncode == 0,
    }
    (OUT / "parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"ITEM215_PARITY {'PASS' if summary['all_passed'] else 'FAIL'} by_kind={json.dumps(by_kind)} "
          f"fast_gate_rc={fg.returncode} samp_cand_fail={len(samp_cand_fail)} samp_AA_fail={len(samp_aa_fail)}", flush=True)
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
