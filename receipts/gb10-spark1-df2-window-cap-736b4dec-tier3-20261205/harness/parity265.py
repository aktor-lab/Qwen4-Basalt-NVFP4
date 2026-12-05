#!/usr/bin/env python3
"""Item #265 parity-first exact greedy gate on spark1 (GB10 sm_121a).

Candidate 736b4dec (CAS 1e374e56, sm_121 DF2 batch-window cap default-on) vs Unified RC2 6278d542 (CAS f9ed871f).

Usage: parity265.py <suite>
  cap16 : spec8  cand default  vs  parent + --exp df2_c4_cap=16   at c=1,4,8  + A/A c=4 (both sides)
  def8  : spec8  cand default  vs  parent default                 at c=1,8    (+ informational c=4, non-fatal)
  spec0 : spec0  cand          vs  parent                         at c=1,4,8  + A/A c=8 (both sides)
c=1: parent FRESH per prompt (clean oracle) vs cand sequential (conv, struct, prose, conv, struct) + zero-slot repeat identity.
c>=4: simultaneous cold BGEN, fresh server per side.
Fails fast (exit 1) on the first mismatching gated cell. Every engine session runs under memguard.sh 2.5 GiB / 4 s / 1.0 GiB hard.
"""
from __future__ import annotations
import json, re, subprocess, sys
from pathlib import Path

I = Path.home() / "qwen4-work/item265"
BASE_BIN = str((I / "bin/base/basalt").resolve())
CAND_BIN = str((I / "bin/cand/basalt").resolve())
MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
DF2 = "/home/lasse/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2"
PROF = str(I / "stage/src/data/profiles/qwen4exp-40x256.prof")
FIX_DIR = I / "stage/src/data/bench"
MEMGUARD = str(Path.home() / "qwen4-work/memguard.sh")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
PROMPTS = ("conv", "struct", "prose")
TOKENS = 128

SUITES = {
    #        mode     base exp extra          gated concs  info concs  A/A c
    "cap16": ("spec8", ",df2_c4_cap=16", (4, 8), (), 4),
    "def8": ("spec8", "", (8,), (4,), None),
    "spec0": ("spec0", "", (4, 8), (), 8),
}


def load_fixture(name: str) -> str:
    toks = [t.strip() for ln in (FIX_DIR / f"{name}.ids").read_text().splitlines() for t in ln.split(",") if t.strip()]
    return ",".join(toks)


def flags(mode: str, max_running: int, exp: str) -> list[str]:
    f = ["--serve", "--model", MODEL, "--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
         "--deterministic-parity", "--max-running", str(max_running), "--max-context", "8848",
         "--expert-cache", "10240", "--expert-profile", PROF, "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
         "--suffix-draft", "0", "--exp", exp]
    return f + (["--spec", "0"] if mode == "spec0" else ["--spec", "8", "--dflash2", DF2])


def session(name: str, bin_path: str, mode: str, max_running: int, exp: str, commands: list[str], log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    err_path = log_dir / f"{name}.err"
    argv = [bin_path, *flags(mode, max_running, exp)]
    (log_dir / f"{name}.argv.json").write_text(json.dumps(argv) + "\n")
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=open(err_path, "w"), text=True, bufsize=1, start_new_session=True)
    gdir = I / "guard"; gdir.mkdir(parents=True, exist_ok=True)
    gpid = gdir / f"{name}.guard.pid"
    subprocess.run(["bash", MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(gdir / f"{name}.guard.log"), str(gpid), "4", "1.0"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    gens, bgens = [], []
    try:
        for line in proc.stdout:
            if line.startswith("READY"):
                break
        else:
            raise RuntimeError(f"{name}: engine did not become READY (see {err_path})")
        for c in commands:
            if c.startswith("GEN "):
                proc.stdin.write(c + "\n"); proc.stdin.flush()
                got = []
                for line in proc.stdout:
                    if line.startswith("T "):
                        got.append(int(line.split()[1]))
                    elif line.startswith("DONE"):
                        break
                    elif line.startswith("ERR"):
                        raise RuntimeError(f"{name}: {line.strip()}")
                gens.append(got)
            else:  # BGEN_ROUND <n> <slot>:<max_new>:<ids> || ...
                _, rest = c.split(" ", 1)
                _, blob = rest.split(" ", 1)
                jobs = [(int(s), int(mn), ids) for s, mn, ids in (it.split(":", 2) for it in blob.split(" || "))]
                toks = {b: [] for b, _, _ in jobs}
                live: set[int] = set()
                pending = [b for b, _, _ in jobs]
                for b, mn, ids in jobs:
                    proc.stdin.write(f"BGEN {b} {mn} {ids}\n")
                proc.stdin.flush()
                while pending or live:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError(f"{name}: EOF (pending={pending}, live={sorted(live)})")
                    f = line.split()
                    if not f:
                        continue
                    if f[0] == "T" and pending:
                        toks[pending[0]].append(int(f[1]))
                    elif f[0] == "BT":
                        toks[int(f[1])].extend(int(x) for x in f[2:])
                    elif f[0] == "BDONE":
                        live.discard(int(f[1]))
                    elif f[0] == "BADM":
                        b = int(f[1])
                        if b in pending:
                            pending.remove(b)
                        if f[2] != "0":
                            live.add(b)
                    elif f[0] in ("ERR", "BERR"):
                        raise RuntimeError(f"{name}: {line.strip()}")
                bgens.append(toks)
        proc.stdin.write("QUIT\n"); proc.stdin.flush()
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        subprocess.run(["bash", MEMGUARD, "stop", str(gpid)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    err = err_path.read_text(errors="replace")
    acc = off = 0
    for m in re.finditer(r"drafts:\s*(\d+)/(\d+)", err):
        acc += int(m.group(1)); off += int(m.group(2))
    return bgens, gens, {"drafts_acc": acc, "drafts_off": off, "rc": proc.returncode}


def first_diff(a, b):
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def bgen_cmd(c: int, fix: dict) -> str:
    return f"BGEN_ROUND {c} " + " || ".join(f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(c))


def main() -> int:
    suite = sys.argv[1]
    mode, base_extra, gated, info, aa_c = SUITES[suite]
    base_exp, cand_exp = EXP + base_extra, EXP
    out = I / "parity" / suite
    out.mkdir(parents=True, exist_ok=True)
    summ = out / "summary.json"
    if summ.exists() and json.loads(summ.read_text()).get("pass"):
        print(f"parity {suite}: cached PASS"); return 0
    logs = out / "logs"
    fix = {p: load_fixture(p) for p in PROMPTS}
    ref, cand = [], []
    det: dict = {"suite": suite, "mode": mode, "binaries": {"base": BASE_BIN, "cand": CAND_BIN},
                 "exp": {"base": base_exp, "cand": cand_exp}, "tokens_per_stream": TOKENS, "cells": {}, "info_cells": {}}

    def finish(ok: bool, why: str | None = None) -> int:
        det["pass"] = ok
        det["fail_reason"] = why
        det["total_tokens"] = len(cand)
        det["matched_tokens"] = sum(1 for x, y in zip(ref, cand) if x == y)
        det["token_ids"] = cand
        det["reference_token_ids"] = ref
        summ.write_text(json.dumps(det, indent=2) + "\n")
        print(f"parity {suite}: {'PASS' if ok else 'FAIL'} {det['matched_tokens']}/{len(cand)} {why or ''}", flush=True)
        return 0 if ok else 1

    # c=1
    base_fresh = {}
    for p in PROMPTS:
        _, g, _ = session(f"{suite}_base_c1_{p}", BASE_BIN, mode, 1, base_exp, [f"GEN {TOKENS} temperature=0 {fix[p]}"], logs)
        base_fresh[p] = g[0]
    seq = ["conv", "struct", "prose", "conv", "struct"]
    _, cs, cm = session(f"{suite}_cand_c1_seq", CAND_BIN, mode, 1, cand_exp, [f"GEN {TOKENS} temperature=0 {fix[p]}" for p in seq], logs)
    diffs = {}
    for i, p in enumerate(seq):
        ref.extend(base_fresh[p]); cand.extend(cs[i])
        d = first_diff(base_fresh[p], cs[i])
        if d is not None:
            diffs[f"{p}#{i}"] = d
    det["cells"]["c1"] = {"streams": 5, "tokens": 5 * TOKENS, "exact": not diffs, "diffs": diffs,
                          "zero_slot_repeat_exact": cs[0] == cs[3] and cs[1] == cs[4], "cand_meta": cm}
    print(f"[{suite}] c1 exact={not diffs}", flush=True)
    if diffs or not det["cells"]["c1"]["zero_slot_repeat_exact"]:
        return finish(False, "c1 mismatch")

    first = {}
    for c in gated:
        cmd = bgen_cmd(c, fix)
        bb, _, mb = session(f"{suite}_base_c{c}", BASE_BIN, mode, c, base_exp, [cmd], logs)
        bc, _, mc = session(f"{suite}_cand_c{c}", CAND_BIN, mode, c, cand_exp, [cmd], logs)
        rb, rc = bb[0], bc[0]
        first[c] = {"base": rb, "cand": rc, "cmd": cmd}
        diffs = {}
        for s in range(c):
            ref.extend(rb[s]); cand.extend(rc[s])
            d = first_diff(rb[s], rc[s])
            if d is not None:
                diffs[f"slot_{s}"] = d
        det["cells"][f"c{c}"] = {"streams": c, "tokens": c * TOKENS, "exact": not diffs, "diffs": diffs,
                                 "base_meta": mb, "cand_meta": mc}
        print(f"[{suite}] c{c} exact={not diffs} drafts base {mb['drafts_acc']}/{mb['drafts_off']} cand {mc['drafts_acc']}/{mc['drafts_off']}", flush=True)
        if diffs:
            return finish(False, f"c{c} mismatch")

    for c in info:  # informational only (non-fatal): parent default vs cand default at the capped cell
        cmd = bgen_cmd(c, fix)
        bb, _, mb = session(f"{suite}_base_c{c}_info", BASE_BIN, mode, c, base_exp, [cmd], logs)
        bc, _, mc = session(f"{suite}_cand_c{c}_info", CAND_BIN, mode, c, cand_exp, [cmd], logs)
        diffs = {f"slot_{s}": first_diff(bb[0][s], bc[0][s]) for s in range(c) if first_diff(bb[0][s], bc[0][s]) is not None}
        det["info_cells"][f"c{c}"] = {"streams": c, "tokens": c * TOKENS, "exact": not diffs, "diffs": diffs,
                                      "matched": sum(1 for s in range(c) for x, y in zip(bb[0][s], bc[0][s]) if x == y),
                                      "base_meta": mb, "cand_meta": mc, "cand_token_ids": [bc[0][s] for s in range(c)]}
        print(f"[{suite}] INFO c{c} exact={not diffs}", flush=True)

    if aa_c:
        aa = {}
        for side, binp, exp in (("base", BASE_BIN, base_exp), ("cand", CAND_BIN, cand_exp)):
            b, _, _ = session(f"{suite}_{side}_c{aa_c}_aa", binp, mode, aa_c, exp, [first[aa_c]["cmd"]], logs)
            aa[side] = {f"slot_{s}": first_diff(first[aa_c][side][s], b[0][s]) for s in range(aa_c)
                        if first_diff(first[aa_c][side][s], b[0][s]) is not None}
        det[f"aa_c{aa_c}"] = {"tokens_per_side": aa_c * TOKENS, "base_exact": not aa["base"], "cand_exact": not aa["cand"], "diffs": aa}
        print(f"[{suite}] A/A c{aa_c} base={not aa['base']} cand={not aa['cand']}", flush=True)
        if aa["base"] or aa["cand"]:
            return finish(False, f"A/A c{aa_c} not reproducible")
    return finish(True)


if __name__ == "__main__":
    sys.exit(main())
