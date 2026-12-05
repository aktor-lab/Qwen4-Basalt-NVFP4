#!/usr/bin/env python3
"""Item #277 parity-first exact greedy gate on spark1 (GB10 sm_121a).

Candidate cea5baa9 (CAS c891d264: d72817f5 c=8 DF2-NVFP4 exactness fix + d3ddafb4 auto-DF2 default)
vs Unified RC2 6278d542 (CAS 45dcccab, matched toolchain, same spark-2 build as Item #257).

Modes (every session: --serve --deterministic-parity --exp EXP, 128 greedy tokens per stream):
  spec0    : bundled-DF2 pack (jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e), --spec 0 (Plain)          [reference]
  nvfp4    : bundled-DF2 pack, --drafter dflash2-nvfp4 (Item #253/#257 bgen8 path)
  auto     : bundled-DF2 pack, no --spec/--drafter/--dflash2 (cea5baa9 auto-DF2 default)
  spec0rel : release-contract pack (ABBA pack), --spec 0
  df2rel   : release-contract pack, --spec 8 --dflash2 <RadixArk dir> (ABBA DFlash2 flags; graphed NVFP4 DF2 engine)

Phases (stage name = argv[1]):
  cand  : GATED, fail fast. For each cand mode at c=1 (5 sequential GENs: conv,struct,prose,conv,struct), c=4, c=8 (BGEN):
          every mode == cand spec0 token IDs (c=8 nvfp4 vs spec0 is the bgen8 gate), zero-slot repeat exact,
          A/A c=8 (spec0, nvfp4, df2) exact, auto mode drafts > 0 with the NVFP4 DFlash 2 drafter.
  rc2   : cand vs RC2 6278d542 per (mode, c) for spec0/df2/nvfp4, plus RC2's own nvfp4-vs-spec0 consistency.
          Recorded in full; the verdict is computed in summary (see RESULTS.md for the gating rule).
Every engine session runs under memguard.sh 2.5 GiB / 4 s / 1.0 GiB hard.
"""
from __future__ import annotations
import json, re, subprocess, sys
from pathlib import Path

I = Path.home() / "qwen4-work/item277"
BASE_BIN = str((I / "bin/base/basalt").resolve())
CAND_BIN = str((I / "bin/cand/basalt").resolve())
MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"  # release-contract pack (no dflash2 section)
PACK = str(I / "packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt")  # jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e, bundled dflash2 section
DF2 = "/home/lasse/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2"
SRC = Path.home() / "qwen4-work/item265/stage/src"
PROF = str(SRC / "data/profiles/qwen4exp-40x256.prof")
FIX_DIR = SRC / "data/bench"
MEMGUARD = str(Path.home() / "qwen4-work/memguard.sh")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
PROMPTS = ("conv", "struct", "prose")
SEQ = ["conv", "struct", "prose", "conv", "struct"]
TOKENS = 128
# mode -> (pack, flags). *rel = release-contract pack (ABBA pack); others = bundled-DF2 pack.
MODES = {"spec0": (PACK, ["--spec", "0"]), "nvfp4": (PACK, ["--drafter", "dflash2-nvfp4"]), "auto": (PACK, []),
         "spec0rel": (MODEL, ["--spec", "0"]), "df2rel": (MODEL, ["--spec", "8", "--dflash2", DF2])}


def load_fixture(name: str) -> str:
    toks = [t.strip() for ln in (FIX_DIR / f"{name}.ids").read_text().splitlines() for t in ln.split(",") if t.strip()]
    return ",".join(toks)


def flags(mode: str, max_running: int) -> list[str]:
    pack, mflags = MODES[mode]
    return ["--serve", "--model", pack, "--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
            "--deterministic-parity", "--max-running", str(max_running), "--max-context", "8848",
            "--expert-cache", "10240", "--expert-profile", PROF, "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
            "--suffix-draft", "0", "--exp", EXP] + mflags


def session(name: str, bin_path: str, mode: str, max_running: int, commands: list[str], log_dir: Path):
    log_dir.mkdir(parents=True, exist_ok=True)
    err_path = log_dir / f"{name}.err"
    argv = [bin_path, *flags(mode, max_running)]
    (log_dir / f"{name}.argv.json").write_text(json.dumps(argv) + "\n")
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=open(err_path, "w"), text=True, bufsize=1, start_new_session=True)
    gdir = I / "guard"; gdir.mkdir(parents=True, exist_ok=True)
    gpid = gdir / f"{name}.guard.pid"
    subprocess.run(["bash", MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(gdir / f"{name}.guard.log"), str(gpid), "4", "1.0"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(I / "parity" / "memguard_sessions.log", "a") as f:
        f.write(f"{name} pid={proc.pid}\n")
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
                bgens.append([toks[b] for b in sorted(toks)])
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
    for m in re.finditer(r"drafts accepted (\d+) of (\d+)", err):
        acc += int(m.group(1)); off += int(m.group(2))
    drafter_lines = sorted({ln.strip() for ln in err.splitlines() if re.search(r"drafter|DFlash|dflash", ln)})[:12]
    return bgens, gens, {"drafts_acc": acc, "drafts_off": off, "rc": proc.returncode, "drafter_lines": drafter_lines}


def first_diff(a, b):
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def bgen_cmd(c: int, fix: dict) -> str:
    return f"BGEN_ROUND {c} " + " || ".join(f"{s}:{TOKENS}:{fix[PROMPTS[s % 3]]}" for s in range(c))


def run_side(tag: str, binp: str, mode: str, fix: dict, logs: Path) -> dict:
    """Streams for one (binary, mode): c1 = 5 sequential GENs on one process, c4/c8 = one cold BGEN round each."""
    _, g, m1 = session(f"{tag}_{mode}_c1", binp, mode, 1, [f"GEN {TOKENS} temperature=0 {fix[p]}" for p in SEQ], logs)
    out = {"c1": g, "meta": {"c1": m1}}
    for c in (4, 8):
        b, _, mc = session(f"{tag}_{mode}_c{c}", binp, mode, c, [bgen_cmd(c, fix)], logs)
        out[f"c{c}"] = b[0]; out["meta"][f"c{c}"] = mc
    return out


def compare(ref: dict, got: dict) -> dict:
    cells = {}
    for c in ("c1", "c4", "c8"):
        diffs = {f"s{i}": d for i, (x, y) in enumerate(zip(ref[c], got[c])) if (d := first_diff(x, y)) is not None}
        n = sum(len(x) for x in got[c])
        matched = sum(1 for x, y in zip(ref[c], got[c]) for p, q in zip(x, y) if p == q)
        cells[c] = {"exact": not diffs and len(ref[c]) == len(got[c]), "diffs": diffs, "tokens": n, "matched": matched}
    return cells


def save(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main() -> int:
    phase = sys.argv[1]
    out = I / "parity" / phase
    out.mkdir(parents=True, exist_ok=True)
    summ = out / "summary.json"
    if summ.exists() and json.loads(summ.read_text()).get("done"):
        print(f"parity {phase}: cached {json.loads(summ.read_text()).get('pass')}"); return 0 if json.loads(summ.read_text()).get("pass") else 1
    logs = out / "logs"
    fix = {p: load_fixture(p) for p in PROMPTS}
    det: dict = {"phase": phase, "binaries": {"base": BASE_BIN, "cand": CAND_BIN}, "exp": EXP, "tokens_per_stream": TOKENS,
                 "c1_sequence": SEQ, "bgen_slot_prompts": "slot s -> (conv,struct,prose)[s % 3]"}

    def finish(ok: bool, why: str | None = None) -> int:
        det["pass"], det["fail_reason"], det["done"] = ok, why, True
        save(summ, det)
        print(f"parity {phase}: {'PASS' if ok else 'FAIL'} {why or ''}", flush=True)
        return 0 if ok else 1

    if phase == "cand":
        streams = {}
        streams["spec0"] = run_side("cand", CAND_BIN, "spec0", fix, logs)
        ref = streams["spec0"]
        rep = ref["c1"][0] == ref["c1"][3] and ref["c1"][1] == ref["c1"][4]
        det["spec0_zero_slot_repeat_exact"] = rep
        if not rep:
            det["streams"] = streams; return finish(False, "cand spec0 c1 zero-slot repeat mismatch")
        det["cells"] = {}
        # Each drafted mode is gated against --spec 0 on the SAME pack (the two packs are different target files).
        for mode, rmode in (("nvfp4", "spec0"), ("spec0rel", None), ("df2rel", "spec0rel"), ("auto", "spec0")):  # nvfp4 c8 = bgen8 gate
            s = run_side("cand", CAND_BIN, mode, fix, logs)
            streams[mode] = s
            if rmode is None:
                r = s["c1"]
                det["spec0rel_zero_slot_repeat_exact"] = r[0] == r[3] and r[1] == r[4]
                det["info_cross_pack_spec0rel_vs_spec0"] = compare(ref, s)
                if not det["spec0rel_zero_slot_repeat_exact"]:
                    det["streams"] = streams; return finish(False, "cand spec0rel c1 zero-slot repeat mismatch")
                continue
            cells = compare(streams[rmode], s)
            det["cells"][f"{mode}_vs_{rmode}"] = cells
            for c in ("c1", "c4", "c8"):
                m = s["meta"][c]
                print(f"[cand] {mode} {c} == {rmode}: {cells[c]['exact']} ({cells[c]['matched']}/{cells[c]['tokens']}) drafts {m['drafts_acc']}/{m['drafts_off']}", flush=True)
            if not all(v["exact"] for v in cells.values()):
                det["streams"] = streams; return finish(False, f"cand {mode} != {rmode} {[c for c, v in cells.items() if not v['exact']]}")
        # auto-DF2 activation: drafter line names the NVFP4 DFlash 2 engine and c1 drafts > 0
        a1 = streams["auto"]["meta"]["c1"]
        n1 = streams["nvfp4"]["meta"]["c1"]
        det["auto_activation"] = {"auto_c1_drafts": f"{a1['drafts_acc']}/{a1['drafts_off']}", "nvfp4_c1_drafts": f"{n1['drafts_acc']}/{n1['drafts_off']}",
                                  "auto_drafter_lines": a1["drafter_lines"], "nvfp4_drafter_lines": n1["drafter_lines"],
                                  "active": a1["drafts_off"] > 0 and any(re.search(r"DFlash ?2", l) for l in a1["drafter_lines"])}
        print(f"[cand] auto activation: {det['auto_activation']['active']} drafts {det['auto_activation']['auto_c1_drafts']}", flush=True)
        # bgen8 batch invariance info: each c8 row vs the c1 solo stream of the same prompt (informational)
        solo = {p: ref["c1"][SEQ.index(p)] for p in PROMPTS}
        det["info_bgen_vs_solo"] = {c: {f"s{i}": first_diff(solo[PROMPTS[i % 3]], row) for i, row in enumerate(ref[c])} for c in ("c4", "c8")}
        # A/A c=8 on spec0, nvfp4 and df2
        det["aa_c8"] = {}
        for mode in ("spec0", "nvfp4", "df2rel"):
            b, _, _ = session(f"cand_{mode}_c8_aa", CAND_BIN, mode, 8, [bgen_cmd(8, fix)], logs)
            d = {f"s{i}": x for i, (r, g) in enumerate(zip(streams[mode]["c8"], b[0])) if (x := first_diff(r, g)) is not None}
            det["aa_c8"][mode] = {"exact": not d, "diffs": d, "tokens": 8 * TOKENS}
            print(f"[cand] A/A c8 {mode}: {not d}", flush=True)
        det["streams"] = streams
        if not all(v["exact"] for v in det["aa_c8"].values()):
            return finish(False, "cand A/A c8 not reproducible")
        if not det["auto_activation"]["active"]:
            return finish(False, "auto-DF2 default not active")
        return finish(True)

    if phase == "rc2":
        cand = json.loads((I / "parity/cand/summary.json").read_text())["streams"]
        streams, det["cells"] = {}, {}
        for mode in ("spec0rel", "df2rel", "spec0", "nvfp4"):
            s = run_side("base", BASE_BIN, mode, fix, logs)
            streams[mode] = s
            det["cells"][f"{mode}_cand_vs_rc2"] = cells = compare(s, cand[mode])
            for c in ("c1", "c4", "c8"):
                print(f"[rc2] {mode} {c} cand==rc2: {cells[c]['exact']} ({cells[c]['matched']}/{cells[c]['tokens']}) diffs {cells[c]['diffs']}", flush=True)
        det["rc2_internal"] = {"df2rel_vs_spec0rel": compare(streams["spec0rel"], streams["df2rel"]), "nvfp4_vs_spec0": compare(streams["spec0"], streams["nvfp4"])}
        for k, v in det["rc2_internal"].items():
            print(f"[rc2] RC2 internal {k}: " + " ".join(f"{c}={v[c]['exact']}" for c in v), flush=True)
        b, _, _ = session("base_spec0rel_c8_aa", BASE_BIN, "spec0rel", 8, [bgen_cmd(8, fix)], logs)
        d = {f"s{i}": x for i, (r, g) in enumerate(zip(streams["spec0rel"]["c8"], b[0])) if (x := first_diff(r, g)) is not None}
        det["aa_c8_rc2_spec0"] = {"exact": not d, "diffs": d}
        print(f"[rc2] A/A c8 spec0 RC2: {not d}", flush=True)
        det["streams"] = streams
        allx = all(v["exact"] for cells in det["cells"].values() for v in cells.values())
        det["cand_eq_rc2_all"] = allx
        return finish(True, None if allx else "cand differs from RC2 in some cells (see cells; verdict rule in RESULTS.md)")
    raise SystemExit(f"unknown phase {phase}")


if __name__ == "__main__":
    sys.exit(main())
