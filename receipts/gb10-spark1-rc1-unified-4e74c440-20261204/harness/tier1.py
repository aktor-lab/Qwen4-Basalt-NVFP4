"""Item #93 Tier-1 exact greedy parity on spark1 GB10: RC 4e74c440 vs base 1a4c7f07.

Runs the engines directly on the stdin protocol (--serve) with --deterministic-parity, fixed positive residency
(--expert-profile + --expert-cache 10240, adapt swaps 0), the card's common flags, --ple-io mapped and
--exp a3b_down_stream_min=65,df2_busy_slots=8,df2_busy_window=1,q80p_2048=1.

  tier1.py <phase> --out DIR      phase: c1 | c4 | long | all
"""
from __future__ import annotations
import argparse, json, pathlib, re, subprocess, sys, time

MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
DF2 = "/home/lasse/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/home/lasse/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof"
FIX = pathlib.Path("/home/lasse/qwen4/rc1-tier1/fixtures")
B = pathlib.Path("/home/lasse/qwen4/build/optbot84-rc1")
BINS = {"base_1a4c7f07": str(B / "base/bin/basalt"), "rc_4e74c440": str(B / "src/bin/basalt")}
EXP = "a3b_down_stream_min=65,df2_busy_slots=8,df2_busy_window=1,q80p_2048=1"
# --answer-room is a serve.server (Python) flag; the engine-direct stdin protocol has no answer reservation, so it is omitted here.
COMMON = ["--kv", "int8", "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
          "--suffix-draft", "0", "--ple-io", "mapped", "--exp", EXP, "--deterministic-parity",
          "--expert-profile", PROFILE, "--expert-cache", "10240"]
PROMPTS = ("conv", "struct", "prose", "code")
ORDER = ("conv", "struct", "prose", "code", "conv", "code")   # repeats: position-zero requests again on the same slot
TOKENS = 512
DRAFT_ARMS = {
    "spec0": ["--spec", "0"],
    "spec8_mtp": ["--spec", "8", "--drafter", "mtp"],
    "spec8_drafter_dflash2": ["--spec", "8", "--drafter", "dflash2"],
    "spec8_dflash2_dir": ["--spec", "8", "--dflash2", DF2],
    "spec8_dflash2_nvfp4": ["--spec", "8", "--drafter", "dflash2-nvfp4"],
}


def ids_of(name: str) -> str:
    return (FIX / f"{name}.ids").read_text().strip()


class Engine:
    def __init__(self, cmd, out: pathlib.Path, label: str):
        (out / f"{label}.cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
        self.err_path = out / f"{label}.err"
        self.err = open(self.err_path, "w")
        self.t0 = time.time()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        self.lines = []
        for line in self.p.stdout:
            self.lines.append(line.rstrip("\n"))
            if line.startswith("READY"):
                self.load_s = time.time() - self.t0
                return
        raise RuntimeError(f"{label}: exited before READY rc={self.p.wait()} (see {self.err_path})")

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited")
        line = line.rstrip("\n"); self.lines.append(line)
        return line

    def gen(self, ids: str, n: int):
        self.send(f"GEN {n} temperature=0 {ids}")
        toks, t0 = [], time.time()
        while True:
            line = self.read()
            if line.startswith("T "):
                toks.append(int(line.split()[1]))
            elif line.startswith("DONE"):
                f = line.split()
                return toks, {"done": line, "draft_accepted": int(f[6]), "draft_offered": int(f[7]),
                              "prompt_ms": float(f[3]), "decode_ms": float(f[4]), "wall_s": time.time() - t0}
            elif line.startswith("ERR"):
                raise RuntimeError(line)

    def stop(self):
        try:
            self.send("QUIT"); self.p.wait(timeout=120)
        except Exception:
            self.p.kill(); self.p.wait()
        self.err.close()


def first_diff(r, c):
    for i in range(min(len(r), len(c))):
        if r[i] != c[i]:
            return {"pos": i, "ref": r[i], "cand": c[i]}
    return None if len(r) == len(c) else {"pos": min(len(r), len(c)), "len_ref": len(r), "len_cand": len(c)}


def cmp_sets(ref: dict, cand: dict):
    diffs = {k: first_diff(ref[k], cand[k]) for k in ref if k in cand}
    return {"pass": all(v is None for v in diffs.values()) and set(ref) <= set(cand),
            "diffs": {k: v for k, v in diffs.items() if v is not None}}


def run_c1(out: pathlib.Path, label: str, binary: str, arm: list[str], order=ORDER, tokens=TOKENS, maxctx="8192"):
    cmd = [binary, "--serve", "--model", MODEL, "--max-context", maxctx, *COMMON, *arm]
    rec = {"label": label, "cmd": cmd}
    try:
        eng = Engine(cmd, out, label)
    except RuntimeError as e:
        rec.update(status="engine_failed", error=str(e),
                   err_tail=pathlib.Path(out / f"{label}.err").read_text(errors="replace")[-1500:])
        return rec
    rec["load_s"] = eng.load_s
    runs = []
    try:
        for name in order:
            toks, st = eng.gen(ids_of(name), tokens)
            runs.append({"prompt": name, "ids": toks, **st})
    except RuntimeError as e:
        rec.update(status="gen_failed", error=str(e))
    finally:
        eng.stop()
    rec["runs"] = runs
    if "status" in rec:
        return rec
    first = {}
    rep = {}
    for r in runs:
        if r["prompt"] in first:
            rep[r["prompt"]] = first_diff(first[r["prompt"]], r["ids"])
        else:
            first[r["prompt"]] = r["ids"]
    rec.update(status="ok", ids=first, repeat_pos0_identical=all(v is None for v in rep.values()), repeat_diffs=rep,
               drafts_accepted=sum(r["draft_accepted"] for r in runs), drafts_offered=sum(r["draft_offered"] for r in runs),
               err_flags=grep_err(out / f"{label}.err"))
    return rec


def grep_err(p: pathlib.Path):
    t = p.read_text(errors="replace")
    keys = ("deterministic parity", "fallback", "round groups", "ple", "drafter", "dflash", "experts:", "expert homes", "warn")
    return [l for l in t.splitlines() if any(k in l.lower() for k in keys)][:60]


def phase_c1(out: pathlib.Path):
    rep = {"arms": {}}
    # cold A/A self-check first: RC spec0 twice in fresh processes
    for lab in ("rc_4e74c440__spec0__A1", "rc_4e74c440__spec0__A2"):
        rep["arms"][lab] = run_c1(out, lab, BINS["rc_4e74c440"], DRAFT_ARMS["spec0"])
    a1, a2 = rep["arms"]["rc_4e74c440__spec0__A1"], rep["arms"]["rc_4e74c440__spec0__A2"]
    rep["cold_AA_rc_spec0"] = cmp_sets(a1["ids"], a2["ids"]) if a1["status"] == a2["status"] == "ok" else {"pass": False}
    oracle = a1.get("ids", {})
    for binlab, binary in BINS.items():
        for arm, flags in DRAFT_ARMS.items():
            lab = f"{binlab}__{arm}"
            if lab == "rc_4e74c440__spec0":
                continue
            r = run_c1(out, lab, binary, flags)
            if r["status"] == "ok":
                r["vs_rc_spec0"] = cmp_sets(oracle, r["ids"])
            rep["arms"][lab] = r
            print(lab, r["status"], r.get("vs_rc_spec0", {}).get("pass"), r.get("repeat_pos0_identical"),
                  r.get("drafts_accepted"), r.get("drafts_offered"), flush=True)
    (out / "c1_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def run_c4(out: pathlib.Path, label: str, arm: list[str], tokens=TOKENS):
    cmd = [BINS["rc_4e74c440"], "--serve", "--model", MODEL, "--max-context", "8192", "--max-running", "4", *COMMON, *arm]
    rec = {"label": label, "cmd": cmd}
    eng = Engine(cmd, out, label)
    rec["load_s"] = eng.load_s
    toks = {b: [] for b in range(4)}
    seen = {b: [] for b in range(4)}   # stdout line indices each slot's BT lines came at
    done = {}
    t0 = time.time()
    for b, name in enumerate(PROMPTS):     # in order, more=1 on the first three
        more = " more=1" if b < 3 else ""
        eng.send(f"BGEN {b} {tokens} temperature=0{more} {ids_of(name)}")
    n = 0
    admitting = 0
    badm = {}
    try:
        while len(done) < 4:
            line = eng.read(); n += 1
            f = line.split()
            if not f:
                continue
            if f[0] == "T" and admitting < 4:
                toks[admitting].append(int(f[1])); seen[admitting].append(n)
            elif f[0] == "BADM":
                b = int(f[1]); badm[b] = line; admitting = b + 1
                if f[2] == "0":
                    done[b] = line
            elif f[0] == "BT":
                b = int(f[1]); toks[b].extend(int(x) for x in f[2:]); seen[b].append(n)
            elif f[0] == "BDONE":
                done[int(f[1])] = line
            elif f[0] == "ERR":
                raise RuntimeError(line)
        rec["status"] = "ok"
    except RuntimeError as e:
        rec.update(status="failed", error=str(e))
    rec["wall_s"] = time.time() - t0
    eng.stop()
    spans = {b: (min(s), max(s)) if s else None for b, s in seen.items()}
    overlap = all(spans[b] and spans[0] and spans[b][0] < spans[0][1] for b in range(1, 4))
    hist = [l for l in (out / f"{label}.err").read_text(errors="replace").splitlines() if "round groups" in l]
    rec.update(ids={PROMPTS[b]: toks[b] for b in range(4)}, bdone=done, badm=badm, spans=spans, slots_overlap=overlap,
               round_groups=hist, err_flags=grep_err(out / f"{label}.err"))
    return rec


def hist_key(lines):
    # the "N groups xK" counts (the first-fit histogram), not the timing part
    return [re.sub(r";.*", "", l.split("round groups:", 1)[1]).strip() for l in lines]


def phase_c4(out: pathlib.Path):
    c1 = json.loads((out / "c1_report.json").read_text())
    oracle = c1["arms"]["rc_4e74c440__spec0__A1"]["ids"]
    rep = {"arms": {}}
    for arm in ("spec8_dflash2_dir", "spec8_mtp", "spec0"):
        for k in ("A1", "A2"):
            lab = f"rc_4e74c440__c4__{arm}__{k}"
            r = run_c4(out, lab, DRAFT_ARMS[arm])
            r["vs_rc_spec0"] = cmp_sets(oracle, r["ids"]) if r["status"] == "ok" else {"pass": False}
            rep["arms"][lab] = r
            print(lab, r["status"], r["vs_rc_spec0"]["pass"], r["slots_overlap"], hist_key(r["round_groups"]), flush=True)
        a, b = rep["arms"][f"rc_4e74c440__c4__{arm}__A1"], rep["arms"][f"rc_4e74c440__c4__{arm}__A2"]
        ha, hb = hist_key(a["round_groups"]), hist_key(b["round_groups"])
        nonzero = bool(ha) and any(re.search(r"groups x[1-9]", h) for h in ha)
        rep[f"cold_AA_{arm}"] = {"ids_equal": cmp_sets(a["ids"], b["ids"])["pass"], "hist_A1": ha, "hist_A2": hb,
                                 "hist_match": ha == hb, "hist_nonzero": nonzero,
                                 "overlap": a["slots_overlap"] and b["slots_overlap"]}
    (out / "c4_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


def phase_long(out: pathlib.Path):
    rep = {"arms": {}}
    arms = [("rc_4e74c440__long32k__spec0", BINS["rc_4e74c440"], DRAFT_ARMS["spec0"]),
            ("base_1a4c7f07__long32k__spec0", BINS["base_1a4c7f07"], DRAFT_ARMS["spec0"]),
            ("rc_4e74c440__long32k__spec8_dflash2_dir", BINS["rc_4e74c440"], DRAFT_ARMS["spec8_dflash2_dir"]),
            ("rc_4e74c440__long32k__spec8_mtp", BINS["rc_4e74c440"], DRAFT_ARMS["spec8_mtp"])]
    for lab, binary, flags in arms:
        r = run_c1(out, lab, binary, flags, order=("long32k",), tokens=256, maxctx="33024")
        rep["arms"][lab] = r
        print(lab, r["status"], r.get("drafts_accepted"), r.get("drafts_offered"), flush=True)
    o = rep["arms"]["rc_4e74c440__long32k__spec0"].get("ids", {})
    for lab, r in rep["arms"].items():
        if r["status"] == "ok" and lab != "rc_4e74c440__long32k__spec0":
            r["vs_rc_spec0"] = cmp_sets(o, r["ids"])
    (out / "long_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("c1", "c4", "long", "all"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.phase in ("c1", "all"): phase_c1(out)
    if a.phase in ("c4", "all"): phase_c4(out)
    if a.phase in ("long", "all"): phase_long(out)
