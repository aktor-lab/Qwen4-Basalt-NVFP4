#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #164 on system-a (RTX 5090 32 GB, sm_120): RC1 slot-0 deferred-commit drain fix d77c9e3c vs RC1 4e74c440.
Reproduces the Item #129 fixture-0 slot-0 admission divergence and checks that the fix removes it.

One engine process per (arm, mode, leg): --serve --deterministic-parity --max-running max(width) (64 spec 0, 8 DFlash2), 8192-token per-slot
fixtures (the Item #129/#158 panel), 128 greedy IDs per slot, seed 42. Rounds run in one process in this order:
w1 (slot 0 <- fixture 0, c=1), w8, w16, w32, w64 (slot s <- fixture s), then w8perm (slot s <- fixture 7-s, so fixture 0
sits in slot 7). The w1 solo leaves a deferred commit on slot 0, which is what corrupted w8 slot 0 on 4e74c440.
Modes: spec 0 (base A/A, cand A/A) and matched DFlash2 (--spec 8 --dflash2, widths 1, 8 + w8perm; base and cand).
Primary gate: candidate fixture 0 at c=8 slot 0 == c=1 == c=8 reversed slot 7, 128/128, in both modes.
"""
import fcntl, hashlib, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/lasse/qwen4-work/item164")
W = Path("/home/lasse/qwen4-work")
LOCK = W / "wave3/gpu.lock"
MODEL = "/home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = str(W / "qwen4exp-40x256.prof")
DF2_DIR = "/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2"
BINS = {"base": str(ROOT / "bins/basalt-base-4e74c440"), "cand": str(ROOT / "bins/basalt-cand-d77c9e3c")}
EXP_STR = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0"
N_TOK = 128
CTX = 8192
MODES = {"spec0": (["--spec", "0"], [1, 8, 16, 32, 64]), "df2": (["--spec", "8", "--dflash2", DF2_DIR], [1, 8])}
COMMON = ["--kv", "int8", "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
          "--suffix-draft", "0", "--ple-io", "direct", "--expert-cache", "10240", "--expert-profile", PROFILE,
          "--resident-experts", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--pool-workers", "4",
          "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
          "--deterministic-parity", "--exp", EXP_STR]
FIXDIR = ROOT / "fixtures"
FIX = [p.read_text().strip() for p in sorted(FIXDIR.glob("f*.ids"))]
assert len(FIX) == 64 and all(len(f.split(",")) == CTX for f in FIX), "fixture panel must be 64 x 8192 tokens"


def rounds_for(widths):
    out = [(f"w{w}", [(s, s) for s in range(w)]) for w in widths]
    out.append(("w8perm", [(s, 7 - s) for s in range(8)]))
    return out


def run_session(tag, binary, mode_flags, widths):
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True, file=sys.stderr)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--model", MODEL, "--max-context", str(CTX + N_TOK + 384), "--max-running", str(max(widths))] + COMMON + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
        if busy:
            raise RuntimeError(f"GPU busy: {busy}")
        err_f = (out / "engine.log").open("w"); wire_f = (out / "wire.log").open("w", buffering=1)
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)

        def readline():
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                raise RuntimeError(f"engine exited rc={rc}: {(out / 'engine.log').read_text()[-1500:]}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith("ERR"):
                raise RuntimeError(f"engine error: {s.strip()}")
            return s.strip().split()
        try:
            while readline()[:1] != ["READY"]:
                pass
            for rname, plan in rounds_for(widths):
                t_req = time.monotonic()
                fix_of = dict(plan)
                for k, (slot, fx) in enumerate(plan):
                    hold = " more=1" if k < len(plan) - 1 else ""
                    proc.stdin.write(f"BGEN {slot} {N_TOK} temperature=0 seed=42{hold} {FIX[fx]}\n")
                proc.stdin.flush()
                b = {s: {"ids": [], "adm": None, "done": None} for s, _ in plan}
                pending = []; finished = set(); events = []; waits = []; requeue = []
                while len(finished) < len(plan):
                    t = readline()
                    if t[:1] == ["T"]:
                        pending.extend(map(int, t[1:]))
                    elif t[:1] == ["BADM"]:
                        s = int(t[1]); b[s]["ids"].extend(pending); pending = []; b[s]["adm"] = t
                        events.append(("adm", s))
                    elif t[:1] == ["BWAIT"]:
                        s = int(t[1]); waits.append(s); requeue.append(s); pending = []
                    elif t[:1] == ["BT"]:
                        b[int(t[1])]["ids"].extend(map(int, t[2:]))
                    elif t[:1] == ["BDONE"]:
                        s = int(t[1]); finished.add(s); b[s]["done"] = t; events.append(("done", s))
                        if requeue:
                            r = requeue.pop(0)
                            proc.stdin.write(f"BGEN {r} {N_TOK} temperature=0 seed=42 {FIX[fix_of[r]]}\n"); proc.stdin.flush()
                first_done = next(k for k, e in enumerate(events) if e[0] == "done")
                adm_before = {e[1] for e in events[:first_done] if e[0] == "adm"}
                el = round(time.monotonic() - t_req, 3)
                for slot, fx in plan:
                    ids = b[slot]["ids"]
                    rows.append({"key": f"{rname}_s{slot}", "round": rname, "width": len(plan), "slot": slot, "fixture": fx,
                                 "elapsed_s": el, "adm": b[slot]["adm"], "done": b[slot]["done"], "ids": ids,
                                 "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()})
                rows.append({"key": f"{rname}_meta", "meta": {"round": rname, "width": len(plan),
                             "admitted_before_first_done": len(adm_before), "bwait": waits,
                             "overlap_full": len(adm_before) == len(plan), "elapsed_s": el}})
                print(f"  {tag} {rname} overlap={len(adm_before)}/{len(plan)} bwait={len(waits)} "
                      f"n={sorted({len(b[s]['ids']) for s in b})} {el}s", flush=True, file=sys.stderr)
        finally:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def data(rows): return [r for r in rows if "meta" not in r]
def metas(rows): return [r["meta"] for r in rows if "meta" in r]
def bykey(rows): return {r["key"]: r for r in data(rows)}


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return [i, x, y]
    return None if len(a) == len(b) else [min(len(a), len(b)), len(a), len(b)]


def cmp_ids(a, b):
    return {"match": a == b and len(a) == N_TOK, "positional_matches": sum(x == y for x, y in zip(a, b)),
            "n": len(a), "first_diff": first_diff(a, b)}


def compare(ref, cand):
    rm = bykey(ref)
    return {r["key"]: cmp_ids(r["ids"], rm[r["key"]]["ids"]) for r in data(cand)}


def fixture0_triplet(rows):
    k = bykey(rows)
    c1, s0, r7 = k["w1_s0"]["ids"], k["w8_s0"]["ids"], k["w8perm_s7"]["ids"]
    assert k["w8perm_s7"]["fixture"] == 0 and k["w8_s0"]["fixture"] == 0
    return {"c8_slot0_vs_c1": cmp_ids(s0, c1), "c8rev_slot7_vs_c1": cmp_ids(r7, c1), "c8_slot0_vs_c8rev_slot7": cmp_ids(s0, r7),
            "pass": s0 == c1 == r7 and len(c1) == N_TOK}


def oracle_check(oracle, rows):
    first = {}
    for r in data(oracle):
        first.setdefault(r["fixture"], r)
    return {r["key"]: cmp_ids(r["ids"], first[r["fixture"]]["ids"]) for r in data(rows)}


def drafts(rows):
    acc = off = 0
    for r in data(rows):
        d = r["done"]
        if d and len(d) > 7:
            try: acc += int(d[5]); off += int(d[6])
            except ValueError: pass
    return acc, off


def residency(tag):
    log = (ROOT / "parity" / tag / "engine.log").read_text()
    return {"full_10240": "expert cache 10240 slots," in log}


def allok(d): return all(v["match"] for v in d.values())


def main():
    S = {"schema": "item164-parity/1", "candidate": "d77c9e3c4ada6f3f6efa464d5132da921ee582e6",
         "baseline": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc", "exp": EXP_STR, "common": COMMON,
         "n_tokens": N_TOK, "ctx": CTX, "modes": {}}
    sp = ROOT / "parity"; sp.mkdir(exist_ok=True)
    save = lambda: (sp / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    sess = {}
    for mode, (flags, widths) in MODES.items():
        legs = ["base-a", "cand-a"] + (["base-b", "cand-b"] if mode == "spec0" else [])
        for leg in legs:
            sess[(mode, leg)] = run_session(f"{leg}-{mode}", BINS[leg.split("-")[0]], flags, widths)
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
            "overlap": {"base": metas(ba), "cand": metas(ca)},
            "residency": {t: residency(t) for t in (f"base-a-{mode}", f"cand-a-{mode}")},
        }
        if mode == "spec0":
            m["base_aa"] = compare(sess[(mode, "base-a")], sess[(mode, "base-b")])
            m["cand_aa"] = compare(sess[(mode, "cand-a")], sess[(mode, "cand-b")])
            m["fixture0_cand_b"] = fixture0_triplet(sess[(mode, "cand-b")])
            m["base_aa_ok"] = allok(m["base_aa"]); m["cand_aa_ok"] = allok(m["cand_aa"])
        m["cand_vs_base_mismatch_keys"] = [k for k, v in m["cand_vs_base"].items() if not v["match"]]
        m["cand_vs_base_matched_tokens"] = sum(v["n"] for v in m["cand_vs_base"].values() if v["match"])
        m["total_tokens"] = N_TOK * len(data(ca))
        m["cross_width_cand_ok"] = allok(m["cross_width_cand_vs_cand_spec0_first"])
        m["cross_width_cand_mismatch_keys"] = [k for k, v in m["cross_width_cand_vs_cand_spec0_first"].items() if not v["match"]]
        m["cross_width_base_mismatch_keys"] = [k for k, v in m["cross_width_base_vs_base_spec0_first"].items() if not v["match"]]
        m["all_overlap_full"] = all(x["overlap_full"] for x in m["overlap"]["cand"] + m["overlap"]["base"])
        S["modes"][mode] = m
        print(f"{mode}: cand fixture0 pass={m['fixture0_cand']['pass']} "
              f"(s0 {m['fixture0_cand']['c8_slot0_vs_c1']['positional_matches']}/128, r7 {m['fixture0_cand']['c8rev_slot7_vs_c1']['positional_matches']}/128) | "
              f"base fixture0 pass={m['fixture0_base']['pass']} (s0 {m['fixture0_base']['c8_slot0_vs_c1']['positional_matches']}/128 "
              f"fd={m['fixture0_base']['c8_slot0_vs_c1']['first_diff']}) | cand-vs-base {m['cand_vs_base_matched_tokens']}/{m['total_tokens']} "
              f"mismatch={m['cand_vs_base_mismatch_keys']} | cand cross-width ok={m['cross_width_cand_ok']} "
              f"base cross-width bad={m['cross_width_base_mismatch_keys']} drafts={m['drafts']}", flush=True, file=sys.stderr)
    s0 = bykey(sess[("spec0", "cand-a")]); d2 = bykey(sess[("df2", "cand-a")])
    S["cand_df2_vs_spec0"] = {k: cmp_ids(d2[k]["ids"], s0[k]["ids"]) for k in d2}
    S["cand_df2_vs_spec0_ok"] = allok(S["cand_df2_vs_spec0"])
    sm = S["modes"]["spec0"]; dm = S["modes"]["df2"]
    S["primary_gate_pass"] = sm["fixture0_cand"]["pass"] and sm["fixture0_cand_b"]["pass"] and dm["fixture0_cand"]["pass"]
    S["passed"] = (S["primary_gate_pass"] and sm["cand_aa_ok"] and sm["base_aa_ok"] and sm["cross_width_cand_ok"]
                   and dm["cross_width_cand_ok"] and S["cand_df2_vs_spec0_ok"]
                   and set(sm["cand_vs_base_mismatch_keys"]) <= {"w8_s0"} and set(dm["cand_vs_base_mismatch_keys"]) <= {"w8_s0"}
                   and dm["drafts"]["cand"][1] > 0)
    save()
    print("OVERALL PARITY:", "PASS" if S["passed"] else "FAIL", flush=True, file=sys.stderr)
    sys.exit(0 if S["passed"] else 1)


if __name__ == "__main__":
    main()
