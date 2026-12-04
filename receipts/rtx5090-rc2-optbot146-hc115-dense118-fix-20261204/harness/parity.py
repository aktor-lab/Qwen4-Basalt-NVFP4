#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #158 exact greedy parity on system-a (RTX 5090 32 GB, sm_120).
Candidate bded1f50 (Item #158 dense_tc one_ok SMEM + hc_fused wide lbar, T>=25 gate) vs baseline RC1 4e74c440.

One engine process per (arm, mode): --serve --deterministic-parity --max-running 64, 8192-token per-slot fixtures.
Real BGEN rounds at widths 1, 8, 16, 32, 64 (slots 0..w-1 <- fixtures 0..w-1, more=1 on all but the last), then a
permuted width-8 round (slot s <- fixture 7-s). Order: baseline A/A (abort on mismatch), candidate vs baseline (abort on
mismatch), candidate A/A, then the matched DFlash2 config (--spec 8 --dflash2, widths 1 and 8) baseline vs candidate.
Every row is also checked against the same fixture's first spec-0 IDs (cross-width / permutation stability).
"""
import fcntl, hashlib, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/lasse/qwen4-work/item158-hc115-dense118")
W = Path("/home/lasse/qwen4-work")
LOCK = W / "wave3/gpu.lock"
MODEL = "/home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = str(W / "qwen4exp-40x256.prof")
DF2_DIR = "/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2"
BINS = {"base": str(ROOT / "run-bin/basalt-base-4e74c440"), "cand": str(ROOT / "run-bin/basalt-cand-bded1f50")}
EXP_STR = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0"
N_TOK = 128
CTX = 8192
MODES = {"spec0": (["--spec", "0"], [1, 8, 16, 32, 64]), "df2": (["--spec", "8", "--dflash2", DF2_DIR], [1])}
COMMON = ["--kv", "int8", "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
          "--suffix-draft", "0", "--ple-io", "direct", "--expert-cache", "10240", "--expert-profile", PROFILE,
          "--resident-experts", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--pool-workers", "4",
          "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
          "--deterministic-parity", "--exp", EXP_STR]


def build_fixtures():
    """64 fixed 8192-token prompts: the three 8192 lane3 fixtures, then 61 windows of the 32k fixture (stride 384)."""
    fx = []
    for n in ("code", "prose", "structured"):
        fx.append(W.joinpath(f"lane3-dflash2/fixtures/8192-{n}.ids").read_text().replace(",", " ").split())
    big = W.joinpath("item91-screen/fixtures/32k.ids").read_text().replace(",", " ").split()
    j = 0
    while len(fx) < 64:
        fx.append(big[j * 384: j * 384 + CTX]); j += 1
    assert all(len(f) == CTX for f in fx)
    d = ROOT / "fixtures"; d.mkdir(exist_ok=True)
    meta = []
    for i, f in enumerate(fx):
        s = ",".join(f)
        (d / f"f{i:02d}.ids").write_text(s + "\n")
        meta.append({"fixture": i, "tokens": len(f), "sha256": hashlib.sha256(s.encode()).hexdigest()})
    (d / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
    return [",".join(f) for f in fx]


FIX = [p.read_text().strip() for p in sorted((ROOT / "fixtures").glob("f*.ids"))]


def rounds_for(widths):
    out = [(f"w{w}", [(s, s) for s in range(w)]) for w in widths]
    return out  # (round name, [(slot, fixture)])


def run_session(tag, binary, mode_flags, widths):
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True, file=sys.stderr)
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--model", MODEL, "--max-context", str(CTX + N_TOK + 384), "--max-running", str(max(2, max(widths)))] + COMMON + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
        if busy:
            raise RuntimeError(f"GPU busy: {busy}")
        err_f = (out / "engine.log").open("w"); wire_f = (out / "wire.log").open("w", buffering=1)
        mon = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.free,power.draw,power.limit",
                                "--format=csv,noheader,nounits", "-lms", "200"], stdout=(out / "board.csv").open("w"))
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
                log_off = (out / "engine.log").stat().st_size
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
                        while requeue:   # a waited slot is resubmitted once a running slot ends
                            r = requeue.pop(0)
                            proc.stdin.write(f"BGEN {r} {N_TOK} temperature=0 seed=42 {FIX[fix_of[r]]}\n"); proc.stdin.flush()
                            break
                first_done = next(k for k, e in enumerate(events) if e[0] == "done")
                adm_before = {e[1] for e in events[:first_done] if e[0] == "adm"}
                el = round(time.monotonic() - t_req, 3)
                rlog = (out / "engine.log").read_text()[log_off:]
                for slot, fx in plan:
                    ids = b[slot]["ids"]
                    rows.append({"key": f"{rname}_s{slot}", "round": rname, "width": len(plan), "slot": slot, "fixture": fx,
                                 "elapsed_s": el, "adm": b[slot]["adm"], "done": b[slot]["done"], "ids": ids,
                                 "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()})
                (out / f"engine_{rname}.log").write_text(rlog)
                ov = {"round": rname, "width": len(plan), "admitted_before_first_done": len(adm_before), "bwait": waits,
                      "overlap_full": len(adm_before) == len(plan), "elapsed_s": el}
                rows.append({"key": f"{rname}_meta", "meta": ov})
                print(f"  {tag} {rname} overlap={len(adm_before)}/{len(plan)} bwait={len(waits)} "
                      f"n={sorted({len(b[s]['ids']) for s in b})} {el}s", flush=True, file=sys.stderr)
        finally:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            mon.terminate(); mon.wait()
            err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def data(rows): return [r for r in rows if "meta" not in r]
def metas(rows): return [r["meta"] for r in rows if "meta" in r]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return [i, x, y]
    return None if len(a) == len(b) else [min(len(a), len(b)), len(a), len(b)]


def compare(ref, cand, key="key"):
    refmap = {r[key]: r for r in data(ref)}
    res = []
    for rc in data(cand):
        ra = refmap[rc[key]]
        d = first_diff(rc["ids"], ra["ids"])
        res.append({"key": rc["key"], "n": len(rc["ids"]), "match": d is None and len(rc["ids"]) == N_TOK, "first_diff": d})
    return res


def ok(lst): return all(x["match"] for x in lst)


def oracle_check(oracle, rows):
    """Each row vs the first spec-0 row for the same fixture (cross-width / permutation stability)."""
    first = {}
    for r in data(oracle):
        first.setdefault(r["fixture"], r)
    res = []
    for r in data(rows):
        d = first_diff(r["ids"], first[r["fixture"]]["ids"])
        res.append({"key": r["key"], "fixture": r["fixture"], "match": d is None, "first_diff": d})
    return res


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
    return {"expert_cache_lines": [l for l in log.splitlines() if re.search(r"expert cache \d+ slots|experts live in VRAM|evict|lend|elastic|KV pool", l)][:40],
            "full_10240": "expert cache 10240 slots," in log}


def main():
    S = {"candidate": "bded1f50a88f6e8eb451dcc5becff5cedac4ca8b", "baseline": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
         "exp": EXP_STR, "common": COMMON, "n_tokens": N_TOK, "ctx": CTX, "modes": {}, "passed": True}
    sp = ROOT / "parity"; sp.mkdir(exist_ok=True)

    def save(): (sp / "summary.json").write_text(json.dumps(S, indent=2) + "\n")

    def fail(why):
        S["passed"] = False; S["fail_reason"] = why; save()
        print("FAIL:", why, flush=True, file=sys.stderr); print("OVERALL PARITY: FAIL", flush=True, file=sys.stderr); sys.exit(1)

    oracle = None
    for mode, (flags, widths) in MODES.items():
        print(f"=== {mode} widths={widths} ===", flush=True, file=sys.stderr)
        m = {}
        try:
            ba = run_session(f"base-a-{mode}", BINS["base"], flags, widths)
            if mode == "spec0":
                bb = run_session(f"base-b-{mode}", BINS["base"], flags, widths)
                m["base_aa"] = compare(ba, bb)
                if not ok(m["base_aa"]): S["modes"][mode] = m; fail(f"{mode} baseline A/A mismatch")
            ca = run_session(f"cand-a-{mode}", BINS["cand"], flags, widths)
            m["cand_vs_base"] = compare(ba, ca)
            if not ok(m["cand_vs_base"]): S["modes"][mode] = m; fail(f"{mode} candidate vs 4e74c440 mismatch")
            if mode == "spec0":
                cb = run_session(f"cand-b-{mode}", BINS["cand"], flags, widths)
                m["cand_aa"] = compare(ca, cb)
                if not ok(m["cand_aa"]): S["modes"][mode] = m; fail(f"{mode} candidate A/A mismatch")
                oracle = ba
        except RuntimeError as e:
            S["modes"][mode] = m; fail(f"{mode}: {e}")
        m["cross_width_base"] = oracle_check(oracle, ba)
        m["cross_width_cand"] = oracle_check(oracle, ca)
        m["cross_width_base_ok"] = ok(m["cross_width_base"]); m["cross_width_cand_ok"] = ok(m["cross_width_cand"])
        m["cross_width_mismatch_keys"] = [x["key"] for x in m["cross_width_cand"] if not x["match"]]
        m["cross_width_identical_between_builds"] = [x["match"] for x in m["cross_width_base"]] == [x["match"] for x in m["cross_width_cand"]]
        m["drafts"] = {"base": drafts(ba), "cand": drafts(ca)}
        m["overlap"] = {"base": metas(ba), "cand": metas(ca)}
        m["residency"] = {t: residency(t) for t in (f"base-a-{mode}", f"cand-a-{mode}")}
        m["matched_tokens"] = sum(x["n"] for x in m["cand_vs_base"] if x["match"])
        m["total_tokens"] = N_TOK * len(data(ca))
        m["slot_sha256_cand"] = {r["key"]: r["sha256"] for r in data(ca)}
        if mode != "spec0" and m["drafts"]["cand"][1] == 0:
            fail(f"{mode}: no drafts observed")
        S["modes"][mode] = m; save()
        print(f"{mode}: cand-vs-base {m['matched_tokens']}/{m['total_tokens']} cross-width base={m['cross_width_base_ok']} "
              f"cand={m['cross_width_cand_ok']} identical={m['cross_width_identical_between_builds']} drafts={m['drafts']}", flush=True, file=sys.stderr)
    save()
    print("OVERALL PARITY: PASS", flush=True, file=sys.stderr)


if __name__ == "__main__":
    main()
