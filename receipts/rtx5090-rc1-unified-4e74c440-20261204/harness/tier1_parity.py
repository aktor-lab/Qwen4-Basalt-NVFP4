#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #91 Tier-1 full-residency exact greedy parity on system-a (RTX 5090 32 GB, sm_120).
RC 4e74c440 (release/qwen4-rc1-unified) vs baseline 1a4c7f07.

c=1: per mode, RC cold A/A (rc-a, rc-b) then baseline. One reused solo slot (zero_slot reuse), sequence
includes two calibrated 32768-token int8 QSA prompts. Spec-8 modes are also checked against the RC spec-0 oracle
and must show observed drafts.
c=4: real BGEN, slots 0-3 submitted in order with more=1 on the first three; RC cold A/A + baseline per mode,
two rounds on the same slots; every slot is checked against the RC c=1 spec-0 IDs.
Stops at the first failure.
"""
import fcntl, json, re, subprocess, sys, time
from pathlib import Path

ROOT = Path("/home/lasse/qwen4-work/item91-screen")
FIX = Path("/home/lasse/qwen4-work/lane3-dflash2/fixtures")
LOCK = Path("/home/lasse/qwen4-work/wave3/gpu.lock")
MODEL = "/home/lasse/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/home/lasse/qwen4-work/qwen4exp-40x256.prof"
DF2_DIR = "/home/lasse/models/RadixArk--Qwen4-35B-A3B-Dflash2"
RC_BIN = str(ROOT / "bins/basalt-rc-4e74c440")
BASE_BIN = str(ROOT / "bins/basalt-base-1a4c7f07")
EXP_STR = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0"
SEQ = ["conv", "struct", "prose", "code", "32k", "conv", "struct", "prose", "code", "32k"]
BATCH = ["conv", "struct", "prose", "code"]
FILES = {"32k": ROOT / "fixtures/32k.ids"}
N_TOK = 128
MODES = [
    ("spec0", ["--spec", "0"]),
    ("mtp", ["--spec", "8", "--drafter", "mtp"]),
    ("dflash2_pack", ["--spec", "8", "--drafter", "dflash2"]),
    ("dflash2_ext", ["--spec", "8", "--dflash2", DF2_DIR]),
    ("dflash2_nvfp4", ["--spec", "8", "--drafter", "dflash2-nvfp4"]),
]
OPTIONAL = {"dflash2_pack", "dflash2_nvfp4"}  # recorded as unsupported if the pack refuses them at start
COMMON = ["--kv", "int8", "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
          "--suffix-draft", "0", "--ple-io", "direct", "--expert-cache", "10240", "--expert-profile", PROFILE,
          "--resident-experts", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--pool-workers", "4",
          "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
          "--deterministic-parity", "--exp", EXP_STR]


class Unsupported(Exception):
    pass


def fixture(name):
    p = FILES.get(name, FIX / f"{name}.ids")
    return ",".join(p.read_text().replace(",", " ").split())


def run_session(tag, binary, mode_flags, conc):
    out = ROOT / "parity" / tag
    if (out / "rows.json").exists():
        print(f"  [reuse] {tag}", flush=True)
        return json.loads((out / "rows.json").read_text()), None
    out.mkdir(parents=True, exist_ok=True)
    max_ctx = "34816" if conc == 1 else "16384"
    cmd = [binary, "--serve", "--model", MODEL, "--max-context", max_ctx, "--max-running", str(conc)] + COMMON + mode_flags
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    t0 = time.monotonic(); rows = []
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
        ready = [False]

        def readline():
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                tail = (out / "engine.log").read_text()[-1500:]
                if not ready[0]:
                    raise Unsupported(f"engine refused start rc={rc}: {tail}")
                raise RuntimeError(f"engine exited early rc={rc}: {tail}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"engine error: {s.strip()}")
            return s.strip().split()
        try:
            while readline()[:1] != ["READY"]:
                pass
            ready[0] = True
            if "expert cache 10240 slots," not in (out / "engine.log").read_text():
                raise RuntimeError("unexpected expert cache residency")
            if conc == 1:
                for idx, name in enumerate(SEQ):
                    ids_s = fixture(name); t_req = time.monotonic()
                    proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {ids_s}\n"); proc.stdin.flush()
                    ids = []
                    while True:
                        t = readline()
                        if t[:1] == ["T"]:
                            ids.extend(map(int, t[1:]))
                        elif t[:1] == ["DONE"]:
                            done = t; break
                    rows.append({"key": f"{idx}_{name}", "prompt": name, "prompt_tokens": ids_s.count(",") + 1,
                                 "elapsed_s": round(time.monotonic() - t_req, 3), "done": done, "ids": ids})
                    print(f"  {tag} {name} n={len(ids)} {rows[-1]['elapsed_s']}s {' '.join(done[5:8])}", flush=True)
            else:
                for rnd in range(2):
                    t_req = time.monotonic()
                    for i, name in enumerate(BATCH):
                        hold = " more=1" if i < len(BATCH) - 1 else ""
                        proc.stdin.write(f"BGEN {i} {N_TOK} temperature=0 seed=42{hold} {fixture(name)}\n")
                    proc.stdin.flush()
                    b = {i: {"ids": [], "adm": None, "done": None} for i in range(len(BATCH))}
                    pending = []; finished = set(); events = []
                    while len(finished) < len(BATCH):
                        t = readline()
                        if t[:1] == ["T"]:
                            pending.extend(map(int, t[1:]))
                        elif t[:1] == ["BADM"]:
                            i = int(t[1]); b[i]["ids"].extend(pending); pending = []; b[i]["adm"] = t
                            events.append(("adm", i, len(finished)))
                        elif t[:1] == ["BT"]:
                            b[int(t[1])]["ids"].extend(map(int, t[2:]))
                        elif t[:1] == ["BDONE"]:
                            i = int(t[1]); finished.add(i); b[i]["done"] = t; events.append(("done", i, len(finished)))
                    # overlap: every slot admitted before any slot finished
                    first_done = next(k for k, e in enumerate(events) if e[0] == "done")
                    admitted_before = {e[1] for e in events[:first_done] if e[0] == "adm"}
                    for i, name in enumerate(BATCH):
                        rows.append({"key": f"r{rnd}_{i}_{name}", "prompt": name, "slot": i, "round": rnd,
                                     "elapsed_s": round(time.monotonic() - t_req, 3), "adm": b[i]["adm"],
                                     "done": b[i]["done"], "ids": b[i]["ids"],
                                     "overlap": len(admitted_before) == len(BATCH)})
                    print(f"  {tag} round {rnd} overlap={sorted(admitted_before)} "
                          f"{[len(b[i]['ids']) for i in b]} {round(time.monotonic() - t_req, 2)}s", flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            mon.terminate(); mon.wait()
            err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows, round(time.monotonic() - t0, 2)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y: return [i, x, y]
    return None if len(a) == len(b) else [min(len(a), len(b)), len(a), len(b)]


def compare(ref, cand, by_prompt=False):
    refmap = {r["prompt"]: r for r in ref} if by_prompt else {r["key"]: r for r in ref}
    res = []
    for rc in cand:
        ra = refmap[rc["prompt"] if by_prompt else rc["key"]]
        d = first_diff(rc["ids"], ra["ids"])
        res.append({"key": rc["key"], "n": len(rc["ids"]), "match": d is None and len(rc["ids"]) == N_TOK, "first_diff": d})
    return res


def ok(lst): return all(x["match"] for x in lst)


def ffh(tag):
    """First-fit / round-group histogram lines the engine prints under --deterministic-parity (stderr)."""
    log = (ROOT / "parity" / tag / "engine.log").read_text()
    return [l for l in log.splitlines() if re.search(r"first.fit|histogram|round group", l, re.I)]


def drafts(rows):
    acc = off = 0
    for r in rows:
        d = r["done"]
        if d and d[0] == "DONE" and len(d) > 7: acc += int(d[6]); off += int(d[7])
        elif d and d[0] == "BDONE" and len(d) > 7: acc += int(d[6]); off += int(d[7])
    return acc, off


def cpu_misses(tag):
    log = (ROOT / "parity" / tag / "engine.log").read_text()
    m = re.findall(r"experts live in VRAM [\d.]+ GiB \((\d+)%\).*RAM ([\d.]+) GiB.*file \(SSD\) ([\d.]+) GiB", log)
    return {"placement": m, "spill": re.findall(r"spill_experts=\d+", log)}


def main():
    S = {"rc": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc", "baseline": "1a4c7f073aabe5f684a9faf156c2b479f0999675",
         "exp": EXP_STR, "common": COMMON, "sequence_c1": SEQ, "batch_c4": BATCH, "n_tokens": N_TOK,
         "modes": {}, "passed": True, "unsupported": {}}
    oracle_c1 = None

    def fail(m, why):
        S["passed"] = False; S["fail_reason"] = why
        (ROOT / "parity" / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
        print("FAIL:", why, flush=True); print("OVERALL TIER-1 PARITY: FAIL", flush=True); sys.exit(1)

    for conc in (1, 4):
        for mode, flags in MODES:
            key = f"c{conc}-{mode}"
            if mode in S["unsupported"] or (ROOT / "parity" / f"rc-a-{key}" / "rows.json").exists() is False and (ROOT / "parity" / f"rc-a-{key}" / "engine.log").exists() and "no dflash2 section" in (ROOT / "parity" / f"rc-a-{key}" / "engine.log").read_text():
                S["unsupported"].setdefault(mode, "pack has no dflash2 section")
                continue
            print(f"=== {key} ===", flush=True)
            try:
                ra, sa = run_session(f"rc-a-{key}", RC_BIN, flags, conc)
            except Unsupported as e:
                if mode in OPTIONAL:
                    S["unsupported"][mode] = str(e)[-600:]; print("UNSUPPORTED", mode, flush=True); continue
                fail(None, f"{key} rc-a: {e}")
            except Exception as e:
                fail(None, f"{key} rc-a: {e}")
            try:
                rb, sb = run_session(f"rc-b-{key}", RC_BIN, flags, conc)
            except Exception as e:
                fail(None, f"{key}: {e}")
            try:
                rbase, sbase = run_session(f"base-{key}", BASE_BIN, flags, conc)
            except Exception as e:
                if conc == 1:
                    fail(None, f"{key} base: {e}")
                # 1a4c7f07 refuses deterministic BGEN under --max-running (ERR BGEN: no such free slot (--batch 0));
                # the card only requires RC c=4 vs the RC spec-0 IDs.
                S.setdefault("base_c4_unsupported", {})[key] = str(e)[-300:]
                print(f"  base-{key} unsupported: {e}", flush=True)
                rbase, sbase = [], None
            m = {"elapsed_s": {"rc_a": sa, "rc_b": sb, "base": sbase},
                 "rc_aa": compare(ra, rb), "rc_vs_base": compare(rbase, ra) if rbase else None}
            if conc == 1 and mode == "spec0":
                oracle_c1 = ra
            m["rc_vs_rc_spec0_c1"] = compare(oracle_c1, ra, by_prompt=True)
            m["rc_b_vs_rc_spec0_c1"] = compare(oracle_c1, rb, by_prompt=True)
            m["base_vs_rc_spec0_c1"] = compare(oracle_c1, rbase, by_prompt=True) if rbase else None
            m["drafts_rc_a"] = drafts(ra); m["drafts_rc_b"] = drafts(rb); m["drafts_base"] = drafts(rbase)
            m["placement"] = {t: cpu_misses(t) for t in (f"rc-a-{key}", f"rc-b-{key}", f"base-{key}") if (ROOT / "parity" / t / "engine.log").exists()}
            if conc == 1:
                seen = {}; zs = []
                for r in ra:
                    if r["prompt"] in seen:
                        zs.append({"key": r["key"], "match": first_diff(r["ids"], seen[r["prompt"]]) is None})
                    else: seen[r["prompt"]] = r["ids"]
                m["zero_slot_reuse"] = zs
            else:
                m["overlap"] = {t: all(r["overlap"] for r in rows) for t, rows in (("rc_a", ra), ("rc_b", rb), ("base", rbase)) if rows}
                m["ffh"] = {t: ffh(t) for t in (f"rc-a-{key}", f"rc-b-{key}")}
                m["ffh_nonzero"] = all(any(re.search(r"x[1-9]", l) for l in v) for v in m["ffh"].values())
                m["ffh_aa_match"] = m["ffh"][f"rc-a-{key}"] == m["ffh"][f"rc-b-{key}"]
            m["matched_rc_vs_base"] = sum(x["n"] for x in m["rc_vs_base"] if x["match"]) if rbase else None
            m["total"] = N_TOK * len(ra)
            S["modes"][key] = m
            (ROOT / "parity" / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
            print(f"{key}: A/A={ok(m['rc_aa'])} rc-vs-base {m['matched_rc_vs_base']}/{m['total']} "
                  f"rc-vs-spec0 {ok(m['rc_vs_rc_spec0_c1'])} drafts {m['drafts_rc_a']}", flush=True)
            if not ok(m["rc_aa"]): fail(m, f"{key} RC cold A/A mismatch")
            if rbase and not ok(m["rc_vs_base"]): fail(m, f"{key} RC vs 1a4c7f07 mismatch")
            if not (ok(m["rc_vs_rc_spec0_c1"]) and ok(m["rc_b_vs_rc_spec0_c1"])): fail(m, f"{key} RC vs RC spec-0 oracle mismatch")
            if conc == 1 and not ok(m["zero_slot_reuse"]): fail(m, f"{key} zero-slot reuse mismatch")
            if mode != "spec0" and m["drafts_rc_a"][1] == 0: fail(m, f"{key} no drafts observed")
            if conc == 4:
                if not all(m["overlap"].values()): fail(m, f"{key} slots did not overlap")
                if not (m["ffh_aa_match"] and m["ffh_nonzero"]): fail(m, f"{key} first-fit histograms differ on cold A/A")
    (ROOT / "parity" / "summary.json").write_text(json.dumps(S, indent=2) + "\n")
    print("OVERALL TIER-1 PARITY: PASS", flush=True)


if __name__ == "__main__":
    main()
