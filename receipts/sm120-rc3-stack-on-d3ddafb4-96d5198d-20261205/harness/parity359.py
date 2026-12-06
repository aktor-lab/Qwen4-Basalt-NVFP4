#!/usr/bin/env python3
"""Internal run compact exact greedy parity (Validation Diet: 64 tok/row; c=1 = 2 solo 8K rows, c=4 = one 4-slot BGEN round,
c=8 = one 8-slot BGEN round (bgen8 probe); 896 tokens per arm <= 1,024).
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Binaries P (public d3ddafb4), C (d3ddafb4 + d72817f5, parity control), H (new head 96d5198d) x modes:
  spec0    --spec 0
  spec8    --spec 8                                   (bundled pack: auto rule -> dflash2-nvfp4)
  df2rel   --spec 8 --dflash2 <RadixArk BF16 dir>     (explicit DFlash2)
  df2nvfp4 --spec 8 --drafter dflash2-nvfp4           (explicit bundled DFlash2 on the NVFP4 engine)
  default  no --spec / --drafter                      (ce56ca55 auto-DFlash2 default)
Gates (release, internal run):
  G1 exact      H.<mode> == C.<mode> bit-exact, every row, every mode, c=1/4/8
  G2 self       H.<mode> == H.spec0 bit-exact for spec8/df2rel/df2nvfp4/default at c=1/4/8
Information only: H.<mode> vs P.<mode> (matched-prefix tokens / total, rows diverged, first-divergence rate);
C vs P (d72817f5 alone); C and P self-consistency. No --deterministic-parity: default DF2 policies stay live.
Engine flags = README tier flags (cfg359.TIER_FLAGS) + --max-context 8704 --max-running 8 + profile 2a49b086 + PARITY_EXP,
plus --eos-ids 2147483647 so every row decodes exactly 64 tokens.
"""
import fcntl, hashlib, json, re, subprocess, sys, time

from cfg359 import COMMITS, DF2_DIR, FIXTURES, LOCK, PACK, PARITY_EXP, PROFILE, ROOT, TIER_FLAGS, bins

BINS = bins()
MODES = {
    "spec0": ["--spec", "0"],
    "spec8": ["--spec", "8"],
    "df2rel": ["--spec", "8", "--dflash2", DF2_DIR],
    "df2nvfp4": ["--spec", "8", "--drafter", "dflash2-nvfp4"],
    "default": [],
}
SPEC_MODES = ["spec8", "df2rel", "df2nvfp4", "default"]
ARMS_ORDER = ["H", "C", "P"]
N_TOK = 64
SOLO_FIXTURES = [0, 1]
BATCH_WIDTHS = [4, 8]
COMMON = TIER_FLAGS + ["--max-context", "8704", "--max-running", "8", "--expert-profile", PROFILE,
                       "--eos-ids", "2147483647", "--exp", PARITY_EXP]
FIX = [p.read_text().strip() for p in sorted(FIXTURES.glob("f*.ids"))]
OUT = ROOT / "parity"


def session(arm, mode):
    tag = f"{arm}_{mode}"
    out = OUT / tag
    if (out / "rows.json").exists():
        return json.loads((out / "rows.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    cmd = [BINS[arm], "--serve", "--model", PACK] + COMMON + MODES[mode]
    (out / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    rows = []
    with open(LOCK, "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        busy = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
        if busy:
            raise RuntimeError(f"GPU busy: {busy}")
        err_f = (out / "engine.log").open("w")
        wire_f = (out / "wire.log").open("w", buffering=1)
        mon = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,clocks.sm,power.draw,power.limit,temperature.gpu",
                                "--format=csv,noheader,nounits", "-lms", "500"], stdout=(out / "board.csv").open("w"))
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_f, bufsize=1, text=True)

        def readline():
            s = proc.stdout.readline()
            if not s:
                rc = proc.wait()
                raise RuntimeError(f"{tag}: engine exited rc={rc}: {(out / 'engine.log').read_text()[-1500:]}")
            wire_f.write(s if len(s) < 4000 else s[:4000] + "...\n")
            if s.startswith("ERR"):
                raise RuntimeError(f"{tag}: engine error: {s.strip()}")
            return s.strip().split()

        try:
            t_load = time.monotonic()
            while readline()[:1] != ["READY"]:
                pass
            load_s = round(time.monotonic() - t_load, 1)
            for idx, fx in enumerate(SOLO_FIXTURES):
                t0 = time.monotonic()
                proc.stdin.write(f"GEN {N_TOK} temperature=0 seed=42 {FIX[fx]}\n"); proc.stdin.flush()
                ids, done = [], None
                while True:
                    t = readline()
                    if t[:1] == ["T"]:
                        ids.extend(map(int, t[1:]))
                    elif t[:1] == ["DONE"]:
                        done = t; break
                rows.append({"key": f"solo_{idx:02d}_f{fx:02d}", "width": 1, "slot": 0, "fixture": fx,
                             "elapsed_s": round(time.monotonic() - t0, 3), "done": done, "ids": ids,
                             "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()})
            for ri, w in enumerate(BATCH_WIDTHS):
                rname = f"r{ri}w{w}"
                plan = [(s, 2 + s) for s in range(w)]
                fix_of = dict(plan)
                t0 = time.monotonic()
                for k, (slot, fx) in enumerate(plan):
                    hold = " more=1" if k < len(plan) - 1 else ""
                    proc.stdin.write(f"BGEN {slot} {N_TOK} temperature=0 seed=42{hold} {FIX[fx]}\n")
                proc.stdin.flush()
                b = {s: {"ids": [], "adm": None, "done": None} for s, _ in plan}
                pending, finished, events, waits, requeue = [], set(), [], [], []
                while len(finished) < len(plan):
                    t = readline()
                    if t[:1] == ["T"]:
                        pending.extend(map(int, t[1:]))
                    elif t[:1] == ["BADM"]:
                        s = int(t[1]); b[s]["ids"].extend(pending); pending = []; b[s]["adm"] = t; events.append(("adm", s))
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
                el = round(time.monotonic() - t0, 3)
                for slot, fx in plan:
                    ids = b[slot]["ids"]
                    rows.append({"key": f"{rname}_s{slot}", "width": w, "slot": slot, "fixture": fx, "elapsed_s": el,
                                 "adm": b[slot]["adm"], "done": b[slot]["done"], "ids": ids,
                                 "sha256": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()})
                rows.append({"key": f"{rname}_meta", "meta": {"round": rname, "width": w, "admitted_before_first_done": len(adm_before),
                                                              "bwait": waits, "overlap_full": len(adm_before) == w, "elapsed_s": el}})
            rows.append({"key": "session_meta", "meta": {"load_s": load_s}})
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
            mon.terminate(); mon.wait(); err_f.close(); wire_f.close()
    (out / "rows.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"  {tag}: {len(data(rows))} rows", file=sys.stderr, flush=True)
    return rows


def data(rows):
    return [r for r in rows if "meta" not in r]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def drafts(rows, width):
    acc = off = win = prod = 0
    for r in data(rows):
        if r["width"] != width:
            continue
        d = r.get("done") or []
        try:
            if d and d[0] == "DONE" and len(d) >= 17:
                prod += int(d[1]); acc += int(d[6]); off += int(d[7]); win += int(d[16])
            elif d and d[0] == "BDONE" and len(d) >= 8:
                prod += int(d[2]); acc += int(d[5]); off += int(d[6]); win += int(d[7])
        except ValueError:
            pass
    return {"produced": prod, "accepted": acc, "offered": off, "windows": win,
            "tokens_per_window": round(prod / win, 4) if win else None}


def pair(ref, cand):
    """Bit-exact comparison plus the token-match numbers release asked for: matched-prefix tokens (tokens before the
    first divergence, summed over rows) / total, rows diverged / rows (first-divergence rate), and first-divergence positions."""
    rm = {r["key"]: r for r in data(ref)}
    byw, total = {}, {"rows": 0, "rows_diverged": 0, "matched_prefix_tokens": 0, "total_tokens": 0, "first_div_pos": []}
    for rc in data(cand):
        rr = rm[rc["key"]]
        d = first_diff(rc["ids"], rr["ids"])
        e = byw.setdefault(str(rc["width"]), {"rows": 0, "rows_diverged": 0, "matched_prefix_tokens": 0, "total_tokens": 0,
                                              "first_div_pos": []})
        n = len(rr["ids"])
        exact = d is None and len(rc["ids"]) == N_TOK
        for x in (e, total):
            x["rows"] += 1; x["total_tokens"] += n
            x["matched_prefix_tokens"] += n if exact else (d or 0)
            if not exact:
                x["rows_diverged"] += 1; x["first_div_pos"].append(d)
    for x in list(byw.values()) + [total]:
        x["first_divergence_rate"] = round(x["rows_diverged"] / x["rows"], 4) if x["rows"] else None
        x["match"] = f'{x["matched_prefix_tokens"]}/{x["total_tokens"]}'
    return {"by_width": byw, "total": total, "exact": total["rows_diverged"] == 0}


def engine_info(arm, mode):
    log = (OUT / f"{arm}_{mode}" / "engine.log").read_text(errors="replace")
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", log)]
    return {"min_slots": min(cache) if cache else None,
            "auto_df2_default_line": any("on the NVFP4 engine (default" in l for l in log.splitlines()),
            "drafter_lines": [l.strip()[:200] for l in log.splitlines() if "drafter" in l.lower()][:4],
            "ple_lines": [l.strip()[:200] for l in log.splitlines() if re.search(r"\bPLE\b|ple-io", l)][:3]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    rows = {}
    for arm in ARMS_ORDER:
        for mode in MODES:
            if only and f"{arm}_{mode}" not in only:
                continue
            rows[(arm, mode)] = session(arm, mode)
    if only:
        return
    g1 = {m: pair(rows[("C", m)], rows[("H", m)]) for m in MODES}
    g2 = {m: pair(rows[("H", "spec0")], rows[("H", m)]) for m in SPEC_MODES}
    self_c = {m: pair(rows[("C", "spec0")], rows[("C", m)]) for m in SPEC_MODES}
    self_p = {m: pair(rows[("P", "spec0")], rows[("P", m)]) for m in SPEC_MODES}
    h_vs_p = {m: pair(rows[("P", m)], rows[("H", m)]) for m in MODES}
    c_vs_p = {m: pair(rows[("P", m)], rows[("C", m)]) for m in MODES}
    dr = {f"{a}_{m}_c{w}": drafts(rows[(a, m)], w) for a in ARMS_ORDER for m in MODES for w in (1, 4, 8)}
    info = {f"{a}_{m}": engine_info(a, m) for a in ARMS_ORDER for m in MODES}
    problems = []
    for a in ARMS_ORDER:
        for m in SPEC_MODES:
            if dr[f"{a}_{m}_c1"]["offered"] == 0:
                problems.append(f"{a}_{m}: 0 drafts offered at c=1 (drafter not active)")
        for m in ("spec8", "default"):
            if not info[f"{a}_{m}"]["auto_df2_default_line"]:
                problems.append(f"{a}_{m}: no auto-DFlash2 default line in engine.log")
    summary = {
        "commits": COMMITS, "bins": BINS, "parity_exp": PARITY_EXP, "common_flags": COMMON, "n_tok": N_TOK,
        "tokens_per_arm": N_TOK * (len(SOLO_FIXTURES) + sum(BATCH_WIDTHS)), "deterministic_parity": False,
        "G1_exact_H_vs_C": g1, "G2_self_H_vs_H_spec0": g2,
        "info_self_C": self_c, "info_self_P": self_p,
        "info_H_vs_plain_d3ddafb4": h_vs_p, "info_C_vs_plain_d3ddafb4": c_vs_p,
        "drafts": dr, "engine_info": info, "problems": problems,
        "G1_pass": all(v["exact"] for v in g1.values()), "G2_pass": all(v["exact"] for v in g2.values()),
    }
    summary["passed"] = summary["G1_pass"] and summary["G2_pass"] and not problems
    (OUT / "parity-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    flat = lambda a, m: [t for r in data(rows[(a, m)]) for t in r["ids"]]
    (OUT / "spec0_parity.json").write_text(json.dumps({"token_ids": flat("H", "spec0"), "reference_token_ids": flat("C", "spec0")}) + "\n")
    (OUT / "spec8_parity.json").write_text(json.dumps({
        "token_ids": [t for m in SPEC_MODES for t in flat("H", m)],
        "reference_token_ids": [t for m in SPEC_MODES for t in flat("C", m)]}) + "\n")
    short = lambda d: {m: v["total"]["match"] + f' div={v["total"]["rows_diverged"]}/{v["total"]["rows"]}' for m, v in d.items()}
    print(json.dumps({"passed": summary["passed"], "G1": short(g1), "G2": short(g2), "H_vs_P": short(h_vs_p),
                      "C_vs_P": short(c_vs_p), "problems": problems,
                      "tpw_c8": {k: v["tokens_per_window"] for k, v in dr.items() if k.endswith("_c8") and v["windows"]}}))


if __name__ == "__main__":
    main()
