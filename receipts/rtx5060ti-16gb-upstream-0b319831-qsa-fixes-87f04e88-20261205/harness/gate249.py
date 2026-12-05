"""Internal run Tier-1 exact parity gate on RTX 5060 Ti box (S128 + S256, --deterministic-parity, c=1 solo GEN + c=4 BGEN).
Candidate 87f04e88 (private lab engine opt/qwen4-upstream-0b319831-qsa-fixes, CAS 33f5f8bf) vs toolchain-matched parent 20031013
(CAS 44a9f3cb, "base" arm), both run here on the glibc 2.44 overlay. RC2 champion 6278d542 (CAS a47d58bb, "champ") is run
informationally at S128 c=4 (not gating). Oracle = parent spec 0 (same mode and slots). Every candidate run must equal the baseline run of the same config AND the spec-0 oracle.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).

Usage: gate249.py spec0 | spec8 [SLOTS=128,256]   -> prints JSON {token_ids, reference_token_ids, ...} for fast_gate.py.
Fails closed (exit 1) on any crash, missing CPU misses, missing device tail, missing drafts, or token mismatch.
"""
import json, pathlib, re, subprocess, sys

ROOT = pathlib.Path("<work>/qwen4-bench/run")
LOGS = ROOT / "logs"
ENGINES = {"base": "/cas/base/basalt", "cand": "/cas/cand/basalt", "champ": "/cas/champ/basalt"}
SLOTS = "128"
INFO = {"champ"}  # informational, never gating
PIN = "a3b_down_stream_min=65"
DF2 = "df2_max_t=16,df2_solo_policy=0"
PLAN = {"H": "host_moe_plan=1", "D": "host_moe_plan=0"}
SPECS = {"s0": ("0", "none"), "mtp": ("8", "mtp"), "df2t16": ("8", "df2")}
CRASH = ("SIGSEGV", "basalt crash", "Aborted", "core dumped", "out of memory", "CUDA_ERROR", "illegal memory")
# (engine, spec, plan, mode, rep)
PHASES = {
    "spec0": [("base", "s0", "D", "solo", "A"),    # c=1 oracle
              ("cand", "s0", "D", "solo", "A"),
              ("base", "s0", "D", "batch", "A"),   # c=4 oracle
              ("cand", "s0", "D", "batch", "A"),
              ("cand", "s0", "D", "batch", "B"),   # A/A
              ("base", "s0", "H", "batch", "A"),
              ("cand", "s0", "H", "batch", "A"),
              ("champ", "s0", "D", "batch", "A")],
    "spec8": [("base", "mtp", "D", "solo", "A"),
              ("cand", "mtp", "D", "solo", "A"),
              ("base", "mtp", "D", "batch", "A"),
              ("cand", "mtp", "D", "batch", "A"),
              ("cand", "mtp", "D", "batch", "B"),
              ("base", "df2t16", "D", "solo", "A"),
              ("cand", "df2t16", "D", "solo", "A"),
              ("base", "df2t16", "D", "batch", "A"),
              ("cand", "df2t16", "D", "batch", "A"),
              ("cand", "df2t16", "D", "batch", "B"),  # A/A
              ("base", "df2t16", "H", "batch", "A"),
              ("cand", "df2t16", "H", "batch", "A"),
              ("champ", "df2t16", "D", "batch", "A")],
}


def err(m):
    print(m, file=sys.stderr, flush=True)


def tag_of(eng, sname, plan, mode, rep):
    return f"S{SLOTS}-{mode}-{eng}-{sname}-{plan}-det1-{rep}"


def load(tag):
    jp = LOGS / f"{tag}.json"
    return json.loads(jp.read_text())["output_ids"] if jp.exists() and jp.read_text().strip() else None


def run(eng, sname, plan, mode, rep):
    spec, drafter = SPECS[sname]
    exp = ",".join([PLAN[plan], PIN] + ([DF2] if drafter == "df2" else []))
    tag = tag_of(eng, sname, plan, mode, rep)
    jp = LOGS / f"{tag}.json"
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(["./run-3311bb.sh", "identity.py", tag, ENGINES[eng], SLOTS, spec, drafter, mode, "1", exp],
                            cwd=ROOT, stdout=sys.stderr).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = "".join((LOGS / f"{tag}.{e}").read_text(errors="replace") + "\n" for e in ("err", "error") if (LOGS / f"{tag}.{e}").exists())
    out = d.get("output_ids") if d else None
    crashed = any(w in txt for w in CRASH)
    n = 4 if mode == "batch" else 3
    complete = rc == 0 and not crashed and isinstance(out, list) and len(out) == n and all(0 < len(r) <= 128 for r in out)
    hits = [tuple(map(int, m)) for m in re.findall(r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", txt)]
    lookups, nhits = sum(b for _, b in hits), sum(a for a, _ in hits)
    acc = re.findall(r"drafts accepted (\d+) of (\d+)", txt)
    rg = re.findall(r"basalt batch: round groups: 1 groups x(\d+), 2 groups x(\d+), 3 groups x(\d+), 4 groups x(\d+)", txt)
    gp = LOGS / f"{tag}.gpu"
    rows = [l.split(",") for l in gp.read_text().splitlines() if l.count(",") >= 6] if gp.exists() else []
    r = dict(tag=tag, engine=eng, spec=sname, plan=plan, mode=mode, rep=rep, rc=rc, crashed=crashed, complete=complete, exp=exp,
             decode_lookups=lookups, decode_misses=lookups - nhits,
             dm_tail_device="the MoE tail planned on the device" in txt,
             round_groups=[int(x) for x in rg[-1]] if rg else None,
             batch_rows=sorted({int(x) for x in re.findall(r"captured the batch window for (\d+) rows", txt)}),
             drafts_accepted=sum(int(a) for a, _ in acc), drafts_offered=sum(int(o) for _, o in acc),
             min_free_mib=min(int(float(x[1])) for x in rows) if rows else None,
             output_ids=out, err_tail=txt.splitlines()[-8:] if not complete else [])
    err(f"{'OK' if complete else 'FAIL':4s} {tag} rc={rc} misses={r['decode_misses']}/{lookups} dm_dev={r['dm_tail_device']} "
        f"rg={r['round_groups']} rows={r['batch_rows']} drafts={r['drafts_accepted']}/{r['drafts_offered']} min_free={r['min_free_mib']}")
    with open(LOGS / "all-ids.jsonl", "a") as f:
        f.write(json.dumps({k: r[k] for k in ("tag", "complete", "output_ids")}) + "\n")
    return r


def match(a, b):
    return sum(x == y for p, q in zip(a, b) for x, y in zip(p, q)), sum(len(q) for q in b)


def main():
    global SLOTS
    phase = sys.argv[1]
    slots_list = (sys.argv[2] if len(sys.argv) > 2 else "128,256").split(",")
    cand, ref, checks, ok, info = [], [], [], True, []
    plan_runs = [(sl, *x) for sl in slots_list for x in PHASES[phase] if not (x[0] in INFO and sl != "128")]
    for sl, eng, sname, plan, mode, rep in plan_runs:
        if not ok:
            break
        SLOTS = sl
        r = run(eng, sname, plan, mode, rep)
        sane = r["complete"] and (mode == "solo" or r["decode_misses"] > 0) and (plan != "D" or mode == "solo" or r["dm_tail_device"]) and \
            (sname == "s0" or (r["drafts_offered"] > 0 and r["drafts_accepted"] > 0))
        out = r["output_ids"] or []
        oracle = load(tag_of("base", "s0", "D", mode, "A")) or []          # baseline spec-0 oracle, same mode
        same = load(tag_of("base", sname, plan, mode, "A")) or []           # baseline, same config
        m_s0, n_s0 = match(out, oracle)
        m_b, n_b = match(out, same)
        eq_oracle = bool(oracle) and out == oracle
        eq_base = bool(same) and out == same
        p = sane and eq_oracle and (eng == "base" or eq_base)
        checks.append(dict({k: v for k, v in r.items() if k != "output_ids"}, sane=sane,
                           vs_base_same_cfg=f"{m_b}/{n_b}", vs_base_spec0_oracle=f"{m_s0}/{n_s0}", **{"pass": p}))
        err(f"CMP  {r['tag']} vs parent(20031013) same-cfg {m_b}/{n_b}, vs spec0 oracle {m_s0}/{n_s0} pass={p}")
        if eng in INFO:
            info.append(checks.pop())
            continue
        if eng == "cand":
            cand += [t for row in out for t in row]
            ref += [t for row in same for t in row]
        if not p:
            ok = False  # abort on first mismatch (loop guard)
    cc = [c for c in checks if c["engine"] == "cand"]
    summ = dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], item=249, queue_item=214,
                candidate="87f04e88fb8f2d97805534b532bc513b105317c0", baseline="20031013d03097fde405d85559640d06bfeb8912",
                champion_info="6278d54247f615a6103b7b917b87d6d173cfa13d", slots=slots_list,
                phase=phase, checks=checks, champion_checks_informational=info, gate_pass=ok,
                matched=sum(int(c["vs_base_same_cfg"].split("/")[0]) for c in cc),
                total=sum(int(c["vs_base_same_cfg"].split("/")[1]) for c in cc),
                matched_vs_spec0_oracle_all_runs=sum(int(c["vs_base_spec0_oracle"].split("/")[0]) for c in checks),
                total_all_runs=sum(int(c["vs_base_spec0_oracle"].split("/")[1]) for c in checks))
    (LOGS / f"gate-{phase}-S{'-'.join(slots_list)}-summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    err(f"GATE {phase} PASS={ok} cand {summ['matched']}/{summ['total']}, all-runs vs oracle {summ['matched_vs_spec0_oracle_all_runs']}/{summ['total_all_runs']}")
    if not ok:
        sys.exit(1)
    print(json.dumps({"token_ids": cand, "reference_token_ids": ref, "gate_matched": summ["matched"], "gate_total": summ["total"]}))


if __name__ == "__main__":
    main()
