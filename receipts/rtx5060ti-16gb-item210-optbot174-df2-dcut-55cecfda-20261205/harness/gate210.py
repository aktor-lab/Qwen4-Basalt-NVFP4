"""Item #210 Tier-1 exact parity gate on brain:0 (S128, --deterministic-parity, c=1 solo GEN + c=4 BGEN).
Candidate 55cecfda (optbot174 D-cut adaptive verify) with --exp df2_dcut=1 vs df2_dcut=0 vs the RC1 4e74c440 oracle.
c=4 oracle = Item #106 RC1 all-ids.jsonl (same binary, sha256 72cc3331..., as this item's baseline).
c=1 oracle = RC1 4e74c440 spec 0 solo, re-run here (/cas/base/basalt).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).

Usage: gate210.py spec0 | spec8   -> prints JSON {token_ids, reference_token_ids, ...} for fast_gate.py.
Fails closed (exit 1) on any crash, missing CPU misses, missing device tail, missing drafts, or token mismatch.
"""
import json, pathlib, re, subprocess, sys

ROOT = pathlib.Path("/home/lasse/qwen4-bench/item210")
LOGS = ROOT / "logs"
REF = pathlib.Path("/home/lasse/runs/item106-rc1-unified-4e74c440/logs/all-ids.jsonl")
ENGINES = {"rc1": "/cas/base/basalt", "cand": "/cas/cand/basalt"}
SLOTS = "128"
PIN = "a3b_down_stream_min=65"
DF2 = "df2_max_t=16,df2_solo_policy=0"
PLAN = {"H": "host_moe_plan=1", "D": "host_moe_plan=0"}
SPECS = {"s0": ("0", "none"), "df2t16": ("8", "df2")}
DCUT = {"-": [], "dc0": ["df2_dcut=0"], "dc1": ["df2_dcut=1"]}
CRASH = ("SIGSEGV", "basalt crash", "Aborted", "core dumped", "out of memory", "CUDA_ERROR", "illegal memory")
# (engine, spec, dcut, plan, mode, rep)
PHASES = {
    "spec0": [("rc1", "s0", "-", "D", "solo", "A"),       # c=1 oracle
              ("cand", "s0", "-", "D", "solo", "A"),
              ("cand", "s0", "-", "D", "batch", "A"),
              ("cand", "s0", "-", "H", "batch", "A")],
    "spec8": [("cand", "df2t16", "dc0", "D", "solo", "A"),
              ("cand", "df2t16", "dc1", "D", "solo", "A"),
              ("cand", "df2t16", "dc0", "D", "batch", "A"),
              ("cand", "df2t16", "dc1", "D", "batch", "A"),
              ("cand", "df2t16", "dc1", "D", "batch", "B"),
              ("cand", "df2t16", "dc1", "H", "batch", "A")],
}


def err(m):
    print(m, file=sys.stderr, flush=True)


def run(eng, sname, dcut, plan, mode, rep):
    spec, drafter = SPECS[sname]
    exp = ",".join([PLAN[plan], PIN] + ([DF2] if drafter == "df2" else []) + DCUT[dcut])
    tag = f"S{SLOTS}-{mode}-{eng}-{sname}{'' if dcut == '-' else '-' + dcut}-{plan}-det1-{rep}"
    jp = LOGS / f"{tag}.json"
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(["./run-item210.sh", "identity.py", tag, ENGINES[eng], SLOTS, spec, drafter, mode, "1", exp],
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
    r = dict(tag=tag, engine=eng, mode=mode, rc=rc, crashed=crashed, complete=complete, exp=exp,
             decode_lookups=lookups, decode_misses=lookups - nhits,
             dm_tail_device="the MoE tail planned on the device" in txt,
             round_groups=[int(x) for x in rg[-1]] if rg else None,
             batch_rows=sorted({int(x) for x in re.findall(r"captured the batch window for (\d+) rows", txt)}),
             drafts_accepted=sum(int(a) for a, _ in acc), drafts_offered=sum(int(o) for _, o in acc),
             dcut_lines=sorted(set(l.strip() for l in txt.splitlines() if re.search(r"dcut|d-cut|verify width", l, re.I)))[:12],
             min_free_mib=min(int(float(x[1])) for x in rows) if rows else None,
             output_ids=out, err_tail=txt.splitlines()[-8:] if not complete else [])
    err(f"{'OK' if complete else 'FAIL':4s} {tag} rc={rc} misses={r['decode_misses']}/{lookups} dm_dev={r['dm_tail_device']} "
        f"rg={r['round_groups']} rows={r['batch_rows']} drafts={r['drafts_accepted']}/{r['drafts_offered']} min_free={r['min_free_mib']}")
    with open(LOGS / "all-ids.jsonl", "a") as f:
        f.write(json.dumps({k: r[k] for k in ("tag", "complete", "output_ids")}) + "\n")
    return r


def main():
    phase = sys.argv[1]
    refs = {}
    for line in REF.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            refs[d["tag"]] = d["output_ids"]
    oracle_b = refs["S128-batch-s0-H-det1-A"]
    solo_oracle_tag = "S128-solo-rc1-s0-D-det1-A"
    cand, ref, checks, ok = [], [], [], True
    for eng, sname, dcut, plan, mode, rep in PHASES[phase]:
        r = run(eng, sname, dcut, plan, mode, rep)
        sane = r["complete"] and (mode == "solo" or r["decode_misses"] > 0) and (plan != "D" or mode == "solo" or r["dm_tail_device"]) and \
            (sname == "s0" or (r["drafts_offered"] > 0 and r["drafts_accepted"] > 0))
        out = r["output_ids"] or []
        if mode == "batch":
            refs_tag = refs[f"S{SLOTS}-batch-{sname}-{plan}-det1-{rep}"]  # Item #106 RC1, same spec/plan/rep
            oracle = oracle_b
        else:
            jp = LOGS / f"{solo_oracle_tag}.json"
            oracle = json.loads(jp.read_text())["output_ids"] if jp.exists() and jp.read_text().strip() else None
            refs_tag = oracle
        if refs_tag is None:
            sane = False
            refs_tag = oracle = []
        m_tag = sum(x == y for a, b in zip(out, refs_tag) for x, y in zip(a, b))
        n_tag = sum(len(b) for b in refs_tag)
        m_s0 = sum(x == y for a, b in zip(out, oracle) for x, y in zip(a, b))
        eq = sane and out == refs_tag and out == oracle
        checks.append(dict({k: v for k, v in r.items() if k != "output_ids"}, sane=sane,
                           vs_rc1_same_tag=f"{m_tag}/{n_tag}", vs_rc1_spec0_oracle=f"{m_s0}/{n_tag}", **{"pass": eq}))
        err(f"CMP  {r['tag']} vs RC1(4e74c440) same-tag {m_tag}/{n_tag}, vs spec0 oracle {m_s0}/{n_tag} pass={eq}")
        if r["tag"] != solo_oracle_tag:  # the oracle run itself is not a candidate token
            cand += [t for row in out for t in row]
            ref += [t for row in refs_tag for t in row]
        if not eq:
            ok = False
            break  # abort on first mismatch
    summ = dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], item=210,
                candidate="55cecfda43f8a0f0d974c9a42e3cac5db20a7827", baseline="4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
                phase=phase, checks=checks, gate_pass=ok,
                matched=sum(int(c["vs_rc1_same_tag"].split("/")[0]) for c in checks if c["tag"] != solo_oracle_tag),
                total=sum(int(c["vs_rc1_same_tag"].split("/")[1]) for c in checks if c["tag"] != solo_oracle_tag))
    (LOGS / f"gate-{phase}-S128-summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    err(f"GATE {phase} PASS={ok} {summ['matched']}/{summ['total']}")
    if not ok:
        sys.exit(1)
    print(json.dumps({"token_ids": cand, "reference_token_ids": ref, "gate_matched": summ["matched"], "gate_total": summ["total"]}))


if __name__ == "__main__":
    main()
