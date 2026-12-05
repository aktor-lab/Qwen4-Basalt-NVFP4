"""Item #196 Tier-1 exact parity gate on brain:0 (S128, c=4 BGEN, --deterministic-parity).
Candidate 4cec02b5 (lm-head-q80-mma-wide-m64-sm120) vs baseline oracle = Item #106 RC1 4e74c440 all-ids.jsonl
(the same binary, sha256 72cc3331..., as this item's baseline). Equal collaborators: Lasse (Maxrio9) and
Niklas Lenz (Nipale-ai, @niklaslenz_ai).

Usage: gate196.py spec0 | spec8   -> prints JSON {token_ids, reference_token_ids, ...} for fast_gate.py.
Fails closed (exit 1) on any crash, missing CPU misses, missing device tail, missing drafts, or token mismatch.
"""
import json, pathlib, re, subprocess, sys

ROOT = pathlib.Path("/home/lasse/qwen4-bench/item196")
LOGS = ROOT / "logs"
REF = pathlib.Path("/home/lasse/runs/item106-rc1-unified-4e74c440/logs/all-ids.jsonl")
ENGINE = "/cas/cand/basalt"
SLOTS = "128"
PIN = "a3b_down_stream_min=65"
DF2 = "df2_max_t=16,df2_solo_policy=0"
PLAN = {"H": "host_moe_plan=1", "D": "host_moe_plan=0"}
SPECS = {"s0": ("0", "none"), "df2t16": ("8", "df2")}
CRASH = ("SIGSEGV", "basalt crash", "Aborted", "core dumped", "out of memory", "CUDA_ERROR", "illegal memory")
PHASES = {
    "spec0": [("s0", "D", "A"), ("s0", "D", "B"), ("s0", "H", "A")],
    "spec8": [("df2t16", "D", "A"), ("df2t16", "D", "B"), ("df2t16", "H", "A")],
}


def err(m):
    print(m, file=sys.stderr, flush=True)


def run(sname, plan, rep):
    spec, drafter = SPECS[sname]
    exp = ",".join([PLAN[plan], PIN] + ([DF2] if drafter == "df2" else []))
    tag = f"S{SLOTS}-batch-{sname}-{plan}-det1-{rep}"
    jp = LOGS / f"{tag}.json"
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(["./run-item196.sh", "identity.py", tag, ENGINE, SLOTS, spec, drafter, "batch", "1", exp],
                            cwd=ROOT, stdout=sys.stderr).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = "".join((LOGS / f"{tag}.{e}").read_text(errors="replace") + "\n" for e in ("err", "error") if (LOGS / f"{tag}.{e}").exists())
    out = d.get("output_ids") if d else None
    crashed = any(w in txt for w in CRASH)
    complete = rc == 0 and not crashed and isinstance(out, list) and len(out) == 4 and all(0 < len(r) <= 128 for r in out)
    hits = [tuple(map(int, m)) for m in re.findall(r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", txt)]
    lookups, nhits = sum(b for _, b in hits), sum(a for a, _ in hits)
    acc = re.findall(r"drafts accepted (\d+) of (\d+)", txt)
    rg = re.findall(r"basalt batch: round groups: 1 groups x(\d+), 2 groups x(\d+), 3 groups x(\d+), 4 groups x(\d+)", txt)
    gp = LOGS / f"{tag}.gpu"
    rows = [l.split(",") for l in gp.read_text().splitlines() if l.count(",") >= 6] if gp.exists() else []
    r = dict(tag=tag, rc=rc, crashed=crashed, complete=complete, exp=exp,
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


def main():
    phase = sys.argv[1]
    refs = {}
    for line in REF.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            refs[d["tag"]] = d["output_ids"]
    oracle_s0 = refs["S128-batch-s0-H-det1-A"]
    cand, ref, checks, ok = [], [], [], True
    for sname, plan, rep in PHASES[phase]:
        r = run(sname, plan, rep)
        sane = r["complete"] and r["decode_misses"] > 0 and (plan != "D" or r["dm_tail_device"]) and \
            (sname == "s0" or (r["drafts_offered"] > 0 and r["drafts_accepted"] > 0))
        refs_tag = refs[r["tag"]]
        out = r["output_ids"] or []
        m_tag = sum(x == y for a, b in zip(out, refs_tag) for x, y in zip(a, b))
        n_tag = sum(len(b) for b in refs_tag)
        m_s0 = sum(x == y for a, b in zip(out, oracle_s0) for x, y in zip(a, b))
        eq = sane and out == refs_tag and out == oracle_s0
        checks.append(dict({k: v for k, v in r.items() if k != "output_ids"}, sane=sane,
                           vs_base_same_tag=f"{m_tag}/{n_tag}", vs_base_spec0_oracle=f"{m_s0}/{n_tag}", **{"pass": eq}))
        err(f"CMP  {r['tag']} vs base(4e74c440) same-tag {m_tag}/{n_tag}, vs spec0 oracle {m_s0}/{n_tag} pass={eq}")
        cand += [t for row in out for t in row]
        ref += [t for row in refs_tag for t in row]
        if not eq:
            ok = False
            break  # abort on first mismatch
    summ = dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], item=196,
                candidate="4cec02b51f78600f31088c925dfa4a4ed8fbbda9", baseline="4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
                phase=phase, checks=checks, gate_pass=ok,
                matched=sum(int(c["vs_base_same_tag"].split("/")[0]) for c in checks),
                total=sum(int(c["vs_base_same_tag"].split("/")[1]) for c in checks))
    (LOGS / f"gate-{phase}-S128-summary.json").write_text(json.dumps(summ, indent=2) + "\n")
    err(f"GATE {phase} PASS={ok} {summ['matched']}/{summ['total']}")
    if not ok:
        sys.exit(1)
    print(json.dumps({"token_ids": cand, "reference_token_ids": ref, "gate_matched": summ["matched"], "gate_total": summ["total"]}))


if __name__ == "__main__":
    main()
