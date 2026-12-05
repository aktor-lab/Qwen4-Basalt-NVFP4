"""Item #279 Tier-1 exact parity on RTX 5060 Ti box (S128 + S256): d3ddafb4 (RC2 + auto dflash2-nvfp4 default, CAS 4e5d07d2)
vs toolchain-matched RC2 6278d542 (CAS 58785f8d), bundled-DF2 pack 85d2c8607e, --deterministic-parity.
Required (per slots): B default == B --drafter dflash2-nvfp4 == B --spec 0 on every row incl. the 8-slot bgen8 round.
Cross/attribution (always run): A --spec 0 == B --spec 0, A --drafter dflash2-nvfp4 == B default, A default recorded.
Writes logs/gate279-summary.json, logs/gate_spec0.json, logs/gate_spec8.json (fast_gate.py parity inputs).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: [SLOTS=128,256]
"""
import csv, hashlib, json, pathlib, subprocess, sys

ROOT = pathlib.Path("<work>/qwen4-bench/item279")
LOGS = ROOT / "logs"
SLOTS = (sys.argv[1] if len(sys.argv) > 1 else "128,256").split(",")
LEGS = [("B-default", "cand", "default"), ("B-df2nvfp4", "cand", "df2nvfp4"), ("B-spec0", "cand", "spec0"),
        ("A-spec0", "base", "spec0"), ("A-df2nvfp4", "base", "df2nvfp4"), ("A-default", "base", "default")]
REQUIRED = [("B-default", "B-df2nvfp4"), ("B-default", "B-spec0")]
CROSS = [("B-spec0", "A-spec0"), ("B-default", "A-df2nvfp4"), ("A-df2nvfp4", "A-spec0"), ("A-default", "A-spec0")]


def err(m):
    print(m, file=sys.stderr, flush=True)


def leg(slots, name, arm, variant):
    tag = f"S{slots}-{name}"
    jp = LOGS / f"{tag}.json"
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(["./run-0fc3f1.sh", "leg279.py", tag, arm, slots, variant], cwd=ROOT, stdout=sys.stderr).returncode
    try:
        d = json.loads(jp.read_text())
    except Exception:
        d = None
    frees = []
    gp = LOGS / f"{tag}.gpu"
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            try:
                frees.append(int(float(row[1])))
            except (ValueError, IndexError):
                pass
    ok = rc == 0 and d is not None and not d.get("crash") and d.get("rows")
    err(f"{'OK' if ok else 'FAIL':4s} {tag} rc={rc} ready={d and d.get('ready_s')} drafts={d and d.get('drafts_accepted')}/"
        f"{d and d.get('drafts_offered')} minfree={min(frees) if frees else None} drafter={(d or {}).get('drafter_lines', [])[:2]}")
    return dict(d or {}, tag=tag, rc=rc, ok=bool(ok), min_free_mib=min(frees) if frees else None)


def compare(x, y):
    det = {}
    for k in x["rows"]:
        a, b = x["rows"][k], y["rows"].get(k, [])
        n = min(len(a), len(b))
        fd = next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)
        det[k] = dict(equal=a == b, len=len(a), matched=sum(p == q for p, q in zip(a, b)), first_diff=fd)
        if fd is not None:
            det[k]["diff_window"] = {"x": a[max(0, fd - 4):fd + 6], "y": b[max(0, fd - 4):fd + 6]}
    return dict(all_equal=all(v["equal"] for v in det.values()), equal_rows=sum(v["equal"] for v in det.values()),
                rows=len(det), tokens=sum(v["len"] for v in det.values()),
                equal_tokens=sum(v["len"] for v in det.values() if v["equal"]),
                matched_tokens=sum(v["matched"] for v in det.values()),
                bgen8_equal_tokens=sum(v["len"] for k, v in det.items() if k.startswith("bgen8") and v["equal"]),
                bgen8_tokens=sum(v["len"] for k, v in det.items() if k.startswith("bgen8")),
                diverged=[k for k, v in det.items() if not v["equal"]], detail=det)


def flat(r):
    return [t for k in r["rows"] for t in r["rows"][k]]


def main():
    res, summ, ok = {}, dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], item=279,
                             candidate="d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c", candidate_cas="4e5d07d2",
                             baseline="6278d54247f615a6103b7b917b87d6d173cfa13d", baseline_cas="58785f8d",
                             pack="jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e (sha256 40f7b2c0...dee9)", slots=SLOTS,
                             legs={}, pairs={}), True
    for sl in SLOTS:
        for name, arm, variant in LEGS:
            r = leg(sl, name, arm, variant)
            res[(sl, name)] = r
            summ["legs"][r["tag"]] = {k: v for k, v in r.items() if k not in ("rows", "args")}
            if not r["ok"]:
                ok = False
        for x, y in REQUIRED + CROSS:
            if res[(sl, x)]["ok"] and res[(sl, y)]["ok"]:
                c = compare(res[(sl, x)], res[(sl, y)])
                summ["pairs"][f"S{sl} {x} vs {y}"] = c
                err(f"CMP  S{sl} {x} vs {y}: rows {c['equal_rows']}/{c['rows']} tokens {c['equal_tokens']}/{c['tokens']} "
                    f"bgen8 {c['bgen8_equal_tokens']}/{c['bgen8_tokens']} diverged={c['diverged']}")
                if (x, y) in REQUIRED and not c["all_equal"]:
                    ok = False
            elif (x, y) in REQUIRED:
                ok = False
    summ["required_pass"] = ok
    summ["digests"] = {f"S{s}-{n}": hashlib.sha256(",".join(map(str, flat(r))).encode()).hexdigest()[:16]
                       for (s, n), r in res.items() if r["ok"]}
    (LOGS / "gate279-summary.json").write_text(json.dumps(summ, indent=1) + "\n")

    def cat(name):
        return [t for sl in SLOTS if res[(sl, name)]["ok"] for t in flat(res[(sl, name)])]
    (LOGS / "gate_spec0.json").write_text(json.dumps({"token_ids": cat("B-default"), "reference_token_ids": cat("B-spec0")}))
    (LOGS / "gate_spec8.json").write_text(json.dumps({"token_ids": cat("B-default"), "reference_token_ids": cat("B-df2nvfp4")}))
    err(f"GATE279 required_pass={ok}")
    print(json.dumps({p: [s["equal_rows"], s["rows"], s["equal_tokens"], s["tokens"]] for p, s in summ["pairs"].items()}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
