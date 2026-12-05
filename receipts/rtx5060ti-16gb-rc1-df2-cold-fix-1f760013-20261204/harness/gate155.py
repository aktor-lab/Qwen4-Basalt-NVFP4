"""Item #155 Tier-1 Exact Parity Gate on brain:0 (S128, CPU-tier misses, candidate 1f760013).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).

Usage:
  gate155.py fast_spec0   # Runs dec_moe_parity --a3b + S128 c=4 spec0 H/D A/A + device vs host, emits JSON for fast_gate.py
  gate155.py fast_spec8   # Runs S128 c=4 spec8 MTP & DFlash2 H/D A/A + vs spec0 oracle, emits JSON for fast_gate.py
"""
import json, os, pathlib, re, subprocess, sys

ROOT = pathlib.Path("/home/lasse/runs/item155-df2-cold-fix")
LOGS = ROOT / "logs"
REF_IDS_PATH = pathlib.Path("/home/lasse/runs/item106-rc1-unified-4e74c440/logs/all-ids.jsonl")
ENGINE = os.environ.get(
    "ENGINE",
    "/cas/7fa04e21851494c74280feb1d2c9d3b1030fdef40c055a0c158c831cbc91fddf/basalt",
)
SLOTS = "128"
PIN = "a3b_down_stream_min=65"
DF2 = "df2_max_t=16,df2_solo_policy=0"
PLAN = {"H": "host_moe_plan=1", "D": "host_moe_plan=0"}
SPECS = {"s0": ("0", "none"), "mtp8": ("8", "mtp"), "df2t16": ("8", "df2")}
CRASH = ("SIGSEGV", "basalt crash", "Aborted", "core dumped", "out of memory", "CUDA_ERROR", "illegal memory")


def log_err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def load_ref_ids() -> dict[str, list[list[int]]]:
    refs = {}
    for line in REF_IDS_PATH.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        refs[d["tag"]] = d["output_ids"]
    return refs


def flatten(out_ids: list[list[int]]) -> list[int]:
    return [tok for row in out_ids for tok in row]


def run_arm_b() -> dict:
    tag = "armB-dec_moe_parity-a3b"
    jp = LOGS / f"{tag}.json"
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(["./run-item155.sh", "armB155.py", tag], cwd=ROOT, stdout=sys.stderr).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else {}
    ok = rc == 0 and bool(d.get("all_bitwise_equal"))
    log_err(f"{'OK' if ok else 'FAIL':4s} {tag:34s} rc={rc} eq={d.get('checks_equal')} widths={d.get('widths')}")
    if not ok:
        raise RuntimeError(f"armB dec_moe_parity failed: rc={rc}, data={d}")
    return d


def run_identity(mode: str, sname: str, plan: str, rep: str) -> dict:
    det = 1
    spec, drafter = SPECS[sname]
    exp = ",".join([PLAN[plan], PIN] + ([DF2] if drafter == "df2" else []))
    tag = f"S{SLOTS}-{mode}-{sname}-{plan}-det{det}-{rep}"
    jp = LOGS / f"{tag}.json"
    rc = 0
    if not (jp.exists() and jp.read_text().strip()):
        rc = subprocess.run(
            ["./run-item155.sh", "identity.py", tag, ENGINE, SLOTS, spec, drafter, mode, str(det), exp],
            cwd=ROOT,
            stdout=sys.stderr,
        ).returncode
    d = json.loads(jp.read_text()) if jp.exists() and jp.read_text().strip() else None
    txt = "".join(
        (LOGS / f"{tag}.{e}").read_text(errors="replace") + "\n"
        for e in ("err", "error")
        if (LOGS / f"{tag}.{e}").exists()
    )
    crashed = any(w in txt for w in CRASH)
    out = d.get("output_ids") if d else None
    n = 4 if mode == "batch" else 3
    complete = rc == 0 and not crashed and isinstance(out, list) and len(out) == n and all(0 < len(r) <= 128 for r in out)
    hits = [tuple(map(int, m)) for m in re.findall(r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", txt)]
    lookups = sum(b for _, b in hits)
    nhits = sum(a for a, _ in hits)
    dm_off = re.findall(r"device-planned MoE tail is off: (.*)", txt)
    dm_on = "the MoE tail planned on the device" in txt
    seq = [int(x) for x in re.findall(r"captured the batch window for (\d+) rows", txt)]
    rg_m = re.findall(r"basalt batch: round groups: 1 groups x(\d+), 2 groups x(\d+), 3 groups x(\d+), 4 groups x(\d+)", txt)
    round_groups = [int(x) for x in rg_m[-1]] if rg_m else None
    round_groups_line = re.findall(r"basalt batch: round groups:.*", txt)[-1] if rg_m else None
    rg_ok = round_groups is not None and sum(round_groups) > 0
    t4_overlap = 4 in seq
    acc_m = re.findall(r"drafts accepted (\d+) of (\d+)", txt)
    drafts_accepted = sum(int(a) for a, _ in acc_m) if acc_m else 0
    drafts_offered = sum(int(o) for _, o in acc_m) if acc_m else 0
    gp = LOGS / f"{tag}.gpu"
    rows = [l.split(",") for l in gp.read_text().splitlines() if l.count(",") >= 6] if gp.exists() else []
    res = dict(
        tag=tag, mode=mode, spec=sname, plan=plan, det=det, slots=int(SLOTS), exp=exp, rc=rc,
        crashed=crashed, complete=complete,
        decode_lookups=lookups, decode_hits=nhits, decode_misses=lookups - nhits,
        dm_tail_off_reasons=sorted(set(dm_off)), dm_tail_device=dm_on,
        windows=sorted(set(re.findall(r"captured the (\d+-token window|batch window for \d+ rows)", txt))),
        batch_row_width_sequence=seq, t4_overlap=t4_overlap,
        round_groups=round_groups, round_groups_ok=rg_ok, round_groups_line=round_groups_line,
        drafts_accepted=drafts_accepted, drafts_offered=drafts_offered,
        min_free_mib=min(int(float(r[1])) for r in rows) if rows else None,
        max_power_w=max(float(r[4]) for r in rows if r[4].strip().replace(".", "").isdigit()) if rows else None,
        power_limit_w=rows[0][6].strip() if rows else None,
        vault_unchanged=(
            (LOGS / f"{tag}.vault.before").read_bytes() == (LOGS / f"{tag}.vault.after").read_bytes()
            if (LOGS / f"{tag}.vault.after").exists()
            else None
        ),
        output_ids=out,
        err_tail=txt.splitlines()[-8:] if not complete else [],
    )
    status = "OK" if complete else "FAIL"
    log_err(
        f"{status:4s} {tag:34s} rc={rc} misses={res['decode_misses']}/{lookups} "
        f"dm_dev={dm_on} rg={round_groups} t4={t4_overlap} drafts={drafts_accepted}/{drafts_offered} min_free={res['min_free_mib']}"
    )
    return res


def cmp(name: str, a: dict | None, b: dict | None, require_same_groups: bool = False) -> dict:
    if not a or not b or not a.get("complete") or not b.get("complete"):
        log_err(f"CMP  {name:44s} pass=False incomplete")
        return dict(name=name, a=a and a["tag"], b=b and b["tag"], reason="incomplete_or_crashed", **{"pass": False})
    oa, ob = a["output_ids"], b["output_ids"]
    diffs = [
        next((i for i, (x, y) in enumerate(zip(r1, r2)) if x != y), None if len(r1) == len(r2) else min(len(r1), len(r2)))
        for r1, r2 in zip(oa, ob)
    ]
    total = sum(max(len(r1), len(r2)) for r1, r2 in zip(oa, ob))
    matched = sum(sum(1 for x, y in zip(r1, r2) if x == y) for r1, r2 in zip(oa, ob))
    ids_ok = diffs == [None] * len(oa)
    rg_a, rg_b = a.get("round_groups"), b.get("round_groups")
    rg_present = a.get("round_groups_ok") and b.get("round_groups_ok")
    rg_match = (rg_a == rg_b) if rg_present else False
    t4_ok = a.get("t4_overlap") and b.get("t4_overlap")
    ok = ids_ok and rg_present and t4_ok and (rg_match if require_same_groups else True)
    log_err(f"CMP  {name:44s} pass={ok!s:5s} matched={matched}/{total} first_diff={diffs} rg_a={rg_a} rg_b={rg_b} rg_eq={rg_match}")
    return dict(
        name=name, a=a["tag"], b=b["tag"], matched=matched, total=total, first_diff=diffs,
        round_groups_a=rg_a, round_groups_b=rg_b, round_groups_equal=rg_match,
        require_same_groups=require_same_groups, t4_overlap_both=t4_ok, **{"pass": ok},
    )


def run_phase(phase: str) -> tuple[dict, dict[str, dict]]:
    R: dict[str, dict] = {}
    comps: list[dict] = []
    stop = False

    def go(mode: str, s: str, p: str, r: str):
        nonlocal stop
        if stop:
            return None
        x = run_identity(mode, s, p, r)
        R[x["tag"]] = x
        with open(LOGS / "all-ids.jsonl", "a") as f:
            f.write(json.dumps({k: x[k] for k in ("tag", "complete", "output_ids")}) + "\n")
        if not x["complete"] or not x["round_groups_ok"] or not x["t4_overlap"] or x["decode_misses"] <= 0:
            stop = True
        if p == "D" and not x["dm_tail_device"]:
            stop = True
        if s != "s0" and (x["drafts_offered"] <= 0 or x["drafts_accepted"] <= 0):
            stop = True
        return x

    def gate(name: str, a, b, require_same_groups: bool = False):
        nonlocal stop
        if stop and (a is None or b is None):
            comps.append(dict(name=name, reason="not_run_after_failure", **{"pass": False}))
            return
        c = cmp(name, a, b, require_same_groups=require_same_groups)
        comps.append(c)
        if not c["pass"]:
            stop = True

    if phase == "batchAA":
        ha = go("batch", "s0", "H", "A")
        hb = go("batch", "s0", "H", "B")
        gate("batch_s0_host_AA", ha, hb, require_same_groups=True)
        da = go("batch", "s0", "D", "A")
        db = go("batch", "s0", "D", "B")
        gate("batch_s0_device_AA", da, db, require_same_groups=True)
        gate("batch_s0_device_vs_host", ha, da, require_same_groups=False)
    elif phase == "batchspec":
        ha = run_identity("batch", "s0", "H", "A")
        R[ha["tag"]] = ha
        for s in ("mtp8", "df2t16"):
            for p in "HD":
                pname = "host" if p == "H" else "device"
                xa = go("batch", s, p, "A")
                gate(f"batch_{s}_{pname}_A_vs_s0_host", ha, xa, require_same_groups=False)
                xb = go("batch", s, p, "B")
                gate(f"batch_{s}_{pname}_AA", xa, xb, require_same_groups=True)
    else:
        raise ValueError(phase)

    runs = list(R.values())
    miss_ok = bool(runs) and all(r["decode_misses"] > 0 for r in runs if r["complete"])
    rg_all_ok = bool(runs) and all(r["round_groups_ok"] and r["t4_overlap"] for r in runs if r["complete"])
    dm_all_ok = all((r["plan"] != "D") or r["dm_tail_device"] for r in runs if r["complete"])
    draft_ok = all((r["spec"] == "s0") or (r["drafts_offered"] > 0 and r["drafts_accepted"] > 0) for r in runs if r["complete"])
    summary = dict(
        authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"],
        item=155,
        candidate="1f76001369a8286433ddb134be93c0a9c12991f4",
        engine=ENGINE,
        phase=phase,
        slots=int(SLOTS),
        runs={r["tag"]: {k: v for k, v in r.items() if k != "output_ids"} for r in runs},
        comparisons=comps,
        cpu_tier_misses_all_runs=miss_ok,
        round_groups_and_t4_all_runs=rg_all_ok,
        dm_device_all_D_runs=dm_all_ok,
        draft_use_observed_all_spec_runs=draft_ok,
        gate_matched=sum(c.get("matched", 0) for c in comps),
        gate_total=sum(c.get("total", 0) for c in comps),
        gate_pass=miss_ok and rg_all_ok and dm_all_ok and draft_ok and not stop and all(c["pass"] for c in comps),
        gate_failed=[c["name"] for c in comps if not c["pass"]],
    )
    (LOGS / f"gate-{phase}-S{SLOTS}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log_err(f"GATE {phase} S{SLOTS} PASS={summary['gate_pass']} {summary['gate_matched']}/{summary['gate_total']} failed={summary['gate_failed']}")
    return summary, R


def main():
    cmd = sys.argv[1]
    refs = load_ref_ids()
    if cmd == "fast_spec0":
        arm_b = run_arm_b()
        summary, R = run_phase("batchAA")
        if not summary["gate_pass"]:
            sys.exit(1)
        tags = ["S128-batch-s0-H-det1-A", "S128-batch-s0-H-det1-B", "S128-batch-s0-D-det1-A", "S128-batch-s0-D-det1-B"]
        cand_ids = [tok for t in tags for tok in flatten(R[t]["output_ids"])]
        ref_ids = [tok for t in tags for tok in flatten(refs[t])]
        print(json.dumps({
            "token_ids": cand_ids,
            "reference_token_ids": ref_ids,
            "arm_b_checks_equal": arm_b["checks_equal"],
            "gate_matched": summary["gate_matched"],
            "gate_total": summary["gate_total"],
        }))
    elif cmd == "fast_spec8":
        summary, R = run_phase("batchspec")
        if not summary["gate_pass"]:
            sys.exit(1)
        tags = [
            "S128-batch-mtp8-H-det1-A", "S128-batch-mtp8-H-det1-B",
            "S128-batch-mtp8-D-det1-A", "S128-batch-mtp8-D-det1-B",
            "S128-batch-df2t16-H-det1-A", "S128-batch-df2t16-H-det1-B",
            "S128-batch-df2t16-D-det1-A", "S128-batch-df2t16-D-det1-B",
        ]
        cand_ids = [tok for t in tags for tok in flatten(R[t]["output_ids"])]
        ref_ids = [tok for t in tags for tok in flatten(refs[t])]
        print(json.dumps({
            "token_ids": cand_ids,
            "reference_token_ids": ref_ids,
            "gate_matched": summary["gate_matched"],
            "gate_total": summary["gate_total"],
        }))
    else:
        raise SystemExit(f"unknown cmd: {cmd}")


if __name__ == "__main__":
    main()
