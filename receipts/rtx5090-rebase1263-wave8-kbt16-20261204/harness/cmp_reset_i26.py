"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #26: multi-request reset cells against a SEQUENCE-MATCHED oracle: the same 10-request sequence run on the
af7153c7 spec-0 engine in the same engine mode (max-running 8 / max-running 1).
af7153c7 has no --deterministic-parity (exit 2, "unknown argument"), so det cells are compared with the max-running 1
oracle for information and PASS on within-session determinism: every repeat of a prompt equals its first occurrence."""
import json, sys
from pathlib import Path
T = Path.home() / "qwen4-work/item26-screen/trials"
ORA = {"mr8": "base-spec0-mr8", "mr1": "base-spec0-mr1", "det": "base-spec0-mr1"}
def rows(tag): return json.loads((T / f"{tag}-reset" / "rows.json").read_text())
out = {}; bad = 0
for d in sorted(T.glob("*-reset")):
    tag = d.name[:-6]; mode = tag.rsplit("-", 1)[1]
    if tag == "base-spec0-det": continue
    r = rows(tag); o = rows(ORA[mode])
    if any("error" in x for x in r):
        out[tag] = dict(passed=False, error=[x for x in r if "error" in x]); bad += tag.startswith("w8hc"); print(f"{tag:28s} ERROR"); continue
    seq = []; m = 0
    for a, b in zip(r, o):
        f = next((k for k, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y), None)
        if f is None and len(a["ids"]) != len(b["ids"]): f = min(len(a["ids"]), len(b["ids"]))
        seq.append([a["prompt"], "match" if f is None else f"first_diff@{f}"]); m += 128 if f is None else f
    first = {}; rep = {}
    for a in r:
        if a["prompt"] in first: rep.setdefault(a["prompt"], []).append(a["ids"] == first[a["prompt"]])
        else: first[a["prompt"]] = a["ids"]
    ok = len(r) == len(o) and all(s[1] == "match" for s in seq)
    crit = "ids equal the sequence-matched af7153c7 oracle"
    if mode == "det":
        ok = len(r) == len(o) and all(all(v) for v in rep.values()); crit = "every repeat equals the first occurrence of its prompt"
    if tag.startswith("w8hc") and not ok: bad += 1
    out[tag] = dict(passed=ok, criterion=crit, oracle=ORA[mode], matched_ids=m, total_ids=128 * len(o), sequence=seq, repeats_equal_first_occurrence=rep)
    print(f"{tag:28s} vs {ORA[mode]:15s} {m}/{128*len(o)} " + ("PASS" if ok else "FAIL") + " " + json.dumps([s for s in seq if s[1] != "match"]) + "  repeats==first: " + json.dumps(rep))
json.dump(out, open(T.parent / "gates/reset_vs_af7153c7_sequence_matched.json", "w"), indent=1)
sys.exit(1 if bad else 0)
