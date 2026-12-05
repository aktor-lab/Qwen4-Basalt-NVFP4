"""Internal run batch reference on the RTX 5060 Ti box champion (6b8c080c lineage): batch A/A and speculation-vs-spec-0.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import parity_gate as pg
ARMS = [("champ", e, s, "batch", 0, r) for e in (128, 5600) for s in ("s0", "mtp8", "df2t8") for r in "AB"]
R = {a: pg.run_identity("id-%s-%s-%s-e%d-det%d-%s" % (a[0], a[3], a[2], a[1], a[4], a[5]), *a[:5]) for a in ARMS}
comps = []
for e in (128, 5600):
    c = lambda s, r="A": R[("champ", e, s, "batch", 0, r)]
    for s in ("s0", "mtp8", "df2t8"):
        comps.append(pg.cmp("CHAMP_batch_e%d_%s_AA" % (e, s), c(s), c(s, "B")))
    for s in ("mtp8", "df2t8"):
        comps.append(pg.cmp("CHAMP_batch_e%d_%s_vs_s0" % (e, s), c("s0"), c(s)))
json.dump(dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"],
               runs={r["tag"]: {k: v for k, v in r.items() if k != "output_ids"} for r in R.values()}, comparisons=comps),
          open(pg.LOGS / "champ36-summary.json", "w"), indent=2)
print("CHAMP36_DONE", flush=True)
