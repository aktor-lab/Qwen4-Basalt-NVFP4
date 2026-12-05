"""Internal run attribution of the --spec 0 change: cand 19f107de vs upstream af7153c7 + #1290 port (b1290) and vs port-only e79eee78 (port).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json
import parity_gate as pg
pg.BINS.update({"b1290": "/work/bins/base-af7153c7-pr1290", "port": "/work/bins/port-e79eee78"})
ARMS = [(w, e, "s0", "solo", 0, "A") for e in (128, 256, 6300) for w in ("b1290", "port")]
ARMS += [("b1290", 128, "s0", "solo", 0, "B")]
ARMS += [(w, e, "s0", "batch", 0, "A") for e in (128, 5600) for w in ("b1290", "port")]
ARMS += [("b1290", 128, "mtp8", "solo", 0, "A"), ("b1290", 128, "mtp8", "solo", 0, "B")]
R = {a: pg.run_identity("id-%s-%s-%s-e%d-det%d-%s" % (a[0], a[3], a[2], a[1], a[4], a[5]), *a[:5]) for a in ARMS}
def g(w, e, s="s0", m="solo", r="A"):
    t = "id-%s-%s-%s-e%d-det0-%s" % (w, m, s, e, r)
    d = json.loads((pg.LOGS / (t + ".json")).read_text() or "null") if (pg.LOGS / (t + ".json")).exists() else None
    return dict(tag=t, complete=bool(d and d.get("output_ids")), output_ids=d and d.get("output_ids"))
comps = []
for e in (128, 256, 6300):
    comps.append(pg.cmp("ATTR_solo_e%d_s0_cand_vs_b1290" % e, g("b1290", e), g("cand", e)))
    comps.append(pg.cmp("ATTR_solo_e%d_s0_port_vs_base" % e, g("base", e), g("port", e)))
    comps.append(pg.cmp("ATTR_solo_e%d_s0_port_vs_cand" % e, g("port", e), g("cand", e)))
comps.append(pg.cmp("ATTR_solo_e128_s0_b1290_AA", g("b1290", 128), g("b1290", 128, r="B")))
comps.append(pg.cmp("ATTR_solo_e128_mtp8_b1290_AA", g("b1290", 128, "mtp8"), g("b1290", 128, "mtp8", r="B")))
comps.append(pg.cmp("ATTR_solo_e128_mtp8_vs_s0_b1290", g("b1290", 128), g("b1290", 128, "mtp8")))
for e in (128, 5600):
    comps.append(pg.cmp("ATTR_batch_e%d_s0_cand_vs_b1290" % e, g("b1290", e, m="batch"), g("cand", e, m="batch")))
    comps.append(pg.cmp("ATTR_batch_e%d_s0_port_vs_cand" % e, g("port", e, m="batch"), g("cand", e, m="batch")))
json.dump(dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], bins=pg.BINS,
               runs={r["tag"]: {k: v for k, v in r.items() if k != "output_ids"} for r in R.values()}, comparisons=comps),
          open(pg.LOGS / "attr36-summary.json", "w"), indent=2)
print("ATTR36_DONE", flush=True)
