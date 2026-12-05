"""Internal run batched-verify crash check (candidate only, 8K cold code, 400 tok): the three arms that crashed 40b560297b in internal run.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import json, sys
sys.argv = ["x"]
src = open("speed.py").read().split("CELLS = [")[0]
exec(src)
out = {}
for name, slots, streams, t in (("c4-df2t16-e5600", 5600, 4, 16), ("c4-df2t16-e4200", 4200, 4, 16), ("c8-df2t40-e5600", 5600, 8, 40)):
    out[name] = run("cold-crash36-8k-%s-code-cand" % name, "cand", 8192, 400, 8, slots, "code", streams, t, "df2_max_t=%d,df2_solo_policy=0" % t)
json.dump(dict(authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], cells=out), open(LOGS / "crash36-summary.json", "w"), indent=2)
print("CRASH36_DONE", flush=True)
