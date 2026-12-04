"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Mean over the named fixed-prompt (bench_exact.py) receipts: {8k_c1_tok_s, 8k_c4_tok_s, 8k_c8_tok_s}."""
import json, sys, statistics as s
from pathlib import Path
L = Path.home() / "qwen4-work/lane3-dflash2/speed"
def one(a):
    r = json.loads((L / f"i26x-{a}" / "receipt.json").read_text())
    m = lambda c, k: s.mean(x[k] for x in r["cells"] if x["concurrency"] == c)
    return m(1, "median_stream_tok_s"), m(4, "median_agg_tok_s"), m(8, "median_agg_tok_s")
v = [one(a) for a in sys.argv[1:]]
print(json.dumps({"8k_c1_tok_s": round(s.mean(x[0] for x in v), 2), "8k_c4_tok_s": round(s.mean(x[1] for x in v), 2), "8k_c8_tok_s": round(s.mean(x[2] for x in v), 2)}))
