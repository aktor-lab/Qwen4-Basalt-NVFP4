#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Build a calibrated 32768-token chat-templated prompt from the frozen 8192 fixtures (exact token IDs)."""
import sys
from pathlib import Path
FIX = Path("/home/lasse/qwen4-work/lane3-dflash2/fixtures")
OUT = Path(sys.argv[1])
TARGET = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
def toks(n): return [int(x) for x in (FIX / f"8192-{n}.ids").read_text().split()]
def body(t):
    end = len(t) - 1 - t[::-1].index(248046)
    return t[3:end]
prose = toks("prose")
header = prose[:3]
tail = prose[len(prose) - 1 - prose[::-1].index(248046):]
bodies = []
order = ["code", "prose", "structured"]
i = 0
while len(bodies) < TARGET:
    bodies += body(toks(order[i % 3])); i += 1
ids = header + bodies[:TARGET - len(header) - len(tail)] + tail
assert len(ids) == TARGET, len(ids)
OUT.write_text(",".join(map(str, ids)) + "\n")
print(OUT, len(ids), "header", header, "tail", tail)
