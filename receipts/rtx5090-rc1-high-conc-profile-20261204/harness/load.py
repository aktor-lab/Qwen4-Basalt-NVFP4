#!/usr/bin/env python3
"""Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #98 steady-state load: N concurrent streaming requests at ~ctx prompt tokens with long max_tokens.
Writes <ready> once every stream has produced its first token (all slots decoding), then keeps streaming until killed."""
import json, sys, threading, time, urllib.request
sys.path.insert(0, "/home/lasse/qwen4-work/item91-screen/harness")
from speed_receipt import make_padded_prompt
url, n, ctx, cpt, ready, max_tok = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], int(sys.argv[6])
WL = ["code", "prose", "structured"]
first = [None] * n
def run(i):
    p = make_padded_prompt(WL[i % 3], ctx, nonce=f"item98-prof-{n}-{i}", chars_per_token=cpt)
    body = json.dumps({"model": "RadixArk--Qwen4-35B-A3B-NVFP4", "messages": [{"role": "user", "content": p}],
                       "max_tokens": max_tok, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request(url + "/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                if first[i] is None and line.startswith(b"data:") and b"[DONE]" not in line:
                    try:
                        d = (json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}
                    except Exception:
                        d = {}
                    if d.get("content") or d.get("reasoning_content"):
                        first[i] = time.time() - t0
    except Exception as e:
        print("stream", i, "err", e, flush=True)
ts = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(n)]
for t in ts: t.start()
while any(f is None for f in first):
    time.sleep(0.1)
open(ready, "w").write(json.dumps({"n": n, "ttft_s": first}) + "\n")
print("READY", n, max(first), flush=True)
for t in ts: t.join()
print("ALL_STREAMS_ENDED", flush=True)
