#!/usr/bin/env python3
"""Long-context retrieval check + concurrent soak for any OpenAI-compatible Qwen4 server (stdlib only).

Release-gate extra (fleet/VELOCITY_PROTOCOL.md "Periodic Long-Context Soak", inference-optimisation methodology
"Long context"): run before Release Bot promotion of a stacked RC, on the candidate and on its public control.
Run it on a GPU host against a server you launched (it never starts engines and never runs on CPU host).

  retrieval  Solo requests. For each context length L and each of --docs documents: a unique seeded filler document
             of ~L prompt tokens with --needles neutral "inventory code" facts planted at spread depths
             (10%..90%), then one question asking for every code. PASS per needle = the exact 8-character code
             appears in the reply (content or reasoning). Thinking is off (chat_template_kwargs.enable_thinking=false),
             temperature 0. Records usage.prompt_tokens (asserted within --ctx-tol-pct of L), TTFT, prefill and
             decode tok/s, and a looping flag. Gate: every needle in every document found, every prompt within tolerance.
  soak       --concurrency C worker threads for --duration-s seconds, each looping unique documents of ~--soak-ctx
             tokens with 3 needles, a codes-first question plus a short free-text paragraph (--soak-max-tokens).
             Records request errors, needle hit rate, looping replies, prompt-token tolerance and aggregate decode
             tok/s per third of the timed window (drift = last third vs middle third; the first third is the cold ramp). Gate: 0 errors, 100% needles, 0 loops,
             all prompts in tolerance, |drift| <= --max-drift-pct, and the server still answers /v1/models at the end.

Token lengths are calibrated without a tokenizer: a ~4K probe gives tokens per filler word, then (retrieval) each
context gets one max_tokens=1 probe document sized for 0.9*L whose usage.prompt_tokens rescales the word count (tokens per
word grow with the record numbers, so a single 4K ratio overshoots by ~3-4% at 64K-128K). Every document and nonce is derived from --seed, so A and B arms see identical prompts.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import string
import sys
import threading
import time
import urllib.request
from pathlib import Path

WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet candle forest "
         "mirror thunder copper meadow lantern basket ladder pepper canyon tunnel marble falcon velvet anchor "
         "timber glacier bramble cobalt saddle quartz harvest").split()
PLACES = ["the north depot", "the river annex", "the blue warehouse", "the east hangar", "the old mill store",
          "the harbor shed", "the hill granary", "the south yard", "the glass pavilion", "the cedar loft"]
NEEDLE = "Note for the audit: the inventory code for {place} is {code}."


def chat(base: str, model: str, prompt: str, max_tokens: int, timeout: float = 3600.0) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.0, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"{base.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft, parts, usage = None, [], {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                txt = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if txt:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    parts.append(txt)
    wall = time.perf_counter() - t0
    ttft = wall if ttft is None else ttft
    text = "".join(parts)
    out_tok = int(usage.get("completion_tokens") or 0)
    in_tok = int(usage.get("prompt_tokens") or 0)
    return {"text": text, "prompt_tokens": in_tok, "completion_tokens": out_tok, "ttft_s": round(ttft, 3),
            "wall_s": round(wall, 3), "t_end": time.time(),
            "prefill_tok_s": round(in_tok / ttft, 1) if ttft > 0 and in_tok else None,
            "decode_tok_s": round(max(out_tok - 1, 1) / max(wall - ttft, 1e-4), 2) if out_tok else None}


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    w = text.split()
    if len(w) < 4 * n:
        return False
    sh = [" ".join(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 1 - len(set(sh)) / len(sh) > thresh


def make_doc(n_words: int, seed: str, n_needles: int, question_tail: str) -> tuple[str, list[dict]]:
    rng = random.Random(seed)
    places = rng.sample(PLACES, n_needles)
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in places]
    depths = [0.1 + 0.8 * i / max(n_needles - 1, 1) for i in range(n_needles)] if n_needles > 1 else [0.5]
    words, rec = [], 0
    while len(words) < n_words:
        rec += 1
        words += f"Record {rec}:".split() + rng.choices(WORDS, k=rng.randint(9, 15))
        words[-1] += "."
    words = words[:n_words]
    # insert from the deepest position first so earlier offsets stay valid
    needles = []
    for place, code, depth in sorted(zip(places, codes, depths), key=lambda t: -t[2]):
        pos = int(len(words) * depth)
        while pos < len(words) and not words[pos - 1].endswith("."):
            pos += 1
        words[pos:pos] = NEEDLE.format(place=place, code=code).split()
        needles.append({"place": place, "code": code, "depth": round(depth, 2)})
    needles.sort(key=lambda n: n["depth"])
    asked = ", ".join(n["place"] for n in sorted(needles, key=lambda n: n["place"]))
    prompt = (f"[doc {seed}]\nThe following is a long warehouse log.\n\n" + " ".join(words) +
              f"\n\nQuestion: according to the log, what are the inventory codes for {asked}? "
              f"List each as '<place>: <code>', one per line.{question_tail}")
    return prompt, needles


def calibrate(base: str, model: str, seed: str) -> float:
    words = 3000
    prompt, _ = make_doc(words, f"{seed}-cal", 1, "")
    r = chat(base, model, prompt, 1)
    if not r["prompt_tokens"]:
        raise RuntimeError("server returned no usage.prompt_tokens; cannot calibrate")
    return r["prompt_tokens"] / words  # tokens per filler word (template + question overhead folded in)


def words_for(ctx: int, tpw: float) -> int:
    return max(200, int((ctx - 120) / tpw))


def score(text: str, needles: list[dict]) -> list[bool]:
    return [n["code"] in text for n in needles]


def cmd_retrieval(a) -> dict:
    tpw = calibrate(a.base_url, a.model, a.seed)
    rows = []
    calib = {}
    for ctx in [int(x) for x in a.contexts.split(",")]:
        # per-context probe at 0.9*L (stays inside the window), then rescale the word count to hit L
        w_probe = words_for(int(ctx * 0.9), tpw)
        pp, _ = make_doc(w_probe, f"{a.seed}-ret-{ctx}-0", a.needles, "")
        probe_tok = chat(a.base_url, a.model, pp, 1)["prompt_tokens"]
        n_words = max(200, int(w_probe * (ctx - 8) / probe_tok)) if probe_tok else words_for(ctx, tpw)
        calib[ctx] = {"probe_words": w_probe, "probe_tokens": probe_tok, "words": n_words}
        for d in range(a.docs):
            seed = f"{a.seed}-ret-{ctx}-{d}"
            prompt, needles = make_doc(n_words, seed, a.needles, "")
            try:
                r = chat(a.base_url, a.model, prompt, a.max_tokens)
            except Exception as e:  # noqa: BLE001 - a refused/failed request is a failed row
                rows.append({"context": ctx, "doc": d, "needles": needles, "hits": [False] * len(needles), "pass": False,
                             "error": f"{type(e).__name__}: {e}"[:300]})
                print(json.dumps(rows[-1]), flush=True)
                continue
            hits = score(r["text"], needles)
            in_tol = abs(r["prompt_tokens"] - ctx) <= ctx * a.ctx_tol_pct / 100
            rows.append({"context": ctx, "doc": d, "needles": needles, "hits": hits,
                         "pass": all(hits) and in_tol, "prompt_tokens": r["prompt_tokens"], "ctx_in_tol": in_tol,
                         "ttft_s": r["ttft_s"], "prefill_tok_s": r["prefill_tok_s"], "decode_tok_s": r["decode_tok_s"],
                         "completion_tokens": r["completion_tokens"], "looping": looping(r["text"]),
                         "reply_head": r["text"][:300]})
            print(json.dumps({k: rows[-1][k] for k in ("context", "doc", "hits", "prompt_tokens", "ttft_s",
                                                       "prefill_tok_s")}), flush=True)
    n_hit = sum(sum(r["hits"]) for r in rows)
    n_all = sum(len(r["hits"]) for r in rows)
    return {"test": "retrieval", "tokens_per_word": round(tpw, 4), "per_context_calibration": calib, "contexts": a.contexts, "docs_per_context": a.docs,
            "needles_per_doc": a.needles, "needle_depths": [n["depth"] for n in rows[0]["needles"]] if rows else [],
            "needles_found": n_hit, "needles_total": n_all, "rows": rows,
            "pass": all(r["pass"] for r in rows)}


def cmd_soak(a) -> dict:
    tpw = calibrate(a.base_url, a.model, a.seed)
    n_words = words_for(a.soak_ctx, tpw)
    tail = (" After the list, write one short paragraph on how warehouse inventory audits are usually done.")
    results, lock = [], threading.Lock()
    t_start = time.time()
    t_stop = t_start + a.duration_s

    def worker(wid: int):
        k = 0
        while time.time() < t_stop:
            seed = f"{a.seed}-soak-w{wid}-r{k}"
            k += 1
            prompt, needles = make_doc(n_words, seed, 3, tail)
            t0 = time.time()
            try:
                r = chat(a.base_url, a.model, prompt, a.soak_max_tokens)
                row = {"worker": wid, "req": k, "t0": t0 - t_start, "t_end": r["t_end"] - t_start, "error": None,
                       "hits": score(r["text"], needles), "prompt_tokens": r["prompt_tokens"],
                       "completion_tokens": r["completion_tokens"], "ttft_s": r["ttft_s"], "wall_s": r["wall_s"],
                       "looping": looping(r["text"]),
                       "ctx_in_tol": abs(r["prompt_tokens"] - a.soak_ctx) <= a.soak_ctx * a.ctx_tol_pct / 100}
            except Exception as e:  # noqa: BLE001 - every failure is a soak finding
                row = {"worker": wid, "req": k, "t0": t0 - t_start, "t_end": time.time() - t_start,
                       "error": f"{type(e).__name__}: {e}"[:300]}
            with lock:
                results.append(row)

    th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(a.concurrency)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    elapsed = time.time() - t_start
    ok = [r for r in results if not r["error"]]
    errs = [r for r in results if r["error"]]
    thirds = []
    for i in range(3):  # bins over the timed window only; the drain after t_stop is excluded
        lo, hi = a.duration_s * i / 3, a.duration_s * (i + 1) / 3
        toks = sum(r["completion_tokens"] for r in ok if lo <= r["t_end"] < hi)
        thirds.append(round(toks / (hi - lo), 2))
    # steady state: last third vs middle third (the first third holds the cold ramp of C simultaneous prefills)
    drift = round(100 * (thirds[2] - thirds[1]) / thirds[1], 2) if thirds[1] else None
    alive = True
    try:
        with urllib.request.urlopen(f"{a.base_url.rstrip('/')}/models", timeout=10) as r:
            alive = r.status == 200
    except Exception:  # noqa: BLE001
        alive = False
    n_hit = sum(sum(r["hits"]) for r in ok)
    n_all = sum(len(r["hits"]) for r in ok)
    res = {"test": "soak", "concurrency": a.concurrency, "duration_s": a.duration_s, "elapsed_s": round(elapsed, 1),
           "context": a.soak_ctx, "max_tokens": a.soak_max_tokens, "tokens_per_word": round(tpw, 4),
           "requests_ok": len(ok), "requests_error": len(errs), "errors": [r["error"] for r in errs][:10],
           "needles_found": n_hit, "needles_total": n_all,
           "looping_replies": sum(1 for r in ok if r["looping"]),
           "prompts_out_of_tol": sum(1 for r in ok if not r["ctx_in_tol"]),
           "median_ttft_s": round(statistics.median([r["ttft_s"] for r in ok]), 3) if ok else None,
           "median_completion_tokens": statistics.median([r["completion_tokens"] for r in ok]) if ok else None,
           "agg_decode_tok_s_by_third": thirds, "drift_last_vs_middle_third_pct": drift,
           "server_alive_after": alive, "rows": results}
    res["pass"] = (not errs and ok and n_hit == n_all and res["looping_replies"] == 0 and res["prompts_out_of_tol"] == 0
                   and drift is not None and abs(drift) <= a.max_drift_pct and alive)
    res["pass"] = bool(res["pass"])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test", choices=["retrieval", "soak"])
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:18324/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--seed", default="qwen4-longctx-soak-v1")
    ap.add_argument("--contexts", default="16384,65536,130048")
    ap.add_argument("--docs", type=int, default=2)
    ap.add_argument("--needles", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--ctx-tol-pct", type=float, default=3.0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--duration-s", type=int, default=900)
    ap.add_argument("--soak-ctx", type=int, default=32768)
    ap.add_argument("--soak-max-tokens", type=int, default=400)
    ap.add_argument("--max-drift-pct", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = cmd_retrieval(a) if a.test == "retrieval" else cmd_soak(a)
    res["schema"] = "qwen4-longctx-soak/1"
    res["args"] = {k: v for k, v in vars(a).items() if k != "out"}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
