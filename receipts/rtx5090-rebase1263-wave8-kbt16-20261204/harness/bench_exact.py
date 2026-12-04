"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import argparse, concurrent.futures, json, os, pathlib, statistics, subprocess, sys, time, urllib.request
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path.home() / "qwen4-work"))
import speed_receipt as sr

def req_json(url_root, path, obj, timeout=600.0):
    r = urllib.request.Request(
        f"{url_root.rstrip('/')}{path}",
        data=json.dumps(obj).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def exact_prompt(base_url, model, workload, target, cache_dir, timeout):
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_dir / f"http-{workload}-{target}.txt"
    if key.exists():
        text = key.read_text()
        return text

    url_root = base_url.rstrip("/")
    if url_root.endswith("/v1"):
        url_root = url_root[:-3]

    def chat_tokens(txt):
        res = sr.chat_once(base_url, model, txt, 1, 0.0, timeout=timeout)
        return res["prompt_tokens"]

    def tok_count(txt):
        return len(req_json(url_root, "/tokenize", {"content": txt, "parse_special": False}, timeout=timeout)["tokens"])

    overhead = chat_tokens("hello") - tok_count("hello")
    approx = target
    base = sr.make_padded_prompt(workload, approx)
    n = tok_count(base) + overhead
    if n != target:
        approx = max(513, int(approx * (target - 64) / max(n, 1)))
        base = sr.make_padded_prompt(workload, approx)
        while True:
            n = tok_count(base) + overhead
            if n <= target:
                break
            approx = max(513, approx - max(48, (n - target) + 32))
            base = sr.make_padded_prompt(workload, approx)
    sep = "\nNow complete the following task:"
    for _ in range(16):
        n = tok_count(base) + overhead
        if n == target:
            break
        if n > target:
            approx = max(513, approx - (n - target + 16))
            base = sr.make_padded_prompt(workload, approx)
            continue
        left, rest = base.split(sep, 1)
        need = target - n
        step = max(1, need - 2) if need > 8 else need
        base = left + (" a" * step) + sep + rest

    for _ in range(8):
        n = chat_tokens(base)
        if n == target:
            key.write_text(base)
            return base
        if n > target:
            approx = max(513, approx - (n - target + 16))
            base = sr.make_padded_prompt(workload, approx)
            for _ in range(16):
                nt = tok_count(base) + overhead
                if nt >= target:
                    break
                left, rest = base.split(sep, 1)
                need = target - nt
                base = left + (" a" * (max(1, need - 2) if need > 8 else need)) + sep + rest
        else:
            left, rest = base.split(sep, 1)
            need = target - n
            base = left + (" a" * (max(1, need - 2) if need > 8 else need)) + sep + rest
    raise RuntimeError(f"exact prompt did not converge for {workload} target={target}")

def run_bench():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--quant", default="nvfp4")
    ap.add_argument("--card", default="rtx5090")
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--concurrency", required=True)
    ap.add_argument("--workloads", default="code,prose,structured")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--hw-bw-gbs", type=float, default=1792.0)
    ap.add_argument("--active-bytes-gb", type=float, default=0.0)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=pathlib.Path("prompt-cache"))
    ap.add_argument("--raw-rows", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    # Warmup call (uncounted)
    _ = sr.chat_once(args.base_url, args.model, "Say OK.", 16, 0.0, timeout=args.timeout)

    ctxs = [int(x) for x in args.contexts.split(",") if x.strip()]
    concs = [int(x) for x in args.concurrency.split(",") if x.strip()]
    wls = [w.strip() for w in args.workloads.split(",") if w.strip()]
    ceiling_tps = (args.hw_bw_gbs / args.active_bytes_gb) if (args.hw_bw_gbs > 0 and args.active_bytes_gb > 0) else None

    cells = []
    args.raw_rows.parent.mkdir(parents=True, exist_ok=True)
    raw_f = args.raw_rows.open("a")
    peak_vram_mib = sr.sample_vram_mib() or 0

    for ctx in ctxs:
        for wl in wls:
            prompt = exact_prompt(args.base_url, args.model, wl, ctx, args.cache_dir, args.timeout)
            for c in concs:
                agg_runs, stream_meds, ttfts, prefills = [], [], [], []
                valid_all = True
                for rep in range(args.reps):
                    t0 = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                        futs = [ex.submit(sr.chat_once, args.base_url, args.model, prompt, args.max_tokens, args.temperature, args.timeout) for _ in range(c)]
                        res = [f.result() for f in futs]
                    wall = max(time.perf_counter() - t0, 1e-4)
                    v = sr.sample_vram_mib()
                    if v and v > peak_vram_mib:
                        peak_vram_mib = v
                    for idx, r in enumerate(res):
                        assert r["prompt_tokens"] == ctx, (wl, ctx, c, rep, idx, r["prompt_tokens"])
                        assert r["completion_tokens"] == args.max_tokens and r["non_empty"], (wl, ctx, c, rep, idx, r)
                        row_rec = dict(ctx=ctx, workload=wl, concurrency=c, rep=rep, slot=idx, **{k: v for k, v in r.items() if k != "text_head"})
                        raw_f.write(json.dumps(row_rec) + "\n")
                    raw_f.flush()
                    total_out = sum(r["completion_tokens"] for r in res)
                    agg_runs.append(total_out / wall)
                    stream_meds.append(statistics.median(r["decode_tok_s"] for r in res))
                    ttfts.append(statistics.median(r["ttft_s"] for r in res))
                    prefills.append(statistics.median(r["prefill_tok_s"] for r in res))
                    if not all(r["non_empty"] for r in res):
                        valid_all = False
                med_stream = statistics.median(stream_meds)
                med_agg = statistics.median(agg_runs)
                cell = {
                    "ctx": ctx,
                    "workload": wl,
                    "concurrency": c,
                    "median_stream_tok_s": round(med_stream, 2),
                    "median_agg_tok_s": round(med_agg, 2),
                    "median_ttft_s": round(statistics.median(ttfts), 3),
                    "median_prefill_tok_s": round(statistics.median(prefills), 1),
                    "valid": valid_all,
                    "ceiling_pct": round(100.0 * med_stream / ceiling_tps, 1) if ceiling_tps else None,
                }
                cells.append(cell)
                print(json.dumps(cell), flush=True)

    raw_f.close()
    receipt = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "host": os.uname().nodename,
        "engine": args.engine,
        "model": args.model,
        "quant": args.quant,
        "card": args.card,
        "drafter": args.drafter,
        "clocks": "stock",
        "temperature": args.temperature,
        "peak_vram_mib": peak_vram_mib,
        "theoretical_plain_ceiling_tok_s": round(ceiling_tps, 2) if ceiling_tps else None,
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved receipt -> {args.out}", flush=True)

if __name__ == "__main__":
    run_bench()
