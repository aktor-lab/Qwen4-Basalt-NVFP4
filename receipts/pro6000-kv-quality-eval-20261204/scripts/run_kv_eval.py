#!/usr/bin/env python3
"""Item #35: KV mode multi-needle (64K/128K) + speed receipts on RTX PRO 6000, basalt 40b560297b.
Arms (one cold server each): fp16 -> int8 -> k8v5 -> k8v4 -> int8(R) -> fp16(R). Needles on first pass only.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import contextlib, json, os, pathlib, random, re, signal, statistics, subprocess as sp, sys, time, urllib.request as http
from datetime import datetime, timezone

BASE = pathlib.Path("/scratch/work/item35-kv-quality"); OUT = BASE / "serve"; OUT.mkdir(parents=True, exist_ok=True)
BIN = "/scratch/work/basalt-1263-rebase/build/bin/basalt"; REPO = "/scratch/work/basalt-1263-rebase/repo"
MODEL = "/scratch/models/Qwen4-35B-A3B-NVFP4.basalt"; DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = REPO + "/data/profiles/qwen4exp-40x256.prof"; PY = "/scratch/ocr-6000-venv/bin/python"
SPEED = str(BASE / "speed_receipt.py"); PORT = 18451; URL = f"http://127.0.0.1:{PORT}/v1"; ALIAS = "RadixArk--Qwen4-35B-A3B-NVFP4"
ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
BATCH = {"fp16", "int8"}

def wait_idle():
    for _ in range(120):
        if not sp.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True, env=ENV).strip(): return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 busy")

def post(path, body, timeout=900):
    req = http.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with http.urlopen(req, timeout=timeout) as r: return json.loads(r.read())

class Mon:
    def __init__(s, path): s.path = path; s.p = sp.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,utilization.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "250"], stdout=path.open("w"), env=ENV)
    def stop(s): s.p.terminate(); s.p.wait()
def peak(csv, t0=None):
    v = []
    for ln in csv.read_text().splitlines():
        f = [x.strip() for x in ln.split(",")]
        try: v.append(int(f[1]))
        except (ValueError, IndexError): pass
    return max(v) if v else None

@contextlib.contextmanager
def serve(arm, kv, max_running):
    wait_idle()
    cmd = [PY, "-m", "serve.server", "--engine-bin", BIN, "--model", MODEL, "--alias", ALIAS, "--port", str(PORT),
           "--max-running", str(max_running), "--spec", "8", "--max-context", "131072", "--kv", kv, "--ple-io", "direct",
           "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
           "--prompt-cache", "0", "--answer-room", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200", "--pool-workers", "4",
           "--prefill-cpu-share", "0", "--decode-timing", "--dflash2", DFLASH2, "--exp", "df2_max_t=8,df2_solo_policy=0"]
    (OUT / f"{arm}.cmd.json").write_text(json.dumps(cmd))
    log = OUT / f"{arm}.server.log"
    with log.open("w") as lf:
        p = sp.Popen(cmd, cwd=REPO, env=ENV, stdout=lf, stderr=sp.STDOUT, start_new_session=True)
        try:
            for _ in range(300):
                if p.poll() is not None: raise RuntimeError(f"{arm} exited early:\n" + log.read_text()[-3000:])
                try:
                    with http.urlopen(URL + "/models", timeout=2) as r: r.read()
                    break
                except OSError: time.sleep(1)
            else: raise RuntimeError(f"{arm} startup timeout")
            post("/chat/completions", {"model": ALIAS, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16, "temperature": 0,
                                       "chat_template_kwargs": {"enable_thinking": False}})
            yield log
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try: p.wait(30)
                except sp.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL); p.wait()
            wait_idle()

# ---------------- multi-needle ----------------
NEEDLES = [("crimson heron", 0.10), ("amber lynx", 0.26), ("cobalt marten", 0.42), ("ivory falcon", 0.58), ("jade otter", 0.74), ("saffron ibis", 0.90)]
SUBJ = ["The river authority", "A junior archivist", "The orchard cooperative", "An old ferry captain", "The municipal choir", "A visiting geologist",
        "The lighthouse keeper", "The textile guild", "A retired cartographer", "The village baker", "The weather station crew", "A travelling tinsmith"]
VERB = ["documented", "debated", "quietly repaired", "catalogued", "photographed", "complained about", "celebrated", "measured", "sketched", "inspected"]
OBJ = ["the flooded mill race", "a crate of mislabelled seed packets", "the north bridge railings", "the faded parish ledgers", "an unusual frost pattern",
       "the bell tower clock", "a stack of brittle sea charts", "the drainage ditches by the meadow", "a shipment of copper kettles", "the tide tables"]
TAIL = ["before the spring market opened.", "while the fog lingered over the harbour.", "during an unusually dry autumn.", "after the evening tram had left.",
        "without telling the council.", "as the swallows returned.", "for the third winter in a row.", "despite the persistent drizzle."]

def codes(seed):
    r = random.Random(seed * 7919 + 13)
    return {n: str(r.randint(1000000, 9999999)) for n, _ in NEEDLES}

def build(n_sent, seed):
    r = random.Random(seed)
    sents = [f"{r.choice(SUBJ)} {r.choice(VERB)} {r.choice(OBJ)} {r.choice(TAIL)}" for _ in range(n_sent)]
    cd = codes(seed)
    for name, depth in sorted(NEEDLES, key=lambda x: -x[1]):
        sents.insert(int(depth * n_sent), f"IMPORTANT RECORD: the access code for the {name} vault is {cd[name]}.")
    paras = [" ".join(sents[i:i + 12]) for i in range(0, len(sents), 12)]
    hay = "\n\n".join(paras)
    q = ("Below is a long town chronicle. Somewhere in it are records of vault access codes.\n\n<chronicle>\n" + hay + "\n</chronicle>\n\n"
         "List the access code of each of these vaults: " + ", ".join(n for n, _ in NEEDLES) +
         ". Answer with exactly one line per vault in the form `<vault name>: <code>` and nothing else.")
    return q, cd

def probe_tokens(text):
    d = post("/chat/completions", {"model": ALIAS, "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0,
                                   "chat_template_kwargs": {"enable_thinking": False}})
    return d["usage"]["prompt_tokens"]

def calibrate(target, seed):
    n = int(target / 19.0)
    for _ in range(4):
        q, cd = build(n, seed); t = probe_tokens(q)
        if abs(t - target) <= 0.01 * target and t <= target: break
        n = int(n * target / t) - (2 if t > target else 0)
    return {"target": target, "n_sent": n, "prompt_tokens": t, "seed": seed, "codes": cd}

def engine_line(log, after):
    txt = log.read_text()[after:]
    m = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)", txt)
    return m[-1] if m else None

def needle_eval(arm, log, cal):
    res = {}
    for ctx, c in cal.items():
        q, cd = build(c["n_sent"], c["seed"]); assert cd == c["codes"]
        mcsv = OUT / f"{arm}.needle{ctx}.gpu.csv"; mon = Mon(mcsv)
        off = log.stat().st_size; t0 = time.time()
        d = post("/chat/completions", {"model": ALIAS, "messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0,
                                       "chat_template_kwargs": {"enable_thinking": False}})
        wall = time.time() - t0; time.sleep(1); mon.stop()
        ans = d["choices"][0]["message"].get("content") or ""
        hits = {}
        for name, _ in NEEDLES:
            line = next((l for l in ans.splitlines() if name in l.lower()), "")
            hits[name] = cd[name] in line
        el = engine_line(log, off)
        res[ctx] = {"prompt_tokens": d["usage"]["prompt_tokens"], "completion_tokens": d["usage"]["completion_tokens"], "correct": sum(hits.values()),
                    "n": len(NEEDLES), "hits": hits, "answer": ans, "wall_s": round(wall, 2), "peak_vram_mib": peak(mcsv),
                    "prefill_tok_s": float(el[4]) if el else None, "decode_tok_s": float(el[7]) if el else None, "engine_line": el}
        print(f"  {arm} needle {ctx}: {res[ctx]['correct']}/6 prefill={res[ctx]['prefill_tok_s']} decode={res[ctx]['decode_tok_s']} vram={res[ctx]['peak_vram_mib']}", flush=True)
    return res

def speed(arm, ctx, conc, kv):
    out = OUT / f"{arm}.speed{ctx}.receipt.json"; mcsv = OUT / f"{arm}.speed{ctx}.gpu.csv"; mon = Mon(mcsv)
    cmd = [PY, SPEED, "--base-url", URL, "--model", ALIAS, "--engine", f"basalt-40b56029-kv{kv}", "--quant", "nvfp4", "--card", "rtxpro6000",
           "--drafter", "dflash2", "--contexts", str(ctx), "--concurrency", conc, "--workloads", "code,prose,structured", "--reps", "3",
           "--max-tokens", "400", "--temperature", "0.0", "--calibrate-prompts", "--out", str(out)]
    p = sp.run(cmd, cwd=REPO, env=ENV, capture_output=True, text=True, timeout=5400)
    mon.stop()
    (OUT / f"{arm}.speed{ctx}.harness.log").write_text(p.stdout + "\n---STDERR---\n" + p.stderr)
    if p.returncode != 0: raise RuntimeError(f"speed {arm} {ctx}: {p.stdout[-1500:]} {p.stderr[-1500:]}")
    d = json.loads(out.read_text()); s = {"peak_vram_mib_nvsmi": peak(mcsv), "peak_vram_mib_receipt": d.get("peak_vram_mib")}
    for c in sorted({x["concurrency"] for x in d["cells"]}):
        cells = [x for x in d["cells"] if x["concurrency"] == c and x["ctx"] == ctx]
        s[f"c{c}"] = {"e2e": round(statistics.mean(x["median_agg_tok_s"] for x in cells), 2),
                      "decode": round(statistics.mean(x["median_stream_tok_s"] * c for x in cells), 2),
                      "agg_decode": round(statistics.mean(x.get("median_agg_decode_tok_s", 0) for x in cells), 2),
                      "prefill": round(statistics.mean(x["median_prefill_tok_s"] for x in cells), 1),
                      "ttft_s": round(statistics.mean(x["median_ttft_s"] for x in cells), 3),
                      "valid": all(x["valid"] for x in cells), "prompt_tokens": [x["median_prompt_tokens"] for x in cells]}
        print(f"  {arm} {ctx} c={c}: {s[f'c{c}']}", flush=True)
    return s

def main():
    arms = [("A1_fp16", "fp16", True), ("B1_int8", "int8", True), ("C_k8v5", "k8v5", True), ("D_k8v4", "k8v4", True),
            ("B2_int8", "int8", False), ("A2_fp16", "fp16", False), ("C2_k8v5_mr8", "k8v5", False), ("D2_k8v4_mr8", "k8v4", False)]
    only = os.environ.get("ARMS"); arms = [a for a in arms if not only or a[0] in only.split(",")]
    sump = BASE / "serve_summary.json"; summ = json.loads(sump.read_text()) if sump.exists() else {}
    calp = BASE / "needle_calibration.json"; cal = json.loads(calp.read_text()) if calp.exists() else None
    for arm, kv, needles in arms:
        if arm in summ and summ[arm].get("done"): continue
        print(f"=== {arm} kv={kv} ===", flush=True)
        mr = 8 if (kv in BATCH or arm.endswith("_mr8")) else 1
        r = {"kv": kv, "max_running": mr, "start": datetime.now(timezone.utc).isoformat()}
        try:
            cm = serve(arm, kv, mr); log = cm.__enter__()
        except RuntimeError as e:
            if mr == 1: raise
            print("  retry max_running=1:", str(e)[-300:]); mr = 1; r["max_running"] = 1; cm = serve(arm, kv, 1); log = cm.__enter__()
        try:
            if needles:
                if cal is None:
                    cal = {"65536": calibrate(64512, 65536), "131072": calibrate(129536, 131072)}; calp.write_text(json.dumps(cal, indent=2))
                r["needle"] = needle_eval(arm, log, cal)
            r["speed8k"] = speed(arm, 8192, "1,4,8" if kv in BATCH else "1", kv)
            r["speed64k"] = speed(arm, 65536, "1", kv)
            r["done"] = True
        finally:
            cm.__exit__(None, None, None)
            summ[arm] = r; sump.write_text(json.dumps(summ, indent=2))

if __name__ == "__main__":
    main()
