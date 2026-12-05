#!/usr/bin/env python3
"""Item #221 (Optbot #203) paired quality gate: Enntity GPTQ NVFP4 .basalt packs vs the current RTX 5090 box Basalt pack.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

No BF16 reference exists on RTX 5090 box, so this is a *paired* gate (docs/precision/quality-suite.md "Paired A/B mode"):
  corpus  : Qwen4 chat-rendered conversations (thinking off) with public-dataset assistant answers (ultrachat_200k test,
            Magicoder-OSS-Instruct, gsm8k test), token ids exact, assistant rows scored.
  score   : basalt-4e74c440 `--serve --ppl-out` `GEN 1 score=N score_top=256 ppl_t=16` (same protocol as
            tools/quality_suite/basalt_score.py), --kv fp16, one run per pack.
  compare : per pack NLL / PPL on the dataset answers; paired vs the reference pack: KLD(ref||test) with the top-256 +
            leftover bucket, top-1 agreement, NLL delta; conversation bootstrap (2000) error bars.
  coding  : greedy Go (gofmt -l + go vet + go run output), Python (exec + asserts), JSON (parse + keys) through serve.
"""
import argparse, json, os, random, re, shlex, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
import numpy as np

W = Path.home() / "qwen4-work/item221-enntity-8ebdcf00"
SRC = W / "src"
BIN = W / "bins/basalt-4e74c440"
SERVER_PY = Path.home() / "runs/basalt5090/py/bin/python"
PORT = 24997


# ------------------------------------------------------------------ server helpers
def start_server(pack, out_dir, extra=None, max_context=8704):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(SERVER_PY), "-m", "serve.server", "--alias", "q", "--host", "127.0.0.1", "--port", str(PORT),
           "--gpu", "0", "--answer-room", "0", "--engine-bin", str(BIN), "--model", str(pack),
           "--max-context", str(max_context), "--max-running", "4", "--expert-cache", "10240", "--resident-experts",
           "--ple-io", "direct", "--kv", "int8", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
           "--prompt-cache", "0", "--spec", "0"] + (extra or [])
    (out_dir / "server-command.txt").write_text(shlex.join(cmd) + "\n")
    env = dict(os.environ, PYTHONPATH=str(SRC), XDG_CACHE_HOME=str(out_dir / "cache"), PYTHONUNBUFFERED="1")
    log = (out_dir / "server.log").open("w", buffering=1)
    srv = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                           start_new_session=True)
    ready = threading.Event()

    def pump():
        for line in srv.stdout:
            log.write(line)
            if re.search(r"weights\s+loaded, ctx=", line):
                ready.set()
        ready.set()
    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(300) or srv.poll() is not None:
        stop_server(srv)
        raise RuntimeError(f"server failed to load {pack}; see {out_dir}/server.log")
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read()
            return srv
        except Exception:
            time.sleep(1)
    raise RuntimeError("server not answering")


def stop_server(srv):
    if srv.poll() is None:
        os.killpg(srv.pid, signal.SIGTERM)
        try:
            srv.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
            srv.wait()


def post(path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


# ------------------------------------------------------------------ corpus
def load_sources(data):
    import pyarrow.parquet as pq
    out = []
    uc = sorted((data / "ultrachat").rglob("test_sft*.parquet"))[0]
    t = pq.read_table(uc).to_pylist()
    for r in t:
        m = r["messages"]
        if len(m) >= 2 and m[0]["role"] == "user" and m[1]["role"] == "assistant":
            out.append(("chat", f"ultrachat:{r['prompt_id']}", m[0]["content"], m[1]["content"]))
    mc = data / "magicoder/data-oss_instruct-decontaminated.jsonl"
    with mc.open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            out.append(("code", f"magicoder:{i}", r["problem"], r["solution"]))
            if i > 2000:
                break
    gs = sorted((data / "gsm8k").rglob("test-*.parquet"))[0]
    for i, r in enumerate(pq.read_table(gs).to_pylist()):
        out.append(("reasoning", f"gsm8k-test:{i}", r["question"] + "\nThink step by step.", r["answer"]))
    return out


def cmd_corpus(a):
    data, out = Path(a.data), Path(a.out)
    srcs = load_sources(data)
    srv = start_server(a.pack, out / "corpus-server")
    try:
        # learn the end-of-turn marker from the template itself
        probe_a = "PROBE_ANSWER_XYZ"
        full = post("/apply-template", {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": probe_a},
                                                       {"role": "user", "content": "again"}],
                                        "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        after = full[full.index(probe_a) + len(probe_a):]
        m = re.match(r"\s*(<\|[^|>]+\|>)", after)
        end_tok = m.group(1) if m else None
        gen = post("/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                       "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        info = {"end_marker": end_tok, "probe_full": full, "probe_gen_prompt": gen}
        print(json.dumps(info, indent=1), flush=True)
        if not end_tok:
            raise RuntimeError("could not find the end-of-turn marker")
        end_ids = post("/tokenize", {"content": end_tok, "parse_special": True})["tokens"]
        assert len(end_ids) == 1, end_ids
        want = {"chat": a.n_chat, "code": a.n_code, "reasoning": a.n_reason}
        have = {k: 0 for k in want}
        convs = []
        for kind, sid, user, ans in srcs:
            if have[kind] >= want[kind]:
                continue
            p = post("/apply-template", {"messages": [{"role": "user", "content": user}],
                                         "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            pid = post("/tokenize", {"content": p, "parse_special": True})["tokens"]
            aid = post("/tokenize", {"content": ans.strip(), "parse_special": False})["tokens"]
            if not (32 <= len(aid) <= a.max_answer) or len(pid) > 1536:
                continue
            ids = pid + aid + end_ids
            convs.append({"kind": kind, "id": sid, "n_prompt": len(pid), "n_answer": len(aid) + 1, "ids": ids})
            have[kind] += 1
            if have == want:
                break
    finally:
        stop_server(srv)
    meta = {"end_marker": end_tok, "end_id": end_ids[0], "counts": have, "n_convs": len(convs),
            "n_scored_rows": sum(c["n_answer"] for c in convs), "pack_used_for_tokenizer": str(a.pack),
            "thinking": "off", "sources": ["HuggingFaceH4/ultrachat_200k test_sft (MIT)",
                                           "ise-uiuc/Magicoder-OSS-Instruct-75K decontaminated (MIT)",
                                           "openai/gsm8k main test (MIT)"]}
    (out / "corpus.jsonl").write_text("".join(json.dumps(c) + "\n" for c in convs))
    (out / "corpus_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print("CORPUS", json.dumps(meta), flush=True)


# ------------------------------------------------------------------ scoring
def cmd_score(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    convs = [json.loads(l) for l in Path(a.corpus).read_text().splitlines()]
    if a.limit:
        convs = convs[:a.limit]
    rows = out / "rows.txt"
    if rows.exists():
        rows.unlink()
    cmd = [str(BIN), "--serve", "--model", str(a.pack), "--gpu", "0", "--max-context", "5120", "--prompt-cache", "0",
           "--kv", "fp16", "--ppl-out", str(rows)] + (shlex.split(a.engine_args) if a.engine_args else [])
    (out / "engine-command.txt").write_text(shlex.join(cmd) + "\n")
    log = (out / "engine.log").open("w")
    eng = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    for line in eng.stdout:
        if line.startswith("READY"):
            break
    else:
        sys.exit("engine exited before READY; see " + str(out / "engine.log"))
    t0, prev = time.time(), 0
    offsets = []
    for n, c in enumerate(convs):
        first = c["n_prompt"] - 1
        eng.stdin.write(f"GEN 1 score={first} score_top={a.top} ppl_t=16 {','.join(map(str, c['ids']))}\n")
        eng.stdin.flush()
        for line in eng.stdout:
            if line.startswith("ERR"):
                sys.exit(f"conv {n}: {line.strip()}")
            if line.startswith("DONE"):
                break
        else:
            sys.exit("engine exited mid-run")
        size = rows.stat().st_size
        offsets.append((prev, size)); prev = size
        if n % 10 == 0:
            print(f"{n+1}/{len(convs)} {time.time()-t0:.0f}s", flush=True)
    eng.stdin.write("QUIT\n"); eng.stdin.flush()
    try:
        eng.wait(timeout=60)
    except subprocess.TimeoutExpired:
        eng.kill()
    (out / "offsets.json").write_text(json.dumps(offsets))
    print("SCORE_DONE", a.pack, len(convs), f"{time.time()-t0:.0f}s", flush=True)


def parse_rows(d, convs):
    raw = (Path(d) / "rows.txt").read_bytes()
    offs = json.loads((Path(d) / "offsets.json").read_text())
    res = []
    for c, (lo, hi) in zip(convs, offs):
        rows = []
        for line in raw[lo:hi].decode().splitlines():
            f = line.split("\t")
            pos, tgt, lpt = int(f[0]), int(f[1]), float(f[2])
            ids = np.fromiter((int(x.split(":")[0]) for x in f[4:]), dtype=np.int64)
            lps = np.fromiter((float(x.split(":")[1]) for x in f[4:]), dtype=np.float64)
            rows.append((pos, tgt, lpt, ids, lps))
        exp_rows = len(c["ids"]) - c["n_prompt"]
        if len(rows) != exp_rows:
            raise RuntimeError(f"{d}: conv {c['id']} has {len(rows)} rows, expected {exp_rows}")
        res.append(rows)
    return res


def kld_row(r, t):
    """KLD(r || t) over r's top-K ids + one leftover bucket; t's log-prob at an id outside its own top-K is bounded
    by its K-th value (an upper bound on that probability, so the leftover is conservative)."""
    _, _, _, ri, rl = r
    _, _, _, ti, tl = t
    tmap = dict(zip(ti.tolist(), tl.tolist()))
    floor = tl[-1]
    q = np.array([tmap.get(i, floor) for i in ri.tolist()])
    p = np.exp(rl)
    pl = max(1e-12, 1.0 - p.sum())
    qe = np.exp(q)
    ql = max(1e-12, 1.0 - qe.sum())
    return float((p * (rl - q)).sum() + pl * (np.log(pl) - np.log(ql)))


def boot(per_conv_vals, per_conv_n, B=2000, seed=0):
    v, n = np.array(per_conv_vals), np.array(per_conv_n, dtype=np.float64)
    mean = float((v * n).sum() / n.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    bs = (v[idx] * n[idx]).sum(1) / n[idx].sum(1)
    return {"mean": mean, "se": float(bs.std(ddof=1)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def cmd_compare(a):
    convs = [json.loads(l) for l in Path(a.corpus).read_text().splitlines()]
    packs = dict(x.split("=", 1) for x in a.packs.split(","))
    ref = a.ref
    data = {k: parse_rows(v, convs) for k, v in packs.items()}
    out = {"reference_pack": ref, "n_convs": len(convs), "n_rows": sum(len(r) for r in data[ref]), "per_pack": {}, "paired_vs_ref": {}}
    kinds = sorted(set(c["kind"] for c in convs))
    for k, rows in data.items():
        nll = [float(-np.mean([r[2] for r in cr])) for cr in rows]
        n = [len(cr) for cr in rows]
        b = boot(nll, n)
        out["per_pack"][k] = {"nll": b, "ppl": float(np.exp(b["mean"])),
                              "by_kind": {kd: float(np.exp(np.average([x for x, c in zip(nll, convs) if c["kind"] == kd],
                                                                       weights=[m for m, c in zip(n, convs) if c["kind"] == kd])))
                                          for kd in kinds}}
    for k, rows in data.items():
        if k == ref:
            continue
        kl_c, kl_rev_c, top1_c, dn_c, n_c, allkl = [], [], [], [], [], []
        for cr, ct in zip(data[ref], rows):
            kls = [kld_row(r, t) for r, t in zip(cr, ct)]
            klr = [kld_row(t, r) for r, t in zip(cr, ct)]
            allkl += kls
            kl_c.append(np.mean(kls)); kl_rev_c.append(np.mean(klr))
            top1_c.append(np.mean([r[3][0] == t[3][0] for r, t in zip(cr, ct)]))
            dn_c.append(np.mean([(-t[2]) - (-r[2]) for r, t in zip(cr, ct)]))
            n_c.append(len(cr))
        allkl = np.array(allkl)
        res = {"kld_ref_to_test": boot(kl_c, n_c), "kld_test_to_ref": boot(kl_rev_c, n_c),
               "kld_median": float(np.median(allkl)), "kld_p99": float(np.percentile(allkl, 99)),
               "top1_agree": boot(top1_c, n_c), "nll_delta_test_minus_ref": boot(dn_c, n_c, seed=1),
               "ppl_ratio_test_over_ref": float(np.exp(boot(dn_c, n_c, seed=1)["mean"])),
               "by_kind_nll_delta": {kd: float(np.average([x for x, c in zip(dn_c, convs) if c["kind"] == kd],
                                                          weights=[m for m, c in zip(n_c, convs) if c["kind"] == kd])) for kd in kinds}}
        out["paired_vs_ref"][k] = res
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ coding sanity
GO_TASKS = [
    ("go_fizzbuzz", "Write a complete Go program (package main) that prints FizzBuzz for 1..15, one item per line. Reply with only the code in one ```go block.",
     "1\n2\nFizz\n4\nBuzz\nFizz\n7\n8\nFizz\nBuzz\n11\nFizz\n13\n14\nFizzBuzz\n"),
    ("go_wordfreq", "Write a complete Go program (package main) that counts word frequencies in the string \"the cat and the hat and the bat\" and prints each word and its count as `word count`, sorted by count descending then word ascending, one per line. Use a struct type and sort.Slice. Reply with only the code in one ```go block.",
     "the 3\nand 2\nbat 1\ncat 1\nhat 1\n"),
    ("go_stack", "Write a complete Go program (package main) with a generic Stack[T any] type with Push, Pop (returning value and bool) and Len methods. In main push 1, 2, 3, then pop until empty, printing each popped value on its own line. Reply with only the code in one ```go block.",
     "3\n2\n1\n"),
    ("go_fib_err", "Write a complete Go program (package main) with a function fib(n int) (int, error) that returns an error for negative n and the n-th Fibonacci number otherwise (fib(0)=0). In main print fib(10), and for fib(-1) print the error message prefixed with \"error: \". Reply with only the code in one ```go block.",
     None),
]
PY_TASKS = [
    ("py_merge_intervals", "Write a Python function merge_intervals(intervals) that merges overlapping closed intervals given as a list of [start, end] lists and returns them sorted. Reply with only the code in one ```python block.",
     "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]])==[[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]])==[[1,5]]\nassert merge_intervals([])==[]"),
    ("py_roman", "Write a Python function to_roman(n) converting an integer 1..3999 to a Roman numeral string. Reply with only the code in one ```python block.",
     "assert to_roman(1994)=='MCMXCIV'\nassert to_roman(3999)=='MMMCMXCIX'\nassert to_roman(4)=='IV'"),
    ("py_lru", "Write a Python class LRUCache(capacity) with get(key) returning -1 when missing and put(key, value), evicting the least recently used key. Reply with only the code in one ```python block.",
     "c=LRUCache(2)\nc.put(1,1);c.put(2,2)\nassert c.get(1)==1\nc.put(3,3)\nassert c.get(2)==-1\nc.put(4,4)\nassert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4"),
    ("py_topo", "Write a Python function topo_sort(graph) that takes a dict mapping node -> list of nodes it depends on and returns a list where every node appears after all its dependencies; raise ValueError on a cycle. Reply with only the code in one ```python block.",
     "o=topo_sort({'a':['b','c'],'b':['c'],'c':[]})\nassert o.index('c')<o.index('b')<o.index('a')\ntry:\n    topo_sort({'x':['y'],'y':['x']}); raise SystemExit(1)\nexcept ValueError: pass"),
]
JSON_TASKS = [
    ("json_person", "Return only a JSON object (no prose, no code fence) with keys \"name\" (string), \"age\" (integer) and \"languages\" (array of strings) describing a fictional software engineer.",
     lambda o: isinstance(o, dict) and isinstance(o.get("name"), str) and isinstance(o.get("age"), int) and isinstance(o.get("languages"), list)),
    ("json_tool", "You are a tool router. The user asks: \"What's the weather in Berlin in celsius?\". Return only a JSON object with keys \"tool\" (must be \"get_weather\") and \"arguments\" (an object with \"city\" and \"unit\").",
     lambda o: o.get("tool") == "get_weather" and isinstance(o.get("arguments"), dict) and "berlin" in str(o["arguments"].get("city", "")).lower() and "c" in str(o["arguments"].get("unit", "")).lower()),
    ("json_array", "Return only a JSON array (no prose) of the first five prime numbers as integers.", lambda o: o == [2, 3, 5, 7, 11]),
    ("json_nested", "Return only a JSON object describing a book with keys \"title\", \"author\" (object with \"first\" and \"last\"), \"year\" (integer) and \"tags\" (array of exactly 3 strings).",
     lambda o: isinstance(o.get("author"), dict) and {"first", "last"} <= set(o["author"]) and isinstance(o.get("year"), int) and isinstance(o.get("tags"), list) and len(o["tags"]) == 3),
]


def chat(prompt, max_tokens=1500):
    r = post("/v1/chat/completions", {"model": "q", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                                      "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}})
    return r["choices"][0]["message"].get("content") or "", r.get("usage", {})


def block(text, lang):
    m = re.search(r"```(?:" + lang + r")?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def cmd_coding(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gobin = Path(a.go) / "bin/go"
    srv = start_server(a.pack, out / "server")
    results = []
    try:
        for name, prompt, want in GO_TASKS:
            txt, usage = chat(prompt)
            code = block(txt, "go")
            d = out / name; d.mkdir(exist_ok=True)
            (d / "main.go").write_text(code); (d / "response.txt").write_text(txt)
            env = dict(os.environ, GOCACHE=str(out / ".gocache"), GOPATH=str(out / ".gopath"), GO111MODULE="off", GOTOOLCHAIN="local")
            fmt = subprocess.run([str(Path(a.go) / "bin/gofmt"), "-l", str(d / "main.go")], capture_output=True, text=True)
            vet = subprocess.run([str(gobin), "vet", str(d / "main.go")], capture_output=True, text=True, env=env, cwd=d)
            run = subprocess.run([str(gobin), "run", str(d / "main.go")], capture_output=True, text=True, env=env, cwd=d, timeout=120)
            ok_out = (run.stdout == want) if want else (run.returncode == 0 and "55" in run.stdout and "error: " in run.stdout)
            r = {"task": name, "gofmt_clean": fmt.returncode == 0 and fmt.stdout.strip() == "", "vet_ok": vet.returncode == 0,
                 "run_ok": run.returncode == 0, "output_ok": ok_out, "tokens": usage.get("completion_tokens")}
            r["pass"] = r["gofmt_clean"] and r["vet_ok"] and r["output_ok"]
            results.append(r); print(json.dumps(r), flush=True)
        for name, prompt, test in PY_TASKS:
            txt, usage = chat(prompt)
            code = block(txt, "python")
            d = out / name; d.mkdir(exist_ok=True)
            (d / "sol.py").write_text(code + "\n\n" + test + "\nprint('OK')\n"); (d / "response.txt").write_text(txt)
            run = subprocess.run([sys.executable, "-I", str(d / "sol.py")], capture_output=True, text=True, timeout=60)
            r = {"task": name, "pass": run.returncode == 0 and "OK" in run.stdout, "stderr": run.stderr[-300:], "tokens": usage.get("completion_tokens")}
            results.append(r); print(json.dumps(r), flush=True)
        for name, prompt, check in JSON_TASKS:
            txt, usage = chat(prompt, 600)
            d = out / name; d.mkdir(exist_ok=True); (d / "response.txt").write_text(txt)
            s = block(txt, "json").strip()
            try:
                o = json.loads(s); ok = bool(check(o)); err = None
            except Exception as e:
                ok, err = False, repr(e)[:200]
            r = {"task": name, "pass": ok, "err": err, "tokens": usage.get("completion_tokens")}
            results.append(r); print(json.dumps(r), flush=True)
    finally:
        stop_server(srv)
    summ = {"pack": str(a.pack), "pass": sum(r["pass"] for r in results), "total": len(results),
            "go_pass": sum(r["pass"] for r in results if r["task"].startswith("go_")),
            "py_pass": sum(r["pass"] for r in results if r["task"].startswith("py_")),
            "json_pass": sum(r["pass"] for r in results if r["task"].startswith("json_")), "results": results}
    (out / "coding.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("CODING", summ["pass"], "/", summ["total"], flush=True)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="c", required=True)
    p = sub.add_parser("corpus"); p.add_argument("--pack", required=True); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n-chat", type=int, default=40); p.add_argument("--n-code", type=int, default=40); p.add_argument("--n-reason", type=int, default=30)
    p.add_argument("--max-answer", type=int, default=900)
    p = sub.add_parser("score"); p.add_argument("--pack", required=True); p.add_argument("--corpus", required=True); p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=256); p.add_argument("--limit", type=int); p.add_argument("--engine-args", default="")
    p = sub.add_parser("compare"); p.add_argument("--corpus", required=True); p.add_argument("--packs", required=True); p.add_argument("--ref", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("coding"); p.add_argument("--pack", required=True); p.add_argument("--out", required=True); p.add_argument("--go", required=True)
    a = ap.parse_args()
    {"corpus": cmd_corpus, "score": cmd_score, "compare": cmd_compare, "coding": cmd_coding}[a.c](a)


if __name__ == "__main__":
    main()
