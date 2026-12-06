"""Internal run follow-up (c=8 split diagnosis, logprobs) one fresh basalt launch on RTX 5060 Ti box (RTX 5060 Ti 16 GB, sm_120, GPU 0 only), inside run337.sh.
Shipped 16 GB DFlash2 8K config (configs/rtx5060ti-16gb-wave8-champion-6fea4593.toml engine_args) with the shipped
pack 85d2c8607e, engine 6278d542 (CAS 5ff94f81) and profile A=2a49b086 / B=ac2ea854.
Native --serve wire, exact 8192-token prompts (fast side of the 8,194-token prefill step), greedy temperature=0.
PLAN bench: one short warmup, then per workload (prose, code, conv, structured) x REPS: C concurrent streams x NEW tokens.
PLAN gate: solo GEN per workload (8K, NEW tok), then a 4-slot and an 8-slot BGEN round (8K each, NEW tok).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: TAG PLAN(bench|gate) PROFILE(A|B) MODE(df2|spec0|bundled) C SLOTS DET(0|1) REPS NEW LP
Internal run follow-up variant: every request adds logprobs=LP; P / BP lines (pick lp + LP alternatives) are kept per stream.
"""
import hashlib, json, pathlib, re, subprocess, sys, threading, time

TAG, PLAN, PROF, MODE, C, SLOTS, DET, REPS, NEW, LP = sys.argv[1:11]
KEYS = f"temperature=0 logprobs={LP}"
C, REPS, NEW = int(C), int(REPS), int(NEW)
CTX = 8192
PROFILES = {"A": "/work/prof/2a49b086.prof", "B": "/work/prof/ac2ea854.prof"}
WORKLOADS = ["prose", "code", "conv", "structured"]
EXP = "a3b_down_stream_min=65,df2_max_t=8"

ARGS = ["/cas/basalt", "--serve", "--gpu", "0", "--model", "/pack/Qwen4-35B-A3B-NVFP4.basalt",
        "--spec", "0" if MODE == "spec0" else "8", "--kv", "int8", "--max-running", str(C), "--max-context", "8704",
        "--ple-io", "direct", "--ram-reserve-mib", "6144", "--prompt-cache", "0", "--mmap-experts",
        "--kv-resident", "0", "--vram-reserve-mib", "1024", "--checkpoint-pool-mib", "0", "--expert-cache", SLOTS,
        "--pool-workers", "8", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prefill-cpu-share", "0",
        "--suffix-draft", "0", "--expert-profile", PROFILES[PROF]]
if MODE == "df2":
    ARGS += ["--dflash2", "/dflash2"]
ARGS += ["--exp", EXP]
if DET == "1":
    ARGS += ["--deterministic-parity"]

filler = pathlib.Path("/work/fx/padding.ids").read_text().strip().split(",")
sep = pathlib.Path("/work/fx/separator.ids").read_text().strip().split(",")
SUFFIX = {w: pathlib.Path(f"/work/fx/{w}.ids").read_text().replace(",", " ").split() for w in WORKLOADS}
for w, s in SUFFIX.items():
    assert s[:3] == ["248045", "846", "198"] and s.count("248045") == 2, w


def make_ids(workload, stream, rep):
    suffix = SUFFIX[workload]
    n = CTX - len(suffix) - len(sep)
    pos = (257 * stream + 1009 * rep) % len(filler)
    rotated = filler[pos:] + filler[:pos]
    body = (rotated * (n // len(filler) + 1))[:n]
    ids = suffix[:3] + body + sep + suffix[3:]
    assert len(ids) == CTX and all(t.isdecimal() for t in ids) and ids.count("248045") == 2
    return ids


log_path = pathlib.Path(f"logs/{TAG}.engine")
wire = open(f"logs/{TAG}.wire", "w", buffering=1)
t_launch = time.monotonic()
proc = subprocess.Popen(ARGS, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log_path.open("w"), text=True, bufsize=1)


def line():
    s = proc.stdout.readline()
    if not s:
        raise RuntimeError(f"engine exit {proc.poll()}")
    if not s.startswith(("T ", "BT ", "P ", "BP ")):
        wire.write(s)
    f = s.split()
    if f and f[0] in ("ERR", "BWAIT", "BPREEMPT"):
        raise RuntimeError(s.strip()[:300])
    return f


def send(s):
    proc.stdin.write(s + "\n")
    proc.stdin.flush()


def solo(ids, new):
    start = time.monotonic()
    send(f"GEN {new} {KEYS} {','.join(ids)}")
    times, out, lps = [], [], []
    while True:
        f = line()
        if f[:1] == ["P"]:
            lps.append(f[1:])
        if f[:1] == ["T"]:
            now = time.monotonic()
            for tok in f[1:]:
                times.append(now)
                out.append(int(tok))
        elif f[:1] == ["DONE"]:
            break
    end = time.monotonic()
    assert len(out) == int(f[1]) and int(f[2]) == len(ids) and (len(out) == new or (len(out) > 1 and f[5] == "stop")), (f, len(out))
    eng = len(out) * 1000.0 / float(f[4])
    wall = (len(out) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else eng
    return dict(streams=1, prompt_tokens=[int(f[2])], output_tokens=[len(out)], total_output_tokens=len(out),
                ttft_s=[times[0] - start], e2e_wall_s=end - start, e2e_tps=len(out) / (end - start),
                decode_tps=wall, engine_decode_tps=eng, stream_decode_tps=[wall], done=[" ".join(f)],
                prompt_sha256=[hashlib.sha256(",".join(ids).encode()).hexdigest()], output_ids=[out], logprobs=[lps])


def batch(prompts, new):
    n = len(prompts)

    def submit():
        for i, p in enumerate(prompts):
            more = " more=1" if i + 1 < n else ""
            send(f"BGEN {i} {new} {KEYS}{more} {','.join(p)}")

    start = time.monotonic()
    th = threading.Thread(target=submit, daemon=True)
    th.start()
    outs = [[] for _ in range(n)]
    tims = [[] for _ in range(n)]
    admissions, admitted, dones, overlap = [], set(), {}, False
    lps = [[] for _ in range(n)]
    while len(dones) < n:
        f = line()
        if not f:
            continue
        if f[0] == "DONE":
            admissions.append(" ".join(f))
        elif f[0] == "BP":
            lps[int(f[1])].append(f[2:])
        elif f[0] == "P":
            lps[len(admissions)].append(f[1:])
        elif f[0] == "BADM":
            admitted.add(int(f[1]))
        elif f[0] in ("T", "BT"):
            slot = len(admissions) if f[0] == "T" else int(f[1])
            toks = f[1:] if f[0] == "T" else f[2:]
            now = time.monotonic()
            outs[slot].extend(map(int, toks))
            tims[slot].extend([now] * len(toks))
            if len(admitted) == n and not dones:
                overlap = True
        elif f[0] == "BDONE":
            dones[int(f[1])] = f
    end = time.monotonic()
    th.join(timeout=5)
    assert overlap and len(admissions) == n and all(int(a.split()[2]) == CTX for a in admissions), (overlap, admissions)
    for i, o in enumerate(outs):
        d = dones[i]
        assert len(o) == int(d[2]) and (len(o) == new or (len(o) > 1 and d[3] == "stop")), (i, d, len(o))
    wall = [(len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 and t[-1] > t[0] else 0.0 for t in tims]
    eng = [len(outs[i]) * 1000.0 / float(dones[i][4]) for i in range(n)]
    tot = sum(len(o) for o in outs)
    return dict(streams=n, prompt_tokens=[int(a.split()[2]) for a in admissions], output_tokens=[len(o) for o in outs],
                total_output_tokens=tot, ttft_s=[t[0] - start for t in tims], e2e_wall_s=end - start,
                e2e_tps=tot / (end - start), decode_tps=sum(wall), engine_decode_tps=sum(eng), stream_decode_tps=wall,
                done=[" ".join(dones[i]) for i in range(n)] + admissions,
                prompt_sha256=[hashlib.sha256(",".join(p).encode()).hexdigest() for p in prompts], output_ids=outs, logprobs=lps)


rows = []
err = None
try:
    while line()[:1] != ["READY"]:
        pass
    ready_s = time.monotonic() - t_launch
    if PLAN == "bench":
        warm = SUFFIX["conv"]
        solo(warm, 32)
        for w in WORKLOADS:
            for rep in range(REPS):
                prompts = [make_ids(w, s, rep) for s in range(C)]
                r = solo(prompts[0], NEW) if C == 1 else batch(prompts, NEW)
                r.update(workload=w, rep=rep, kind=f"c{C}")
                rows.append(r)
                print(f"{TAG} {w} rep{rep} dec={r['decode_tps']:.2f} e2e={r['e2e_tps']:.2f} out={r['total_output_tokens']}", file=sys.stderr, flush=True)
    elif PLAN == "gate":
        for w in WORKLOADS:
            r = solo(make_ids(w, 0, 0), NEW)
            r.update(workload=w, rep=0, kind="solo")
            rows.append(r)
        for k in (4, 8):
            if k > C:
                continue
            prompts = [make_ids(WORKLOADS[s % 4], s, 0) for s in range(k)]
            r = batch(prompts, NEW)
            r.update(workload="mixed", rep=0, kind=f"bgen{k}")
            rows.append(r)
    elif PLAN in ("b8b8", "b4b8", "b8"):  # follow-up: batch rounds only, no solo history (k = 4 / 8 slots, same prompts as gate)
        for rep, k in enumerate({"b8b8": (8, 8), "b4b8": (4, 8), "b8": (8,)}[PLAN]):
            prompts = [make_ids(WORKLOADS[s % 4], s, 0) for s in range(k)]
            r = batch(prompts, NEW)
            r.update(workload="mixed", rep=rep, kind=f"bgen{k}")
            rows.append(r)
    else:
        raise SystemExit(f"bad plan {PLAN}")
    send("QUIT")
    proc.wait(timeout=120)
except Exception as e:  # report and fail closed
    err = repr(e)[:500]
    ready_s = locals().get("ready_s")
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=30)

txt = log_path.read_text(errors="replace")
crash = [w for w in ("SIGSEGV", "illegal memory", "out of memory", "CUDA_ERROR", "Aborted", "core dumped") if w in txt]
acc = re.findall(r"drafts accepted (\d+) of (\d+)", txt)
prefill = [dict(tokens=int(a), reused=int(b), read=int(c), ms=int(d)) for a, b, c, d in
           re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms", txt)]
hits = [tuple(map(int, m)) for m in re.findall(r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)", txt)]
print(json.dumps(dict(
    authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], tag=TAG, plan=PLAN, profile=PROF,
    profile_path=PROFILES[PROF], mode=MODE, c=C, slots=int(SLOTS), det=DET == "1", reps=REPS, new=NEW, ctx=CTX, args=ARGS,
    ready_s=ready_s, wall_s=round(time.monotonic() - t_launch, 2), error=err, crash=crash,
    preempted="preempted at" in txt,
    drafter_lines=[l.strip() for l in txt.splitlines() if re.search(r"draft|dflash|mtp", l, re.I) and "drafts accepted" not in l][:12],
    drafts_accepted=sum(int(a) for a, _ in acc), drafts_offered=sum(int(o) for _, o in acc),
    prefill=prefill, decode_hits=sum(a for a, _ in hits), decode_lookups=sum(b for _, b in hits),
    vram_free_loaded=re.findall(r"(\d+) MiB of VRAM free with everything loaded", txt),
    serve_head=[l.strip() for l in txt.splitlines()[:40]],
    rows=rows)), flush=True)
sys.exit(1 if (err or crash) else 0)
