"""Internal run: Basalt --serve slot-0 restore state leak, repro + isolation + parity harness (one fresh basalt launch).
Based on the earlier run's measure349lp.py (same native --serve wire, same 8192-token prompts, greedy, logprobs on every request).
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).

argv: TAG CFG PLAN
  CFG  : path of a JSON object {"args": [...full engine argv...], "lp": 5, "new": 64}
  PLAN : steps separated by ';'
         solo:<P>             one GEN of prompt P (runs in slot 0, the solo session)
         bgen:<P0>,<P1>,...   one BGEN round, stream i in slot i
  prompts: W<k> = internal run gate prompt of stream k (workload k%4, rotation k, rep 0); M = the marker prompt (fx/marker.ids)
Every stream records output ids and per-pick logprobs (pick lp + LP alternatives).
"""
import hashlib, json, pathlib, re, subprocess, sys, threading, time

TAG, CFG, PLAN = sys.argv[1:4]
cfg = json.loads(pathlib.Path(CFG).read_text())
ARGS, LP, NEW = cfg["args"], int(cfg.get("lp", 5)), int(cfg.get("new", 64))
KEYS = f"temperature=0 logprobs={LP}" if LP > 0 else "temperature=0"
CTX = 8192
WORKLOADS = ["prose", "code", "conv", "structured"]
MARKER_IDS = {89417, 81809}   # the rare pieces of " Vexmortlund" (629 325 89417 81809)

FX = pathlib.Path(cfg.get("fx", "/work/fx"))
filler = (FX / "padding.ids").read_text().strip().split(",")
sep = (FX / "separator.ids").read_text().strip().split(",")
SUFFIX = {w: (FX / f"{w}.ids").read_text().replace(",", " ").split() for w in WORKLOADS}
MARK = (FX / "marker.ids").read_text().strip().split(",")
assert len(MARK) == CTX


def make_ids(workload, stream, rep):
    suffix = SUFFIX[workload]
    n = CTX - len(suffix) - len(sep)
    pos = (257 * stream + 1009 * rep) % len(filler)
    rotated = filler[pos:] + filler[:pos]
    body = (rotated * (n // len(filler) + 1))[:n]
    ids = suffix[:3] + body + sep + suffix[3:]
    assert len(ids) == CTX
    return ids


def prompt(name):
    if name == "M":
        return MARK
    if name.startswith("W"):
        k = int(name[1:])
        return make_ids(WORKLOADS[k % 4], k, 0)
    raise SystemExit(f"bad prompt {name}")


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


def marker_hits(out, lps):
    picks = sum(1 for t in out if t in MARKER_IDS)
    topk = sum(1 for p in lps for a in p[2:] if int(a.split(":")[0]) in MARKER_IDS)
    return picks, topk


def solo(ids, new):
    start = time.monotonic()
    send(f"GEN {new} {KEYS} {','.join(ids)}")
    out, lps = [], []
    while True:
        f = line()
        if f[:1] == ["P"]:
            lps.append(f[1:])
        elif f[:1] == ["T"]:
            out.extend(int(t) for t in f[1:])
        elif f[:1] == ["DONE"]:
            break
    return dict(streams=1, e2e_wall_s=time.monotonic() - start, done=[" ".join(f)],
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
    lps = [[] for _ in range(n)]
    admissions, dones = [], {}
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
        elif f[0] in ("T", "BT"):
            slot = len(admissions) if f[0] == "T" else int(f[1])
            outs[slot].extend(map(int, f[1:] if f[0] == "T" else f[2:]))
        elif f[0] == "BDONE":
            dones[int(f[1])] = f
    th.join(timeout=5)
    return dict(streams=n, e2e_wall_s=time.monotonic() - start, done=[" ".join(dones[i]) for i in range(n)] + admissions,
                prompt_sha256=[hashlib.sha256(",".join(p).encode()).hexdigest() for p in prompts], output_ids=outs, logprobs=lps)


rows, err, ready_s = [], None, None
try:
    while line()[:1] != ["READY"]:
        pass
    ready_s = time.monotonic() - t_launch
    for si, step in enumerate(PLAN.split(";")):
        kind, _, spec = step.partition(":")
        names = spec.split(",")
        if kind == "solo":
            r = solo(prompt(names[0]), NEW)
        elif kind == "bgen":
            r = batch([prompt(x) for x in names], NEW)
        else:
            raise SystemExit(f"bad step {step}")
        r.update(step=si, kind=kind, prompts=names,
                 marker=[marker_hits(o, l) for o, l in zip(r["output_ids"], r["logprobs"])])
        rows.append(r)
        print(f"{TAG} step{si} {step[:60]} row0={r['logprobs'][0][0][:2] if r['logprobs'][0] else None}", file=sys.stderr, flush=True)
    send("QUIT")
    proc.wait(timeout=120)
except Exception as e:  # report and fail closed
    err = repr(e)[:500]
finally:
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=30)

txt = log_path.read_text(errors="replace")
crash = [w for w in ("SIGSEGV", "illegal memory", "out of memory", "CUDA_ERROR", "Aborted", "core dumped") if w in txt]
print(json.dumps(dict(
    authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], tag=TAG, plan=PLAN, cfg=cfg,
    ready_s=ready_s, wall_s=round(time.monotonic() - t_launch, 2), error=err, crash=crash,
    dbg=[l.strip() for l in txt.splitlines() if "DBG360" in l],
    rows=rows)), flush=True)
sys.exit(1 if (err or crash) else 0)
