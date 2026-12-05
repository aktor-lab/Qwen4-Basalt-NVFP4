"""Internal run one parity leg on RTX 5060 Ti box (RTX 5060 Ti 16 GB, sm_120a, GPU 0 only), inside the run-0fc3f1.sh container.
One fresh `basalt --serve` (stdin wire) with --deterministic-parity on the bundled-DF2 pack 85d2c8607e, 16 GB low-cache
recipe (--kv int8 --kv-resident 0 --mmap-experts --expert-cache SLOTS --prompt-cache 0 --max-running 8).
Rows: 5 solo GEN @256 (conv, struct, prose, code, conv-repeat), one 4-slot BGEN @128, one 8-slot BGEN @128.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
argv: TAG ARM(base|cand) SLOTS VARIANT(default|df2nvfp4|spec0)
"""
import json, re, subprocess, sys, threading, time
from pathlib import Path

TAG, ARM, SLOTS, VARIANT = sys.argv[1:5]
ENGINES = {"base": "/cas/base/basalt", "cand": "/cas/cand/basalt"}
PACK = "/pack/Qwen4-35B-A3B-NVFP4.basalt"
VFLAGS = {"default": [], "df2nvfp4": ["--drafter", "dflash2-nvfp4"], "spec0": ["--spec", "0"]}
ARGS = [ENGINES[ARM], "--serve", "--model", PACK, "--gpu", "0", "--kv", "int8", "--kv-resident", "0",
        "--max-running", "8", "--max-context", "8192", "--ple-io", "direct", "--ram-reserve-mib", "6144",
        "--prompt-cache", "0", "--mmap-experts", "--vram-reserve-mib", "1024", "--checkpoint-pool-mib", "0",
        "--expert-cache", SLOTS, "--pool-workers", "8", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
        "--prefill-cpu-share", "0", "--suffix-draft", "0", "--expert-profile", "/work/qwen4exp-40x256.prof",
        "--deterministic-parity", "--exp", "a3b_down_stream_min=65,host_moe_plan=0", *VFLAGS[VARIANT]]


def fx(name):
    if name == "p2k":
        return ",".join(Path("/work/fx/prefill.ids").read_text().replace("\n", ",").split(",")[:2048])
    p = Path(f"/work/fx/{name}.ids")
    if not p.exists():
        p = Path(f"/work/{name}.ids")
    return ",".join(t for t in p.read_text().replace("\n", ",").replace(" ", "").split(",") if t)


SOLO = [("conv", 256), ("struct", 256), ("prose", 256), ("code", 256), ("conv", 256)]
BATCHES = [("bgen4", 128, ["conv", "struct", "prose", "code"]),
           ("bgen8", 128, ["conv", "struct", "prose", "code", "chat", "thinking", "p2k", "conv"])]


def main():
    log = Path(f"logs/{TAG}.engine")
    wire = open(f"logs/{TAG}.wire", "w", buffering=1)
    t0 = time.monotonic()
    proc = subprocess.Popen(ARGS, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log.open("w"), text=True, bufsize=1)

    def line():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"engine exit {proc.poll()}")
        wire.write(s)
        f = s.split()
        if f and f[0] in ("ERR", "BWAIT", "BPREEMPT"):
            raise RuntimeError(s.strip()[:300])
        return f

    def send(s):
        proc.stdin.write(s + "\n"); proc.stdin.flush()

    rows = {}
    try:
        while line()[:1] != ["READY"]:
            pass
        ready_s = time.monotonic() - t0
        for k, (name, n) in enumerate(SOLO):
            send(f"GEN {n} temperature=0 {fx(name)}")
            ids = []
            while True:
                f = line()
                if f[:1] == ["T"]:
                    ids += map(int, f[1:])
                elif f[:1] == ["DONE"]:
                    assert ids and len(ids) == int(f[1]), (name, len(ids), f)
                    rows[f"solo{k}:{name}"] = ids
                    break
        for tag, n, names in BATCHES:
            prompts = [fx(x) for x in names]

            def submit():
                for i, p in enumerate(prompts):
                    more = " more=1" if i + 1 < len(prompts) else ""
                    send(f"BGEN {i} {n} temperature=0{more} {p}")
            th = threading.Thread(target=submit, daemon=True); th.start()
            outs = [[] for _ in prompts]
            admissions, admitted, dones, overlap = [], set(), {}, False
            while len(dones) < len(prompts):
                f = line()
                if not f:
                    continue
                if f[0] == "DONE":
                    admissions.append(f)
                elif f[0] == "BADM":
                    admitted.add(int(f[1]))
                elif f[0] in ("T", "BT"):
                    slot = len(admissions) if f[0] == "T" else int(f[1])
                    outs[slot].extend(map(int, f[1 if f[0] == "T" else 2:]))
                    if len(admitted) == len(prompts) and not dones:
                        overlap = True
                elif f[0] == "BDONE":
                    dones[int(f[1])] = f
                    assert len(outs[int(f[1])]) == int(f[2]) and int(f[2]) > 0, (tag, f, len(outs[int(f[1])]))
            th.join(timeout=5)
            assert overlap and len(admissions) == len(prompts), (tag, overlap, len(admissions))
            for i, o in enumerate(outs):
                rows[f"{tag}:{i}:{names[i]}"] = o
        send("QUIT")
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.kill(); proc.wait(timeout=30)
    txt = log.read_text(errors="replace")
    crash = [w for w in ("SIGSEGV", "illegal memory", "out of memory", "CUDA_ERROR", "Aborted") if w in txt]
    acc = re.findall(r"drafts accepted (\d+) of (\d+)", txt)
    print(json.dumps(dict(
        authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], tag=TAG, arm=ARM, slots=SLOTS,
        variant=VARIANT, args=ARGS, ready_s=round(ready_s, 2), wall_s=round(time.monotonic() - t0, 2), crash=crash,
        drafter_lines=[l.strip() for l in txt.splitlines() if "drafter" in l.lower() or "dflash" in l.lower()][:8],
        drafts_accepted=sum(int(a) for a, _ in acc), drafts_offered=sum(int(o) for _, o in acc),
        fallbacks=[l.strip() for l in txt.splitlines() if re.search(r"fall(s|ing)? ?back|fallback|disabled|is off", l, re.I)][:12],
        vram_free_loaded=re.findall(r"(\d+) MiB of VRAM free with everything loaded", txt),
        rows=rows)), flush=True)
    if crash:
        sys.exit(3)


if __name__ == "__main__":
    main()
