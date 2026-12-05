"""optbot159 exact greedy token-ID parity on spark1 GB10: 02399f7b --exp df2_nvfp4_head_screen=1 vs =0 (NVFP4 DFlash2 2-bit draft head screen).

Engine-direct stdin protocol (--serve --max-running 8), card flags, fixed full residency (--expert-cache 10240 = 40x256,
the zero-doorbell graph that runs resident_plan_kernel). One engine process per (binary, arm); inside it the together runs
at c = 1, 4, 8 in that order, each slot its own 8192-token prompt (a distinct slice of long32k.ids followed by a
bench fixture), temperature 0, TOKENS new tokens per slot.

  parity.py <label> <binary> <spec0|dflash2> <screen 0|1> --out DIR
"""
import json, pathlib, sys, time
MODEL = "/home/lasse/qwen4-work/models/Qwen4-35B-A3B-NVFP4.basalt"
DF2 = "/home/lasse/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/home/lasse/qwen4-work/sm121-39/pinned/data/profiles/qwen4exp-40x256.prof"
FIX = pathlib.Path("/home/lasse/qwen4/rc1-tier1/fixtures")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"
import sys as _s
SCREEN = _s.argv[4] if len(_s.argv) > 4 and _s.argv[4] in ("0", "1") else "0"
EXP = EXP + ",df2_nvfp4_head_screen=" + SCREEN
COMMON = ["--kv", "int8", "--prompt-cache", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--suffix-draft", "0",
          "--ple-io", "mapped", "--exp", EXP, "--expert-profile", PROFILE, "--expert-cache", "10240",
          "--max-context", "8848", "--max-running", "8"]
ARMS = {"spec0": ["--spec", "0"], "dflash2": ["--spec", "8", "--dflash2", DF2]}
import os
CONCS = tuple(int(x) for x in os.environ.get("PAR_CONCS", "1,4,8").split(","))
TOKENS = int(os.environ.get("PAR_TOKENS", "256"))
PLEN = 8192

def ids(name):
    return [int(t) for t in (FIX / f"{name}.ids").read_text().split(",") if t.strip()]

LONG = ids("long32k")
TAILS = [ids(n) for n in ("code", "conv", "prose", "struct")]

def prompt(j):
    tail = TAILS[j % 4]
    n = PLEN - len(tail)
    off = (j * 367) % (len(LONG) - n)
    p = LONG[off:off + n] + tail
    assert len(p) == PLEN
    return ",".join(map(str, p))

class Engine:
    def __init__(self, cmd, err):
        self.p = __import__("subprocess").Popen(cmd, stdin=-1, stdout=-1, stderr=open(err, "w"), text=True, bufsize=1)
        t0 = time.time()
        for line in self.p.stdout:
            if line.startswith("READY"):
                self.load_s = time.time() - t0
                return
        raise RuntimeError(f"exited before READY rc={self.p.wait()}")
    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()
    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("engine exited")
        return line.rstrip("\n")
    def stop(self):
        try:
            self.send("QUIT"); self.p.wait(timeout=120)
        except Exception:
            self.p.kill(); self.p.wait()

def together(eng, c):
    toks = {b: [] for b in range(c)}
    live = set()
    t0 = time.time()
    def handle(line, admitting):
        f = line.split()
        if not f: return None
        if f[0] == "T" and admitting >= 0: toks[admitting].append(int(f[1]))
        elif f[0] == "BT": toks[int(f[1])].extend(int(x) for x in f[2:])
        elif f[0] == "BDONE": live.discard(int(f[1]))
        elif f[0] == "BADM":
            b = int(f[1])
            if f[2] != "0": live.add(b)
            return b
        elif f[0] == "ERR": raise RuntimeError(line)
        return None
    for b in range(c):
        eng.send(f"BGEN {b} {TOKENS} temperature=0 {prompt(b)}")
        while handle(eng.read(), b) != b: pass
    while live: handle(eng.read(), -1)
    return [toks[b] for b in range(c)], time.time() - t0

def main():
    label, binary, arm = sys.argv[1:4]
    out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1]); out.mkdir(parents=True, exist_ok=True)
    cmd = [binary, "--serve", "--model", MODEL, *COMMON, *ARMS[arm]]
    (out / f"{label}.cmd.json").write_text(json.dumps(cmd, indent=1) + "\n")
    rec = {"label": label, "binary": binary, "arm": arm, "screen": SCREEN, "tokens": TOKENS, "prompt_tokens": PLEN, "by_c": {}}
    eng = Engine(cmd, out / f"{label}.err")
    rec["load_s"] = eng.load_s
    rc = 0
    try:
        for c in CONCS:
            t, wall = together(eng, c)
            rec["by_c"][str(c)] = {"ids": t, "wall_s": wall, "lengths": [len(x) for x in t]}
            print(f"{label} c={c} wall={wall:.1f}s lengths={sorted(set(len(x) for x in t))}", flush=True)
    except RuntimeError as e:
        rec["error"] = str(e); rc = 2
    finally:
        eng.stop()
    (out / f"{label}.ids.json").write_text(json.dumps(rec))
    sys.exit(rc)

if __name__ == "__main__":
    main()
