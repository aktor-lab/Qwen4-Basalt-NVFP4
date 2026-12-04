#!/usr/bin/env python3
"""Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
Item #26 multi-request reset cell. One engine session, a sequence of solo GEN requests that each start at position 0
(so every request after the first goes through QfnEngine::zero_slot on a slot the previous request used), with
prompts repeated out of order. Every request's 128 greedy IDs must equal the af7153c7 spec-0 oracle for that prompt.
--mr 1 and --det 1 select the solo engine (no batch slots), the path the new zero_slot async-commit drain is on.
usage: reset_i26.py --tag T --binary B --spec 8 --width 8 [--extra-exp ..] [--mr 8] [--det 0]"""
import argparse, json, os, subprocess, sys, time, fcntl
from pathlib import Path
L = Path.home() / "qwen4-work/lane3-dflash2"; H = Path.home() / "qwen4-work/item26-screen"; O = Path.home() / "qwen4-work/item4-screen"
M = Path.home() / "models"
p = argparse.ArgumentParser()
p.add_argument("--tag", required=True); p.add_argument("--binary", required=True)
p.add_argument("--spec", type=int, default=8); p.add_argument("--width", type=int, default=8)
p.add_argument("--extra-exp", default=""); p.add_argument("--mr", type=int, default=8); p.add_argument("--det", type=int, default=0)
a = p.parse_args()
SEQ = ["conv", "code", "conv", "struct", "prose", "code", "conv", "prose", "struct", "conv"]
out = H / "trials" / f"{a.tag}-reset"; out.mkdir(parents=True, exist_ok=True)
ref0 = json.loads((O / "trials/base-af7153c7-direct-int8-0-short/rows.json").read_text())
refcmd = json.loads((O / "trials/base-af7153c7-direct-int8-0-short/cmd.json").read_text())
def val(flag): return refcmd[refcmd.index(flag) + 1]
cmd = [a.binary, "--serve", "--model", val("--model"), "--spec", str(a.spec), "--max-context", "8448", "--kv", "int8", "--ple-io", "direct",
       "--expert-cache", "10240", "--expert-profile", val("--expert-profile"), "--resident-experts", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
       "--prompt-cache", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "1024", "--pool-workers", "4", "--prefill-cpu-share", "0"]
if a.width: cmd += ["--dflash2", str(M / "RadixArk--Qwen4-35B-A3B-Dflash2"), "--exp", f"df2_max_t={a.width}" + ("," + a.extra_exp if a.extra_exp else "")]
cmd += ["--max-running", str(a.mr), "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647"]
if a.det: cmd += ["--deterministic-parity"]
(out / "cmd.json").write_text(json.dumps(cmd))
res = []
with open(L.parent / "wave3/gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    proc = subprocess.Popen(cmd, cwd=L, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(out / "engine.log").open("w"), bufsize=1, text=True)
    wire = (out / "wire.log").open("w", buffering=1)
    def line():
        s = proc.stdout.readline()
        if not s: raise RuntimeError(f"engine exit {proc.poll()}")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")): raise RuntimeError(s)
        return s.strip().split()
    try:
        while line()[:1] != ["READY"]: pass
        for i, name in enumerate(SEQ):
            proc.stdin.write(f"GEN 128 temperature=0 seed=42 {(L / 'fixtures' / (name + '.ids')).read_text().strip()}\n"); proc.stdin.flush()
            ids = []
            while True:
                t = line()
                if t[:1] == ["T"]: ids += list(map(int, t[1:]))
                if t[:1] == ["DONE"]: break
            r = ref0[name]["ids"]
            f = next((k for k, (x, y) in enumerate(zip(ids, r)) if x != y), None)
            if f is None and len(ids) != len(r): f = min(len(ids), len(r))
            res.append(dict(i=i, prompt=name, n=len(ids), result="match" if f is None else f"first_diff@{f}", ids=ids))
    except Exception as e:
        res.append(dict(error=str(e)[:400]))
    finally:
        proc.terminate()
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
ok = len(res) == len(SEQ) and all(r.get("result") == "match" for r in res)
log = (out / "engine.log").read_text()
summ = dict(tag=a.tag, passed=ok, requests=len(SEQ), matched_ids=sum(128 for r in res if r.get("result") == "match"), total_ids=128 * len(SEQ),
            sequence=[(r.get("prompt"), r.get("result", r.get("error"))) for r in res], max_running=a.mr, deterministic_parity=bool(a.det),
            engine_errors=[l for l in log.splitlines() if "ERR" in l or "error" in l.lower()][:5])
(out / "rows.json").write_text(json.dumps(res)); (out / "summary.json").write_text(json.dumps(summ, indent=1))
print(f"RESET {a.tag:40s} {summ['matched_ids']}/{summ['total_ids']} " + ("PASS" if ok else "FAIL " + json.dumps(summ["sequence"])))
sys.exit(0 if ok else 1)
