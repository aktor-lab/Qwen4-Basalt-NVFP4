#!/usr/bin/env python3
"""Item #35 KV quality: teacher-forced full-vocab KL + top-1 agreement + greedy prefix vs --kv fp16.
Raw basalt engine (--serve stdin protocol), spec 0, solo. Per prompt: fp16 greedy GEN N (EOS disabled)
-> reference stream; every mode teacher-forces that stream with `score=<len(prompt)-1> score_top=0`
(whole-vocab f32 log-prob rows) and also greedy-decodes N tokens for the exact-prefix comparison.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai)."""
import json, os, pathlib, subprocess as sp, sys, time, hashlib
import numpy as np

BIN = "/scratch/work/basalt-1263-rebase/build/bin/basalt"
MODEL = "/scratch/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/scratch/work/basalt-1263-rebase/repo/data/profiles/qwen4exp-40x256.prof"
FIX = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")
OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/scratch/work/item35-kv-quality/kl")
NGEN = int(os.environ.get("NGEN", "512"))
MODES = os.environ.get("MODES", "fp16,int8,k8v5,k8v4").split(",")
PROMPTS = [("code", "code"), ("prose", "prose"), ("structured", "struct"),
           ("code_8k", "8192-code"), ("prose_8k", "8192-prose"), ("structured_8k", "8192-structured")]
ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
OUT.mkdir(parents=True, exist_ok=True)

def wait_idle():
    for _ in range(120):
        if not sp.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True, env=ENV).strip():
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 busy")

class Eng:
    def __init__(self, mode, rows):
        d = OUT / mode; d.mkdir(exist_ok=True); kv = mode.split("_")[0]
        self.rows = rows
        if rows.exists(): rows.unlink()
        cmd = [BIN, "--serve", "--model", MODEL, "--spec", "0", "--max-context", "9216", "--kv", kv,
               "--ple-io", "direct", "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
               "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0", "--ram-reserve-mib", "4096",
               "--vram-reserve-mib", "6200", "--pool-workers", "4", "--prefill-cpu-share", "0",
               "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647", "--ppl-out", str(rows)]
        (d / "cmd.json").write_text(json.dumps(cmd))
        wait_idle()
        self.p = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=(d / "engine.log").open("w"), text=True, bufsize=1, env=ENV)
        self.wire = (d / "wire.log").open("w", buffering=1)
        while self.line()[:1] != ["READY"]: pass
        self.off = 0
    def line(self):
        s = self.p.stdout.readline()
        if not s: raise RuntimeError(f"engine exit {self.p.poll()}")
        self.wire.write(s[:400] + ("\n" if len(s) > 400 else ""))
        if s.startswith("ERR"): raise RuntimeError(s)
        return s.split()
    def gen(self, ids, n, keys="temperature=0"):
        self.p.stdin.write(f"GEN {n} {keys} {','.join(map(str, ids))}\n"); self.p.stdin.flush()
        out = []
        while True:
            t = self.line()
            if t[:1] == ["T"]: out += list(map(int, t[1:]))
            if t[:1] == ["DONE"]: return out, t
    def score(self, ids, first, nv):
        self.gen(ids, 1, f"score={first} score_top=0 ppl_t=16")
        sz = self.rows.stat().st_size
        with self.rows.open("rb") as f:
            f.seek(self.off); buf = f.read(sz - self.off)
        self.off = sz
        rec = 12 + 4 * nv
        assert len(buf) % rec == 0, (len(buf), rec)
        n = len(buf) // rec
        a = np.frombuffer(buf, dtype=np.uint8).reshape(n, rec)
        pos = a[:, :8].copy().view(np.int64)[:, 0]; tgt = a[:, 8:12].copy().view(np.int32)[:, 0]
        lp = a[:, 12:].copy().view(np.float32)
        return pos, tgt, lp
    def close(self):
        self.p.stdin.close()
        try: self.p.wait(30)
        except sp.TimeoutExpired: self.p.kill(); self.p.wait()
        self.wire.close(); wait_idle()

def nvocab_from(rows_bytes_per_row): return (rows_bytes_per_row - 12) // 4

def main():
    prompts = {k: list(map(int, (FIX / f"{f}.ids").read_text().strip().split(","))) for k, f in PROMPTS}
    refp = OUT / "ref_streams.json"
    ref = json.loads(refp.read_text()) if refp.exists() else {}
    summary = json.loads((OUT / "kl_summary.json").read_text()) if (OUT / "kl_summary.json").exists() else {}
    NV = None
    for mode in MODES:
        t0 = time.time()
        rows = OUT / mode / "rows.bin"; (OUT / mode).mkdir(exist_ok=True)
        e = Eng(mode, rows)
        res = {"prompts": {}}
        try:
            gens = {}
            for k in prompts:
                g, done = e.gen(prompts[k], NGEN)
                assert len(g) == NGEN, (k, len(g), done)
                gens[k] = g
            if mode == "fp16" and not ref:
                ref = {k: {"prompt_len": len(prompts[k]), "cont": gens[k]} for k in prompts}
                refp.write_text(json.dumps(ref))
            (OUT / mode / "greedy.json").write_text(json.dumps(gens))
            for k in prompts:
                pl, cont = ref[k]["prompt_len"], ref[k]["cont"]
                stream = prompts[k] + cont
                # probe vocab from first call
                if NV is None:
                    e.gen(stream[:pl + 2], 1, f"score={pl - 1} score_top=0 ppl_t=16")
                    sz = rows.stat().st_size; NV = (sz - e.off) // 2 - 12; NV //= 4
                    # recompute exactly: 2 rows written (pl-1, pl)
                    NV = ((sz - e.off) // 2 - 12) // 4
                    e.off = sz
                pos, tgt, lp = e.score(stream, pl - 1, NV)
                assert len(pos) == len(cont), (k, len(pos), len(cont))
                assert (tgt == np.array(cont)).all()
                np.save(OUT / mode / f"{k}.lp16.npy", lp.astype(np.float16)) if False else None
                if mode == "fp16":
                    np.save(OUT / "fp16" / f"{k}.lp.npy", lp)
                    res["prompts"][k] = {"rows": int(len(pos)), "nll_mean": float(-lp[np.arange(len(tgt)), tgt].mean()),
                                         "greedy_matches_teacher_forced_argmax": float((lp.argmax(1) == tgt).mean())}
                else:
                    r = np.load(OUT / "fp16" / f"{k}.lp.npy")
                    pr = np.exp(r)
                    kl = (pr * (r - lp)).sum(1)
                    top1 = (r.argmax(1) == lp.argmax(1))
                    g, rc = gens[k], cont
                    pre = next((i for i in range(NGEN) if g[i] != rc[i]), NGEN)
                    res["prompts"][k] = {"rows": int(len(pos)), "kl_mean": float(kl.mean()), "kl_p95": float(np.percentile(kl, 95)),
                        "kl_p99": float(np.percentile(kl, 99)), "kl_max": float(kl.max()), "top1_agree_pct": float(top1.mean() * 100),
                        "nll_mean": float(-lp[np.arange(len(tgt)), tgt].mean()), "nll_ref_mean": float(-r[np.arange(len(tgt)), tgt].mean()),
                        "greedy_prefix": pre, "greedy_tokens": NGEN}
                    np.save(OUT / mode / f"{k}.kl.npy", kl.astype(np.float32))
                    np.save(OUT / mode / f"{k}.top1.npy", top1)
                print(mode, k, json.dumps(res["prompts"][k]), flush=True)
            rows.unlink()
        finally:
            e.close()
        res["wall_s"] = round(time.time() - t0, 1); res["n_vocab"] = NV
        if mode != "fp16":
            kls = np.concatenate([np.load(OUT / mode / f"{k}.kl.npy") for k in prompts])
            t1 = np.concatenate([np.load(OUT / mode / f"{k}.top1.npy") for k in prompts])
            res["overall"] = {"rows": int(len(kls)), "kl_mean": float(kls.mean()), "kl_p95": float(np.percentile(kls, 95)),
                              "kl_p99": float(np.percentile(kls, 99)), "kl_max": float(kls.max()), "top1_agree_pct": float(t1.mean() * 100),
                              "greedy_prefix_total": sum(v["greedy_prefix"] for v in res["prompts"].values()),
                              "greedy_tokens_total": NGEN * len(prompts)}
            for tag, ks in (("short", ["code", "prose", "structured"]), ("8k", ["code_8k", "prose_8k", "structured_8k"])):
                kk = np.concatenate([np.load(OUT / mode / f"{k}.kl.npy") for k in ks]); tt = np.concatenate([np.load(OUT / mode / f"{k}.top1.npy") for k in ks])
                res["overall_" + tag] = {"kl_mean": float(kk.mean()), "kl_p95": float(np.percentile(kk, 95)), "kl_max": float(kk.max()), "top1_agree_pct": float(tt.mean() * 100)}
            print(mode, "OVERALL", json.dumps(res["overall"]), flush=True)
        summary[mode] = res
        (OUT / "kl_summary.json").write_text(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
