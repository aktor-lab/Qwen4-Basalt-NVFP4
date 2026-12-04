#!/usr/bin/env python3
"""Item #42 Step 2: Full-vocab teacher-forced KLD, top-1, and PPL sanity on official #1263 pack.
Evaluates:
  1) official #1263 pack (cafda9ea, --kv fp16) — reference stream, NLL/PPL, finiteness, greedy=TF argmax
  2) official #1263 pack (cafda9ea, --kv int8) vs official fp16 — KV int8 KLD/top-1/PPL ratio
  3) pre-#1263 pack (cafda9ea, --kv fp16) vs official fp16 — pack-to-pack KLD/top-1/PPL ratio
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import json, math, os, pathlib, subprocess as sp, time
import numpy as np

BIN = "/scratch/cas/6d05daaaea2678cffb1ac85007129c6f8f1bea103e5b27f7b0c736b3b17a47ff/basalt"
MODEL_OFFICIAL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
MODEL_PRE1263 = "/scratch/models/Qwen4-35B-A3B-NVFP4.basalt"
PROFILE = "/scratch/work/basalt-1263-pr1296/repo/data/profiles/qwen4exp-40x256.prof"
FIX = pathlib.Path("/scratch/work/lane1-pro6000/fixtures")
OUT = pathlib.Path("/scratch/work/item42-official1263-pack/kld")
OUT.mkdir(parents=True, exist_ok=True)

NGEN = 256
PROMPTS = [
    ("code", "code"),
    ("prose", "prose"),
    ("structured", "struct"),
    ("code_8k", "8192-code"),
    ("prose_8k", "8192-prose"),
    ("structured_8k", "8192-structured"),
]
ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")

def wait_idle():
    for _ in range(120):
        if not sp.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True, env=ENV).strip():
            return
        time.sleep(0.5)
    raise RuntimeError("GPU 0 busy")

class Eng:
    def __init__(self, tag, model, kv):
        d = OUT / tag
        d.mkdir(exist_ok=True)
        self.rows = d / "rows.bin"
        if self.rows.exists():
            self.rows.unlink()
        cmd = [
            BIN, "--serve", "--model", model, "--spec", "0", "--max-context", "9216",
            "--kv", kv, "--ple-io", "direct", "--expert-cache", "10240",
            "--expert-profile", PROFILE, "--resident-experts",
            "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
            "--prompt-cache", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
            "--pool-workers", "4", "--prefill-cpu-share", "0",
            "--checkpoint-pool-mib", "0", "--eos-ids", "2147483647",
            "--ppl-out", str(self.rows),
        ]
        (d / "cmd.json").write_text(json.dumps(cmd, indent=2))
        wait_idle()
        self.p = sp.Popen(cmd, stdin=sp.PIPE, stdout=sp.PIPE, stderr=(d / "engine.log").open("w"), text=True, bufsize=1, env=ENV)
        self.wire = (d / "wire.log").open("w", buffering=1)
        while self.line()[:1] != ["READY"]:
            pass
        self.off = 0

    def line(self):
        s = self.p.stdout.readline()
        if not s:
            raise RuntimeError(f"engine exit {self.p.poll()}")
        self.wire.write(s[:400] + ("\n" if len(s) > 400 else ""))
        if s.startswith("ERR"):
            raise RuntimeError(s)
        return s.split()

    def gen(self, ids, n, keys="temperature=0"):
        str_ids = ",".join(map(str, ids))
        self.p.stdin.write(f"GEN {n} {keys} {str_ids}\n")
        self.p.stdin.flush()
        out = []
        while True:
            t = self.line()
            if t[:1] == ["T"]:
                out += list(map(int, t[1:]))
            if t[:1] == ["DONE"]:
                return out, t

    def score(self, ids, first, nv):
        self.gen(ids, 1, f"score={first} score_top=0 ppl_t=16")
        sz = self.rows.stat().st_size
        with self.rows.open("rb") as f:
            f.seek(self.off)
            buf = f.read(sz - self.off)
        self.off = sz
        rec = 12 + 4 * nv
        assert len(buf) % rec == 0, (len(buf), rec)
        n = len(buf) // rec
        a = np.frombuffer(buf, dtype=np.uint8).reshape(n, rec)
        pos = a[:, :8].copy().view(np.int64)[:, 0]
        tgt = a[:, 8:12].copy().view(np.int32)[:, 0]
        lp = a[:, 12:].copy().view(np.float32)
        return pos, tgt, lp

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(30)
        except sp.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.wire.close()
        wait_idle()

def main():
    prompts = {k: list(map(int, (FIX / f"{f}.ids").read_text().strip().split(","))) for k, f in PROMPTS}
    modes = [
        ("official_fp16", MODEL_OFFICIAL, "fp16"),
        ("official_int8", MODEL_OFFICIAL, "int8"),
        ("pre1263_fp16", MODEL_PRE1263, "fp16"),
    ]
    ref = {}
    ref_lp = {}
    summary = {}
    nv = None

    for tag, model, kv in modes:
        t0 = time.time()
        print(f"=== KLD mode: {tag} (kv={kv}) ===", flush=True)
        e = Eng(tag, model, kv)
        res = {"kv": kv, "model": model, "prompts": {}}
        try:
            gens = {}
            for k in prompts:
                g, done = e.gen(prompts[k], NGEN)
                assert len(g) == NGEN, (k, len(g), done)
                gens[k] = g
            if tag == "official_fp16":
                ref = {k: {"prompt_len": len(prompts[k]), "cont": gens[k]} for k in prompts}
                (OUT / "ref_streams.json").write_text(json.dumps(ref))
            (OUT / tag / "greedy.json").write_text(json.dumps(gens))

            all_kls = []
            all_top1 = []
            all_nll_ref = []
            all_nll_cand = []
            for k in prompts:
                pl, cont = ref[k]["prompt_len"], ref[k]["cont"]
                stream = prompts[k] + cont
                if nv is None:
                    e.gen(stream[:pl + 2], 1, f"score={pl - 1} score_top=0 ppl_t=16")
                    sz = e.rows.stat().st_size
                    nv = ((sz - e.off) // 2 - 12) // 4
                    e.off = sz
                    print(f"  detected vocab size nv={nv}", flush=True)
                pos, tgt, lp = e.score(stream, pl - 1, nv)
                assert len(pos) == len(cont), (k, len(pos), len(cont))
                assert (tgt == np.array(cont)).all()
                finite = bool(np.isfinite(lp).all())
                nll = float(-lp[np.arange(len(tgt)), tgt].mean())
                ppl = float(math.exp(nll))
                tf_match = float((lp.argmax(1) == tgt).mean())
                if tag == "official_fp16":
                    ref_lp[k] = lp
                    res["prompts"][k] = {
                        "rows": int(len(pos)),
                        "finite": finite,
                        "nll_mean": nll,
                        "ppl": ppl,
                        "greedy_matches_tf_argmax": tf_match,
                    }
                    all_nll_ref.append(nll)
                else:
                    r = ref_lp[k]
                    pr = np.exp(r)
                    kl_tok = np.sum(pr * (r - lp), axis=1)
                    kl_mean = float(kl_tok.mean())
                    kl_p95 = float(np.percentile(kl_tok, 95))
                    kl_max = float(kl_tok.max())
                    top1 = float((r.argmax(1) == lp.argmax(1)).mean())
                    nll_r = float(-r[np.arange(len(tgt)), tgt].mean())
                    ppl_ratio = float(math.exp(nll - nll_r))
                    # greedy exact prefix match vs official_fp16
                    g_ref = ref[k]["cont"]
                    g_cand = gens[k]
                    fd = next((i for i in range(len(g_ref)) if g_ref[i] != g_cand[i]), len(g_ref))
                    res["prompts"][k] = {
                        "rows": int(len(pos)),
                        "finite": finite,
                        "kl_mean": kl_mean,
                        "kl_p95": kl_p95,
                        "kl_max": kl_max,
                        "top1_agree": top1,
                        "nll_mean": nll,
                        "ppl": ppl,
                        "ppl_ratio_vs_official_fp16": ppl_ratio,
                        "greedy_prefix_match": fd,
                        "greedy_total": len(g_ref),
                    }
                    all_kls.append(kl_tok)
                    all_top1.append(r.argmax(1) == lp.argmax(1))
                    all_nll_ref.append(nll_r)
                    all_nll_cand.append(nll)
            if tag == "official_fp16":
                mean_nll = float(np.mean(all_nll_ref))
                res["aggregate"] = {
                    "all_finite": all(v["finite"] for v in res["prompts"].values()),
                    "nll_mean": mean_nll,
                    "ppl": float(math.exp(mean_nll)),
                    "min_tf_argmax_match": min(v["greedy_matches_tf_argmax"] for v in res["prompts"].values()),
                }
            else:
                kls_cat = np.concatenate(all_kls)
                t1_cat = np.concatenate(all_top1)
                mean_nll_r = float(np.mean(all_nll_ref))
                mean_nll_c = float(np.mean(all_nll_cand))
                res["aggregate"] = {
                    "tokens": int(len(kls_cat)),
                    "all_finite": all(v["finite"] for v in res["prompts"].values()),
                    "kl_mean": float(kls_cat.mean()),
                    "kl_stderr": float(kls_cat.std(ddof=1) / math.sqrt(len(kls_cat))),
                    "kl_p95": float(np.percentile(kls_cat, 95)),
                    "kl_max": float(kls_cat.max()),
                    "top1_agree": float(t1_cat.mean()),
                    "ppl_ratio_vs_official_fp16": float(math.exp(mean_nll_c - mean_nll_r)),
                }
            res["elapsed_s"] = round(time.time() - t0, 1)
            summary[tag] = res
            print(f"  [{tag}] agg={json.dumps(res["aggregate"])}", flush=True)
        finally:
            e.close()
            if e.rows.exists():
                e.rows.unlink()

    (OUT / "kld_summary.json").write_text(json.dumps(summary, indent=2))
    print("KLD SANITY COMPLETE", flush=True)

if __name__ == "__main__":
    main()
