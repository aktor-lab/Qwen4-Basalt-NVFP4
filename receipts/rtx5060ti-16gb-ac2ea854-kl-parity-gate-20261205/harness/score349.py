#!/usr/bin/env python3
"""Internal run part (a): score the shipped Basalt NVFP4 pack 85d2c8607e on RTX 5060 Ti box (RTX 5060 Ti 16 GB, GPU 0 only) with
expert profile 2a49b086 (pinned) or ac2ea854 (candidate) against the Showdown #1 direct BF16 reference, using the
Internal run sparse copy (bf16-ref-sparse-top1024.tar, sha f1fd77ef: top-1024 ref ids + target per row, tail lumped).

Engine path = Showdown #1 / internal run NVFP4 path (harness/score_pack.py Eng + parse_rows, unchanged protocol):
raw `basalt --serve`, --spec 0, --kv fp16, EOS disabled, one `GEN 1 score=<first row> score_top=0 ppl_t=16` per
conversation -> whole-vocab f32 log-prob rows via --ppl-out; the row file is restarted past 8 GiB, as in score_pack.py.
Only change vs score_pack.py: the 16 GB card cannot hold all 10,240 experts, so the expert residency is the shipped
16 GB tier's (--expert-cache 6300 --mmap-experts, default resident mode: cache misses run on the CPU; profile decides
which experts are in VRAM), engine 6278d542 (CAS 5ff94f81) in the internal run sandbox (docker, GPU 0 only).
Score = internal run score_fitq.py sparse formula: KLD = sum_kept p (log p - log q) + P_tail log(P_tail / Q_tail),
Q_tail = 1 - sum_kept q; top-1 = full-row argmax of the pack vs reference argmax; nll_pack = -log q(target).
Writes OUT/<tag>/per_row.npz with the score_pack.py keys, so Showdown #1 harness/compare.py reads it unchanged.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
import argparse, json, os, shutil, subprocess as sp, threading, time
from pathlib import Path

import numpy as np

ROOT = Path("<work>/qwen4-bench/run")
SPARSE = ROOT / "bf16-ref-sparse"
WL = ["prose", "code", "conv", "structured"]
NV = 248320
PROFILES = {"A": "/work/prof/2a49b086.prof", "B": "/work/prof/ac2ea854.prof"}
GLIBC = "<work>/qwen4-bench/run/glibc244"
MOUNTS = {"/data": "<work>/runs/basalt5090", "/pack": "<work>/runs/basalt-bundled-85d2c8607e",
          "/cas": "<work>/qwen4-bench/run/cas/base"}
FLOOR = 16_000_000_000


class Eng:
    def __init__(self, tag, prof, max_ctx, slots, kv, d):
        self.d = d; self.tag = tag
        self.rows = d / "rows.bin"
        if self.rows.exists():
            self.rows.unlink()
        self.name = f"brain0-score-{tag}"
        sp.run(["docker", "rm", "-f", self.name], stdout=sp.DEVNULL, stderr=sp.DEVNULL)
        eng = ["/cas/basalt", "--serve", "--gpu", "0", "--model", "/pack/Qwen4-35B-A3B-NVFP4.basalt", "--spec", "0",
               "--max-context", str(max_ctx), "--kv", kv, "--ple-io", "direct", "--mmap-experts", "--expert-cache", str(slots),
               "--expert-profile", PROFILES[prof], "--kv-resident", "0", "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
               "--prompt-cache", "0", "--suffix-draft", "0", "--ram-reserve-mib", "6144", "--vram-reserve-mib", "1024",
               "--pool-workers", "8", "--prefill-cpu-share", "0", "--checkpoint-pool-mib", "0",
               "--eos-ids", "2147483647", "--ppl-out", f"/work/q/{tag}/rows.bin", "--exp", "a3b_down_stream_min=65"]
        dk = ["docker", "run", "-i", "--name", self.name, "--rm", "--pull=never", "--read-only", "--network=none",
              "--device", "nvidia.com/gpu=0", "-e", "CUDA_VISIBLE_DEVICES=0", "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
              "--tmpfs", "/tmp:size=256m", "--shm-size=128m", "--memory=15g", "--memory-swap=15g", "--log-driver=none",
              "-e", "TMPDIR=/work/tmp", "-e", "HOME=/work", "-e", "XDG_CACHE_HOME=/work/cache", "-e", "CUDA_CACHE_PATH=/work/cache/cuda",
              "-e", "LD_LIBRARY_PATH=/data/lib"]
        for f in ("ld-linux-x86-64.so.2", "libc.so.6", "libm.so.6"):
            dk += ["-v", f"{GLIBC}/{f}:/usr/lib/x86_64-linux-gnu/{f}:ro"]
        for k, v in MOUNTS.items():
            dk += ["-v", f"{v}:{k}:ro"]
        dk += ["-v", f"{ROOT}:/work", "-w", "/work", "python:3.12-slim", "sh", "-ec",
               'ulimit -c 0; test -c /dev/nvidia0 && test ! -e /dev/nvidia1; exec "$@"', "sh"] + eng
        (d / "cmd_score.json").write_text(json.dumps(eng))
        (d / "docker_score.json").write_text(json.dumps(dk))
        self.log = (d / "engine_score.log").open("a")
        self.p = sp.Popen(dk, stdin=sp.PIPE, stdout=sp.PIPE, stderr=self.log, text=True, bufsize=1)
        while self.line()[:1] != ["READY"]:
            pass
        self.off = 0

    def line(self):
        s = self.p.stdout.readline()
        if not s:
            raise RuntimeError(f"engine exit {self.p.poll()}")
        if s.startswith("ERR"):
            raise RuntimeError(s)
        return s.split()

    def gen(self, ids, n, keys):
        self.p.stdin.write(f"GEN {n} {keys} {','.join(map(str, ids))}\n"); self.p.stdin.flush()
        while True:
            t = self.line()
            if t[:1] == ["DONE"]:
                return t

    def score(self, ids, first):
        self.gen(ids, 1, f"score={first} score_top=0 ppl_t=16")
        sz = self.rows.stat().st_size
        with self.rows.open("rb") as f:
            f.seek(self.off); buf = f.read(sz - self.off)
        self.off = sz
        return buf

    def close(self):
        try:
            self.p.stdin.write("QUIT\n"); self.p.stdin.flush(); self.p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.p.wait(90)
        except sp.TimeoutExpired:
            sp.run(["docker", "stop", "-t", "2", self.name]); self.p.wait()


def parse_rows(buf, nv):  # score_pack.py, unchanged
    rec = 12 + 4 * nv
    assert len(buf) % rec == 0, (len(buf), rec)
    n = len(buf) // rec
    a = np.frombuffer(buf, dtype=np.uint8).reshape(n, rec)
    pos = a[:, :8].copy().view(np.int64)[:, 0]
    tgt = a[:, 8:12].copy().view(np.int32)[:, 0]
    lp = a[:, 12:].copy().view(np.float32)
    return pos, tgt, lp


def guard(stop, name_fn, logf):
    """root-disk floor and GPU 0 VRAM floor, once a second (GPU 1 is never queried)"""
    with open(logf, "a") as g:
        while not stop.is_set():
            free = shutil.disk_usage("/").free
            row = sp.run(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.free,memory.used,utilization.gpu,power.draw,clocks.sm,power.limit,pstate",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
            g.write(f"{time.time():.1f} root_free={free} {row}\n"); g.flush()
            try:
                vfree = int(row.split(",")[1])
            except Exception:  # noqa: BLE001
                vfree = 99999
            if free < FLOOR or vfree < 512:
                g.write(f"GUARD STOP root_free={free} row={row}\n"); g.flush()
                sp.run(["docker", "stop", "-t", "2", name_fn()])
                return
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, choices=["A", "B"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--slots", default="6300")
    ap.add_argument("--kv", default="fp16")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = ROOT / "q" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    assert shutil.disk_usage("/").free >= FLOOR
    convs = [json.loads(l) for l in (SPARSE / "corpus.jsonl").read_text().splitlines()]
    if a.limit:
        convs = convs[:a.limit]
    max_ctx = int(np.ceil((max(len(c["ids"]) for c in convs) + 64) / 256) * 256)
    t0 = time.time()
    stop = threading.Event()
    holder = {}
    e = Eng(a.tag, a.profile, max_ctx, a.slots, a.kv, out); holder["e"] = e
    gt = threading.Thread(target=guard, args=(stop, lambda: holder["e"].name, out / "guard.log"), daemon=True); gt.start()
    res = {k: [] for k in ("cid", "wl", "pos", "kld", "top1", "nll_pack", "nll_ref", "ptop_ref", "ptop_pack_at_reftop", "tail_ref", "tail_pack")}
    restarts = 0
    try:
        for k, c in enumerate(convs):
            sp_ = dict(np.load(SPARSE / "rows" / f"{c['cid']}.npz"))
            rpos = sp_["pos"].astype(np.int64)
            first = int(rpos.min())
            buf = e.score(c["ids"], first)
            pos, tgt, lp = parse_rows(buf, NV)
            idx = {int(p): i for i, p in enumerate(pos)}
            sel = np.array([idx[int(p)] for p in rpos])
            assert (tgt[sel] == sp_["tgt"]).all(), f"{c['cid']}: target ids differ"
            lt = lp[sel]
            am = lt.argmax(1)
            loop = []
            if k == 0:  # reference loop (internal run score_fitq.py sparse formula, row by row) for the first conversation
                for r in range(len(rpos)):
                    a0, a1 = sp_["ptr"][r], sp_["ptr"][r + 1]
                    ids_r = sp_["ids"][a0:a1]
                    lr = sp_["lp"][a0:a1].astype(np.float64); lq = lt[r, ids_r].astype(np.float64)
                    pr = np.exp(lr); Pt = float(sp_["tail"][r]); Qt = max(1.0 - float(np.exp(lq).sum()), 1e-30)
                    loop.append(float((pr * (lr - lq)).sum()) + (Pt * np.log(Pt / Qt) if Pt > 0 else 0.0))
            # same formula, vectorised over the conversation's rows (padded to the longest kept-id list, masked)
            ptr = sp_["ptr"]; lens = np.diff(ptr); K = int(lens.max()); col = np.arange(K)
            mask = col[None, :] < lens[:, None]
            flat = np.where(mask, ptr[:-1, None] + col[None, :], ptr[:-1, None])
            I = sp_["ids"][flat]; LR = sp_["lp"][flat].astype(np.float64)
            LQ = np.take_along_axis(lt, I.astype(np.int64), 1).astype(np.float64)
            PR = np.where(mask, np.exp(LR), 0.0)
            Pt = sp_["tail"].astype(np.float64)
            Qt = np.maximum(1.0 - np.where(mask, np.exp(LQ), 0.0).sum(1), 1e-30)
            tail_term = np.where(Pt > 0, Pt * np.log(np.where(Pt > 0, Pt, 1.0) / Qt), 0.0)
            kl = (PR * (LR - LQ)).sum(1) + tail_term
            if loop:
                dmax = float(np.abs(np.array(loop) - kl).max()); print(f"VECTOR_CHECK {c['cid']} max|loop-vec|={dmax:.3e}", flush=True)
                assert dmax < 1e-9, dmax
            ar = np.arange(len(rpos)); tg = sp_["tgt"].astype(np.int64)
            res["kld"] += kl.tolist(); res["top1"] += (am == sp_["argmax_ref"]).tolist()
            res["nll_pack"] += (-lt[ar, tg].astype(np.float64)).tolist(); res["nll_ref"] += sp_["nll_ref"].astype(np.float64).tolist()
            res["ptop_ref"] += sp_["ptop_ref"].astype(np.float64).tolist(); res["ptop_pack_at_reftop"] += np.exp(LQ[:, 0]).tolist()
            res["tail_ref"] += Pt.tolist(); res["tail_pack"] += Qt.tolist()
            n = len(rpos)
            res["cid"] += [c["cid"]] * n; res["wl"] += [WL.index(c["workload"])] * n; res["pos"].append(rpos)
            if k % 8 == 0 or k == len(convs) - 1:
                kk = np.array(res["kld"]); tt = np.array(res["top1"])
                print(f"SCORE {a.tag} {k+1}/{len(convs)} {c['cid']} rows={len(kk)} kld_so_far={kk.mean():.4f} top1={tt.mean():.4f} {time.time()-t0:.0f}s", flush=True)
            if e.rows.stat().st_size > (8 << 30):  # score_pack.py: keep the scratch file bounded, restart the row file
                e.close(); e = Eng(a.tag, a.profile, max_ctx, a.slots, a.kv, out); holder["e"] = e; restarts += 1
    finally:
        e.close(); stop.set()
        if e.rows.exists():
            e.rows.unlink()
    np.savez_compressed(out / "per_row.npz", cid=np.array(res["cid"]), wl=np.array(res["wl"], dtype=np.int8), pos=np.concatenate(res["pos"]),
                        **{k: np.array(res[k], dtype=bool if k == "top1" else np.float64) for k in
                           ("kld", "top1", "nll_pack", "nll_ref", "ptop_ref", "ptop_pack_at_reftop", "tail_ref", "tail_pack")})
    kl = np.array(res["kld"])
    log = (out / "engine_score.log").read_text(errors="replace")
    info = {"tag": a.tag, "profile": a.profile, "profile_path": PROFILES[a.profile], "rows": int(len(kl)), "kld_mean": float(kl.mean()),
            "top1": float(np.mean(res["top1"])), "wall_s": round(time.time() - t0, 1), "max_context": max_ctx, "slots": int(a.slots),
            "kv": a.kv, "engine_restarts": restarts, "binary_sha256": "5ff94f81129f430f66fc1c5dcabb586f1bf0ceb068ec767ceeec31ecc8c74221",
            "pack_sha256": "40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9",
            "crash": [w for w in ("SIGSEGV", "illegal memory", "out of memory", "CUDA_ERROR", "Aborted", "core dumped") if w in log],
            "scorer": "basalt --serve score= full-vocab rows (score_pack.py protocol) vs sparse ref top-1024 + target, tail lumped (score_fitq.py sparse formula)"}
    (out / "score_summary.json").write_text(json.dumps(info, indent=1) + "\n")
    print("SCORE_DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
