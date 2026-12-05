#!/usr/bin/env python3
"""Internal run exact greedy token-ID parity on DGX Spark #6 (GB10 sm_121a), bundled-DF2 pack 85d2c8607e.

Required (Tier-1 exact): B default (no drafter flag -> dflash2-nvfp4) == B --drafter dflash2-nvfp4 == B --spec 0.
Cross-binary: A --spec 0 == B --spec 0 and A --drafter dflash2-nvfp4 == B default. A default (BF16 block drafter) is recorded.
Each leg is one fresh `basalt --serve` (stdin wire) with --deterministic-parity under memguard.sh 2.5 GiB / 4 s / 1.0 GiB.
Rows per leg: 7 greedy solo rows (4 short x 512, three 8K x 256), a 4-slot BGEN round (256) and an 8-slot BGEN round (128).
Fails fast (exit 1) when the required B legs disagree; the A legs then do not run.
Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common253 import BINS, COMMON, FIXTURES, I, MEMGUARD, PACK  # noqa: E402

LEGS = {  # name: (side, extra flags)
    "B-default": ("B", []),
    "B-df2nvfp4": ("B", ["--drafter", "dflash2-nvfp4"]),
    "B-spec0": ("B", ["--spec", "0"]),
    "A-spec0": ("A", ["--spec", "0"]),
    "A-df2nvfp4": ("A", ["--drafter", "dflash2-nvfp4"]),
    "A-default": ("A", []),
}
REQUIRED = [("B-default", "B-df2nvfp4"), ("B-default", "B-spec0")]
CROSS = [("B-spec0", "A-spec0"), ("B-default", "A-df2nvfp4"), ("B-default", "A-default")]
SOLO = [("conv", 512), ("struct", 512), ("prose", 512), ("code", 512),
        ("8192-code", 256), ("8192-prose", 256), ("8192-structured", 256)]
BATCHES = [("bgen4", 256, ["conv", "struct", "prose", "code"]),
           ("bgen8", 128, ["conv", "struct", "prose", "code", "8192-code", "8192-prose", "8192-structured", "conv"])]


def fixture(name):
    p = FIXTURES / "bench" / f"{name}.ids"
    if not p.exists():
        p = FIXTURES / "extra" / f"{name}.ids"
    return ",".join(t for t in p.read_text().replace("\n", ",").replace(" ", ",").split(",") if t)


def run_leg(name, out_root):
    side, extra = LEGS[name]
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(BINS[side].resolve()), "--serve", "--model", PACK, *COMMON, "--deterministic-parity", *extra]
    (out / "cmd.json").write_text(json.dumps(cmd))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=(out / "engine.log").open("w"),
                            bufsize=1, text=True, start_new_session=True)
    gpid = out / "guard.pid"
    subprocess.run(["bash", MEMGUARD, "start", f"pid:{proc.pid}", "2.5", str(out / "guard.log"), str(gpid), "4", "1.0"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wire = (out / "wire.log").open("w", buffering=1)

    def line():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"{name}: engine exit {proc.poll()} (see {out / 'engine.log'})")
        wire.write(s)
        if s.startswith(("ERR", "BWAIT")):
            raise RuntimeError(f"{name}: {s.strip()}")
        return s.strip().split()

    def send(s):
        proc.stdin.write(s + "\n"); proc.stdin.flush()

    rows = {}
    t0 = time.time()
    try:
        while line()[:1] != ["READY"]:
            pass
        rows["_ready_s"] = round(time.time() - t0, 2)
        for fx, n in SOLO:
            send(f"GEN {n} temperature=0 seed=42 {fixture(fx)}")
            ids = []
            while True:
                t = line()
                if t[:1] == ["T"]:
                    ids += list(map(int, t[1:]))
                if t[:1] == ["DONE"]:
                    assert len(ids) == int(t[1]) and ids, t
                    rows[f"solo:{fx}"] = {"ids": ids, "done": t}
                    break
        for tag, n, fxs in BATCHES:
            for i, fx in enumerate(fxs):
                hold = " more=1" if i < len(fxs) - 1 else ""
                send(f"BGEN {i} {n} temperature=0 seed=42{hold} {fixture(fx)}")
            brows = {i: {"ids": []} for i in range(len(fxs))}
            first, finished = [], set()
            while len(finished) < len(fxs):
                t = line()
                if t[:1] == ["T"]:
                    first.extend(map(int, t[1:]))
                if t[:1] == ["BADM"]:
                    brows[int(t[1])]["ids"].extend(first); first = []
                if t[:1] == ["BT"]:
                    brows[int(t[1])]["ids"] += list(map(int, t[2:]))
                if t[:1] == ["BDONE"]:
                    k = int(t[1]); finished.add(k); brows[k]["done"] = t
                    assert len(brows[k]["ids"]) == int(t[2]) and int(t[2]) > 0, t
            for i, r in brows.items():
                rows[f"{tag}:{i}:{fxs[i]}"] = r
        rows["_wall_s"] = round(time.time() - t0, 2)
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
        subprocess.run(["bash", MEMGUARD, "stop", str(gpid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (out / "rows.json").write_text(json.dumps(rows))
    log = (out / "engine.log").read_text(errors="replace")
    rows["_drafter_lines"] = [ln.strip() for ln in log.splitlines() if "drafter" in ln.lower()][:6]
    return rows


def compare(results, a, b):
    keys = [k for k in results[a] if not k.startswith("_")]
    cmp = {}
    for k in keys:
        x, y = results[a][k]["ids"], results[b][k]["ids"]
        n = min(len(x), len(y))
        fd = next((i for i in range(n) if x[i] != y[i]), None if len(x) == len(y) else n)
        cmp[k] = {"equal": x == y, "len": len(x), "first_diff": fd}
        if fd is not None:
            cmp[k]["diff_window"] = {a: x[max(0, fd - 4):fd + 8], b: y[max(0, fd - 4):fd + 8]}
    return {"all_equal": all(c["equal"] for c in cmp.values()), "equal_rows": sum(c["equal"] for c in cmp.values()),
            "rows": len(cmp), "tokens": sum(c["len"] for c in cmp.values()),
            "equal_tokens": sum(c["len"] for c in cmp.values() if c["equal"]), "detail": cmp}


def flat(rows):
    return [t for k, v in rows.items() if not k.startswith("_") for t in v["ids"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(I / "out/parity"))
    a = ap.parse_args()
    out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
    results, meta = {}, {}

    def leg(n):
        rows = run_leg(n, out_root)
        meta[n] = {"ready_s": rows.pop("_ready_s", None), "wall_s": rows.pop("_wall_s", None),
                   "drafter_lines": rows.pop("_drafter_lines", [])}
        results[n] = rows
        print(f"[{time.strftime('%H:%M:%S')}] leg {n} done: {len(results[n])} rows, {meta[n]}", flush=True)

    summary = {"pairs": {}, "legs": meta}
    for n in ("B-default", "B-df2nvfp4", "B-spec0"):
        leg(n)
    for x, y in REQUIRED:
        summary["pairs"][f"{x} vs {y}"] = compare(results, x, y)
    # fast_gate.py inputs: output = default-flag leg, reference = explicit leg
    (out_root / "gate_spec0.json").write_text(json.dumps({"token_ids": flat(results["B-default"]),
                                                          "reference_token_ids": flat(results["B-spec0"])}))
    (out_root / "gate_spec8.json").write_text(json.dumps({"token_ids": flat(results["B-default"]),
                                                          "reference_token_ids": flat(results["B-df2nvfp4"])}))
    req_ok = all(summary["pairs"][f"{x} vs {y}"]["all_equal"] for x, y in REQUIRED)
    if req_ok:
        for n in ("A-spec0", "A-df2nvfp4", "A-default"):
            leg(n)
        for x, y in CROSS:
            summary["pairs"][f"{x} vs {y}"] = compare(results, x, y)
    summary["required_pass"] = req_ok
    summary["digests"] = {n: hashlib.sha256(",".join(map(str, flat(r))).encode()).hexdigest()[:16] for n, r in results.items()}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({p: (s["equal_rows"], s["rows"], s["equal_tokens"], s["tokens"]) for p, s in summary["pairs"].items()}))
    sys.exit(0 if req_ok else 1)


if __name__ == "__main__":
    main()
