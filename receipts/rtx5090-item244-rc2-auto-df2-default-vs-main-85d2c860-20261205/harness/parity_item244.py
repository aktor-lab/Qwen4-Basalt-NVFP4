"""Item #244 greedy token-ID parity on the bundled-DFlash2 pack 85d2c8607e.

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

The new default (no --drafter: the build selects dflash2-nvfp4 itself) must be bit-exact against the same
build with an explicit --drafter dflash2-nvfp4 and with --spec 0.  Each leg is one fresh `basalt --serve`
(stdin wire) in the ubuntu:26.04 container (glibc 2.43) used for Item #234; rows and fixtures as in
Item #234's parity_item234.py: 7 greedy solo rows plus one 4-slot BGEN round, 3,840 tokens a leg.
"""
import argparse, hashlib, json, subprocess, time
from pathlib import Path

W = Path.home() / "qwen4-work/item244-auto-df2"
W234 = Path.home() / "qwen4-work/item234-community1"
DOCKER = ["docker", "run", "--rm", "-i", "--device", "nvidia.com/gpu=all", "--network", "host",
          "-v", "/usr/local/cuda-13/targets/x86_64-linux/lib:/cudalib:ro", "-e", "LD_LIBRARY_PATH=/cudalib",
          "-v", f"{W}:/w", "-v", f"{W234}:/w234:ro", "-w", "/w", "ubuntu:26.04"]
PACK = "/w234/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt"
BASE = ["--serve", "--kv", "int8", "--max-context", "8704", "--prompt-cache", "0", "--max-running", "4",
        "--eos-ids", "2147483647"]
ENG = "bins/auto-df2-d3ddafb4/bin/basalt"
LEGS = {
    "new-default": [],
    "new-df2nvfp4": ["--drafter", "dflash2-nvfp4"],
    "new-spec0": ["--spec", "0"],
}
SOLO = [("conv", 512), ("struct", 512), ("prose", 512), ("code", 512),
        ("8192-code", 256), ("8192-prose", 256), ("8192-structured", 256)]
BATCH = ["conv", "struct", "prose", "code"]


def fixture(name):
    p = W234 / "fixtures/bench" / f"{name}.ids"
    if not p.exists():
        p = W234 / "fixtures/extra" / f"{name}.ids"
    return ",".join(p.read_text().replace("\n", ",").replace(" ", ",").split(",")).strip(",").replace(",,", ",")


def run_leg(name, out_root):
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = DOCKER + [ENG, "--model", PACK] + BASE + LEGS[name]
    (out / "cmd.json").write_text(json.dumps(cmd))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=(out / "engine.log").open("w"), bufsize=1, text=True)
    wire = (out / "wire.log").open("w", buffering=1)

    def line():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"{name}: engine exit {proc.poll()}")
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
        rows["_ready_s"] = time.time() - t0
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
        for i, fx in enumerate(BATCH):
            hold = " more=1" if i < len(BATCH) - 1 else ""
            send(f"BGEN {i} 256 temperature=0 seed=42{hold} {fixture(fx)}")
        brows = {fx: {"ids": []} for fx in BATCH}
        first, finished = [], set()
        while len(finished) < len(BATCH):
            t = line()
            if t[:1] == ["T"]:
                first.extend(map(int, t[1:]))
            if t[:1] == ["BADM"]:
                brows[BATCH[int(t[1])]]["ids"].extend(first); first = []
            if t[:1] == ["BT"]:
                brows[BATCH[int(t[1])]]["ids"] += list(map(int, t[2:]))
            if t[:1] == ["BDONE"]:
                k = int(t[1]); finished.add(k); brows[BATCH[k]]["done"] = t
                assert len(brows[BATCH[k]]["ids"]) == int(t[2]) and int(t[2]) > 0, t
        for fx, r in brows.items():
            rows[f"batch:{fx}"] = r
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait()
    (out / "rows.json").write_text(json.dumps(rows))
    return rows


def digest(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for leg in LEGS:
        rows = run_leg(leg, out_root)
        results[leg] = {k: v for k, v in rows.items() if not k.startswith("_")}
        print(f"[{time.strftime('%H:%M:%S')}] parity leg {leg} done ({len(results[leg])} rows)", flush=True)
    keys = list(results["new-default"])
    cand = [t for k in keys for t in results["new-default"][k]["ids"]]
    # fast_gate.py inputs: output = the default-flag leg, reference = the explicit leg
    (out_root / "gate_spec0.json").write_text(json.dumps(
        {"token_ids": cand, "reference_token_ids": [t for k in keys for t in results["new-spec0"][k]["ids"]]}))
    (out_root / "gate_spec8.json").write_text(json.dumps(
        {"token_ids": cand, "reference_token_ids": [t for k in keys for t in results["new-df2nvfp4"][k]["ids"]]}))
    summary = {"candidate": "new-default", "pairs": {}, "digests": {}}
    for ref in ("new-df2nvfp4", "new-spec0"):
        cmp = {}
        for k in keys:
            a_ids, b_ids = results[ref][k]["ids"], results["new-default"][k]["ids"]
            n = min(len(a_ids), len(b_ids))
            fd = next((i for i in range(n) if a_ids[i] != b_ids[i]), None)
            cmp[k] = {"equal": a_ids == b_ids, "len": len(b_ids), "first_diff": fd}
        summary["pairs"][f"new-default vs {ref}"] = {
            "all_equal": all(c["equal"] for c in cmp.values()), "equal_rows": sum(c["equal"] for c in cmp.values()),
            "rows": len(cmp), "tokens": sum(c["len"] for c in cmp.values()), "detail": cmp}
    for leg, rows in results.items():
        summary["digests"][leg] = {k: digest(rows[k]["ids"]) for k in keys}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({p: (s["equal_rows"], s["rows"], s["tokens"]) for p, s in summary["pairs"].items()}))


if __name__ == "__main__":
    main()
