"""Item #234 greedy token-ID parity: pinned 4c3f4dbf3b + external DFlash2 vs bundled 85d2c860 pack.

Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai), equal collaborators.

Each leg is one fresh `basalt --serve` engine (stdin wire protocol) inside the same ubuntu:26.04
container used for the speed legs. Greedy (temperature=0) solo GEN on the community decode fixtures
plus 8K-deep fixtures, then one 4-slot BGEN batch round. Token IDs are compared across legs.
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path

W = Path.home() / "qwen4-work/item234-community1"
DOCKER = ["docker", "run", "--rm", "-i", "--device", "nvidia.com/gpu=all", "--network", "host",
          "-v", "/usr/local/cuda-13/targets/x86_64-linux/lib:/cudalib:ro", "-e", "LD_LIBRARY_PATH=/cudalib",
          "-v", f"{W}:/w", "-v", f"{Path.home()}/models:/models:ro", "-w", "/w", "ubuntu:26.04"]
PACK = {"bundled": "/w/packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt",
        "pinned": "/w/packs/4c3f4dbf3b/Qwen4-35B-A3B-NVFP4.basalt"}
EXT_DF2 = "/models/RadixArk--Qwen4-35B-A3B-Dflash2"
BASE = ["--serve", "--kv", "int8", "--max-context", "8704", "--prompt-cache", "0", "--max-running", "4",
        "--eos-ids", "2147483647"]
LEGS = {
    # name: (engine, pack, extra args)
    "rc2-pinned-spec0": ("rc2-6278d542", "pinned", ["--spec", "0"]),
    "rc2-pinned-extdf2": ("rc2-6278d542", "pinned", ["--dflash2", EXT_DF2]),
    "rc2-bundled-default": ("rc2-6278d542", "bundled", []),
    "rc2-bundled-df2nvfp4": ("rc2-6278d542", "bundled", ["--drafter", "dflash2-nvfp4"]),
    "main-bundled-default": ("main-9de6226b", "bundled", []),
    "main-bundled-spec0": ("main-9de6226b", "bundled", ["--spec", "0"]),
    "main-pinned-spec0": ("main-9de6226b", "pinned", ["--spec", "0"]),
}
SOLO = [("conv", 512), ("struct", 512), ("prose", 512), ("code", 512),
        ("8192-code", 256), ("8192-prose", 256), ("8192-structured", 256)]
BATCH = ["conv", "struct", "prose", "code"]


def fixture(name):
    p = W / "fixtures/bench" / f"{name}.ids"
    if not p.exists():
        p = W / "fixtures/extra" / f"{name}.ids"
    return ",".join(p.read_text().replace("\n", ",").replace(" ", ",").split(",")).strip(",").replace(",,", ",")


def run_leg(name, out_root):
    eng, pack, extra = LEGS[name]
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    cmd = DOCKER + [f"bins/{eng}/bin/basalt", "--model", PACK[pack]] + BASE + extra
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
    ap.add_argument("--legs", default=",".join(LEGS))
    a = ap.parse_args()
    out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
    results = {}
    for leg in a.legs.split(","):
        rows = run_leg(leg, out_root)
        results[leg] = {k: v for k, v in rows.items() if not k.startswith("_")}
        print(f"[{time.strftime('%H:%M:%S')}] parity leg {leg} done ({len(results[leg])} rows)", flush=True)
    ref = "rc2-pinned-spec0"
    keys = list(results[ref])
    summary = {"reference": ref, "legs": {}, "digests": {}}
    for leg, rows in results.items():
        cmp = {}
        for k in keys:
            a_ids, b_ids = results[ref][k]["ids"], rows[k]["ids"]
            n = min(len(a_ids), len(b_ids))
            fd = next((i for i in range(n) if a_ids[i] != b_ids[i]), None)
            cmp[k] = {"equal": a_ids == b_ids, "len": len(b_ids), "first_diff": fd}
        summary["legs"][leg] = {"all_equal": all(c["equal"] for c in cmp.values()),
                                "equal_rows": sum(c["equal"] for c in cmp.values()), "rows": len(cmp),
                                "tokens": sum(c["len"] for c in cmp.values()), "detail": cmp}
        summary["digests"][leg] = {k: digest(rows[k]["ids"]) for k in keys}
    pair = ("rc2-pinned-extdf2", "rc2-bundled-default")
    if all(p in results for p in pair):
        summary["required_pair"] = {"pair": pair, "exact": all(results[pair[0]][k]["ids"] == results[pair[1]][k]["ids"] for k in keys)}
    (out_root / "parity_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({l: (s["equal_rows"], s["rows"], s["tokens"]) for l, s in summary["legs"].items()}))
    print("required_pair", summary.get("required_pair"))


if __name__ == "__main__":
    main()
