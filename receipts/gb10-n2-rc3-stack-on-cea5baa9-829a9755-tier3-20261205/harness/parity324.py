#!/usr/bin/env python3
"""Internal run exact greedy token-ID parity on DGX Spark #6 (GB10 sm_121a), bundled-DF2 pack 85d2c8607e:
RC3 GB10 stack rebased on public cea5baa9 (829a9755 = cea5baa9 + 23f161be delta + 736b4dec df2_c4_cap=16 delta) vs public
cea5baa9, per mode (spec0 Plain / spec8 bundled DF2 / df2rel = --spec 8 --dflash2 <RadixArk BF16 drafter> release contract /
df2nvfp4 = --drafter dflash2-nvfp4 / default = no drafter or --spec flag: the 801d80df auto-DF2 one-card default path).
Adapted from internal run parity289.py.
CallitaCrushes/blackwell-builder-lab (MIT) credited for q80p_center_seed + batch_vhead_screen. Runs all 19 rows (7 solo + bgen4 + bgen8 = 4864 tokens) under memguard.sh 2.5 GiB / 4 s / 1.0 GiB.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai).
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

I253 = Path.home() / "qwen4-work/run"
PACK = str(I253 / "packs/85d2c8607e/Qwen4-35B-A3B-NVFP4.basalt")
PROFILE = str(I253 / "src/data/profiles/qwen4exp-40x256.prof")
FIXTURES = I253 / "fixtures"
MEMGUARD = str(Path.home() / ".local/bin/memguard.sh")
DF2DIR = str(Path.home() / "qwen4-fitq/models/RadixArk--Qwen4-35B-A3B-Dflash2")
EXP = "a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8"

SOLO = [("conv", 512), ("struct", 512), ("prose", 512), ("code", 512),
        ("8192-code", 256), ("8192-prose", 256), ("8192-structured", 256)]
BATCHES = [("bgen4", 256, ["conv", "struct", "prose", "code"]),
           ("bgen8", 128, ["conv", "struct", "prose", "code", "8192-code", "8192-prose", "8192-structured", "conv"])]
ROW_ORDER = [f"solo:{fx}" for fx, _ in SOLO] + [
    f"{tag}:{i}:{fx}" for tag, _, fxs in BATCHES for i, fx in enumerate(fxs)
]


def fixture(name: str) -> str:
    p = FIXTURES / "bench" / f"{name}.ids"
    if not p.exists():
        p = FIXTURES / "extra" / f"{name}.ids"
    return ",".join(t for t in p.read_text().replace("\n", ",").replace(" ", ",").split(",") if t)


def run_leg(binary: str, out_dir: Path, extra_flags: list[str], use_exp: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    common = ["--kv", "int8", "--ple-io", "mapped", "--prompt-cache", "0",
              "--max-running", "8", "--max-context", "8848", "--expert-cache", "10240",
              "--expert-profile", PROFILE, "--adapt-swaps", "0", "--peer-adapt-swaps", "0",
              "--suffix-draft", "0", "--deterministic-parity"]
    if use_exp:
        common += ["--exp", EXP]
    cmd = [binary, "--serve", "--model", PACK, *common, *extra_flags]
    (out_dir / "cmd.json").write_text(json.dumps(cmd, indent=2) + "\n")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=(out_dir / "engine.log").open("w"),
                            bufsize=1, text=True, start_new_session=True)
    gpid = out_dir / "guard.pid"
    subprocess.run(["bash", MEMGUARD, "start", f"pid:{proc.pid}", "2.5",
                    str(out_dir / "guard.log"), str(gpid), "4", "1.0"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def line():
        s = proc.stdout.readline()
        if not s:
            raise RuntimeError(f"engine EOF in {out_dir}")
        if s.startswith("ERR"):
            raise RuntimeError(f"engine error: {s.strip()}")
        return s.strip().split()

    def send(s):
        proc.stdin.write(s + "\n")
        proc.stdin.flush()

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
                    brows[int(t[1])]["ids"].extend(first)
                    first = []
                if t[:1] == ["BT"]:
                    brows[int(t[1])]["ids"] += list(map(int, t[2:]))
                if t[:1] == ["BDONE"]:
                    k = int(t[1])
                    finished.add(k)
                    brows[k]["done"] = t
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
            proc.kill()
            proc.wait()
        subprocess.run(["bash", MEMGUARD, "stop", str(gpid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = (out_dir / "engine.log").read_text(errors="replace")
    rows["_drafter_lines"] = [ln.strip() for ln in log.splitlines() if "drafter" in ln.lower()][:6]
    (out_dir / "rows.json").write_text(json.dumps(rows))
    return rows


def flatten(rows: dict) -> list[int]:
    out = []
    for k in ROW_ORDER:
        out.extend(rows[k]["ids"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["spec0", "spec8", "df2nvfp4", "df2rel", "default"], required=True)
    ap.add_argument("--ref-rows", default=None, help="Path to reference rows.json for fast_gate JSON output")
    ap.add_argument("--no-exp", action="store_true")
    a = ap.parse_args()
    extra = {"spec0": ["--spec", "0"], "spec8": ["--spec", "8"], "df2nvfp4": ["--drafter", "dflash2-nvfp4"],
             "df2rel": ["--spec", "8", "--dflash2", DF2DIR]}.get(a.mode, [])
    out_dir = Path(a.out)
    rows_path = out_dir / "rows.json"
    if rows_path.exists():
        rows = json.loads(rows_path.read_text())
    else:
        rows = run_leg(a.binary, out_dir, extra, use_exp=not a.no_exp)
    toks = flatten(rows)
    res = {"token_ids": toks, "row_count": len(ROW_ORDER), "token_count": len(toks),
           "sha256": hashlib.sha256(json.dumps(toks).encode()).hexdigest(),
           "wall_s": rows.get("_wall_s"), "drafter_lines": rows.get("_drafter_lines", [])}
    if a.ref_rows:
        ref = json.loads(Path(a.ref_rows).read_text())
        res["reference_token_ids"] = flatten(ref)
        matched_rows = sum(1 for k in ROW_ORDER if rows[k]["ids"] == ref[k]["ids"])
        matched_toks = sum(1 for x, y in zip(toks, res["reference_token_ids"]) if x == y)
        res["matched_rows"] = matched_rows
        res["matched_tokens"] = matched_toks
    else:
        res["reference_token_ids"] = toks
    print(json.dumps(res))


if __name__ == "__main__":
    main()
