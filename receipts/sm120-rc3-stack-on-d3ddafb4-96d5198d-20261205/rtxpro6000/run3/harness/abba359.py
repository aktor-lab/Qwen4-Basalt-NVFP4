#!/usr/bin/env python3
"""Internal run Tier-3 --profile qualify: cold ABBA A1 -> B1 -> B2 -> A2 per panel, fresh server per leg, README setup.
Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).
  A = public d3ddafb4 (inst/P), B = new head 96d5198d (inst/H).
Every leg launches the server exactly as the README does: recipes tools/start.sh --tier <card tier> --basalt-bin <arm>
--model <pack 85d2c8607e> --profile <2a49b086> [--mode plain], plus only `-- --python <venv> --answer-room 0 --alias <name>`
(answer-room 0 is benchmark hygiene; start.sh already sets --prompt-cache 0). Panels: dflash2 (README default mode: the
pack's bundled DFlash2 via the auto rule) and plain (--mode plain = --spec 0). Stock clocks; power limit read only.
speed_receipt.py --profile qualify: 8K, c=1,4,8 (README --max-running 8), prose/code/conv/structured, 400 tok, 3 reps,
--calibrate-prompts. CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 (start.sh exports both).
"""
import argparse, fcntl, json, os, re, shlex, signal, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

from cfg359 import CARD_NAME, COMMITS, GPU_KEY, LOCK, PACK, PROFILE, PY, ROOT, TIER, bins

BINS = bins()
SIDE_ARM = {"A": "P", "B": "H"}
MODEL = "RadixArk--Qwen4-35B-A3B-NVFP4"
PORT = "24959"
BASE_URL = f"http://127.0.0.1:{PORT}/v1"
CAL_CACHE = ROOT / "speed/cal_cache.json"
ORDER = ["A1", "B1", "B2", "A2"]
PANELS = {"df2": ("dflash2", "dflash2"), "plain": ("plain", "none"),
          # df2r / plainr = the one allowed retry (one run, both panels) on the PRO 6000, reversed order B1 -> A1 -> A2 -> B2
          # (cold-start leg on the candidate), same prompts/nonces as the first run
          "df2r": ("dflash2", "dflash2"), "plainr": ("plain", "none")}
PANEL_ORDER = {"df2r": ["B1", "A1", "A2", "B2"], "plainr": ["B1", "A1", "A2", "B2"]}
WORKLOADS = "prose,code,conv,structured"
CONC = "1,4,8"
REPS = 3
MAX_TOKENS = 400


def parse_board_csv(path):
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        p = [x.strip() for x in line.split(",")]
        try:
            rows.append((float(p[1]), float(p[2]), float(p[5]), float(p[7])))
        except (ValueError, IndexError):
            pass
    if not rows:
        return {}
    act = [r for r in rows if r[2] >= 150.0]
    return {"peak_vram_mib": max(r[0] for r in rows), "active_median_sm_mhz": statistics.median(r[1] for r in act) if act else None,
            "active_median_power_w": statistics.median(r[2] for r in act) if act else None,
            "peak_power_w": max(r[2] for r in rows), "max_temp_c": max(r[3] for r in rows)}


def run_leg(panel, leg, timeout_s=2400):
    mode, drafter = PANELS[panel]
    out = ROOT / "speed" / panel / leg
    if (out / "leg_done.json").exists():
        print(f"[skip] {panel}/{leg}", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    side = leg[0]
    arm = SIDE_ARM[side]
    cmd = ["bash", str(ROOT / "harness/start.sh"), "--tier", TIER, "--basalt-bin", BINS[arm], "--model", PACK,
           "--profile", PROFILE, "--mode", mode, "--port", PORT, "--",
           "--python", PY, "--answer-room", "0", "--alias", MODEL]
    dry = subprocess.run(cmd[:-7] + ["--dry-run"] + cmd[-7:], capture_output=True, text=True, check=True)
    (out / "command.txt").write_text(shlex.join(cmd) + "\n" + dry.stdout + dry.stderr)
    busy = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    if busy:
        raise RuntimeError(f"GPU busy: {busy}")
    print(f"=== {panel}/{leg} arm={arm} {COMMITS[arm][:8]} ({time.strftime('%H:%M:%S')}) ===", flush=True)
    env = dict(os.environ, XDG_CACHE_HOME=str(out / "cache"), PYTHONUNBUFFERED="1")
    log_path = [None]
    with (out / "board.csv").open("w") as board, (out / "server.log").open("w", buffering=1) as slog:
        mon = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,clocks.sm,clocks.mem,pstate,power.draw,power.limit,temperature.gpu",
                                "--format=csv,noheader,nounits", "-lms", "200"], stdout=board)
        server = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

        def pump():
            for line in server.stdout:
                slog.write(line)
                if "engine log: " in line and log_path[0] is None:
                    lp = Path(line.split("engine log: ", 1)[1].strip())
                    # the server appends to a shared per-model engine.log: keep only this leg's part
                    log_path[0] = (lp, lp.stat().st_size if lp.exists() else 0)
        th = threading.Thread(target=pump); th.start()
        try:
            t0 = time.time()
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"server exited rc={server.returncode}; see {out}/server.log")
                try:
                    with urllib.request.urlopen(f"{BASE_URL}/models", timeout=2) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                if time.time() - t0 > 600:
                    raise RuntimeError("server not ready after 600 s")
                time.sleep(0.5)
            ready_s = round(time.time() - t0, 1)
            bench = [sys.executable, "-u", str(ROOT / "harness/speed_receipt.py"), "--base-url", BASE_URL, "--model", MODEL,
                     "--engine", f"basalt-{COMMITS[arm][:8]}", "--quant", "nvfp4", "--card", CARD_NAME,
                     "--profile", "qualify", "--gpu", GPU_KEY, "--arms", "4", "--drafter", drafter,
                     "--temperature", "0", "--contexts", "8192", "--concurrency", CONC, "--workloads", WORKLOADS,
                     "--reps", str(REPS), "--max-tokens", str(MAX_TOKENS), "--calibrate-prompts", "--cal-cache", str(CAL_CACHE),
                     "--prompt-token-tolerance-pct", "1", "--nonce-seed", f"run-{panel[:-1] if panel in ('df2r', 'plainr') else panel}-v1", "--out", str(out / "receipt.json")]
            (out / "bench-command.txt").write_text(shlex.join(bench) + "\n")
            subprocess.run(bench, check=True, timeout=timeout_s)
        finally:
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL); server.wait()
            th.join(timeout=10)
            mon.terminate(); mon.wait(timeout=10)
    eng = ""
    if log_path[0] and log_path[0][0].exists():
        with log_path[0][0].open("rb") as f:
            f.seek(log_path[0][1]); eng = f.read().decode(errors="replace")
        (out / "engine.log").write_text(eng)
    cache = [int(n) for n in re.findall(r"(?:expert cache |the expert cache \d+ -> )(\d+) slots", eng)]
    srv = (out / "server.log").read_text(errors="replace")
    m = re.search(r"\[server\] loaded\s+\S+\s+([0-9.]+)s", srv)
    meta = {"panel": panel, "leg": leg, "arm": arm, "commit": COMMITS[arm], "mode": mode, "ready_s": ready_s,
            "weights_loaded_s": float(m.group(1)) if m else None,
            "min_expert_cache_slots": min(cache) if cache else None,
            "auto_df2_default_line": "on the NVFP4 engine (default" in eng,
            "drafter_lines": [l.strip()[:200] for l in eng.splitlines() if "drafter" in l.lower()][:4],
            "board": parse_board_csv(out / "board.csv")}
    (out / "leg_done.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"=== done {panel}/{leg}: {json.dumps(meta)[:400]}", flush=True)


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", default="df2,plain")
    a = ap.parse_args()
    gp = ROOT / "parity/parity-summary.json"
    if not gp.exists() or not json.loads(gp.read_text()).get("passed"):
        raise RuntimeError(f"exact parity gate has not passed ({gp})")
    with open(LOCK, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for panel in a.panels.split(","):
            for leg in PANEL_ORDER.get(panel, ORDER):
                run_leg(panel, leg)


if __name__ == "__main__":
    main()
