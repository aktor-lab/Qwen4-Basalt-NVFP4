#!/usr/bin/env python3
"""Item #250: cold bracketed 8K decode & concurrency ABBA of --ple-io ram (B_ram) and --ple-io ram +
df2_c4_cap=8,df2_busy_slots=8 (C_ram_cap8_busy8) vs --ple-io direct (A_direct) on the untouched RC1 4e74c440
binary (CAS 72cc3331), RTX PRO 6000 (sm_120). Zero builds, zero kernel edits; same binary in every arm.
Brackets: "ab" = A1->B1->B2->A2; "abc" = A1->B1->C1->C2->B2->A2 (symmetric, gives B-vs-A, C-vs-A, C-vs-B).
Derived from the Item #237 harness. Upstream credit: CallitaCrushes/blackwell-builder-lab (MIT, 132aba88).
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import threading
import time

ROOT = Path("/scratch/work/item250-callita-ple-io-ram-4e74c440")
ABBA_OUT = ROOT / "abba"
BIN = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BIN_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/src/basalt-rc2-unified/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
BASE_EXP = "a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1"
CAP = "df2_c4_cap=8,df2_busy_slots=8"
ARMS = {
    "A_direct": ("direct", BASE_EXP),
    "B_ram": ("ram", BASE_EXP),
    "C_ram_cap8_busy8": ("ram", f"{BASE_EXP},{CAP}"),
}
LEG = {"A": "A_direct", "B": "B_ram", "C": "C_ram_cap8_busy8"}
BRACKETS = {"ab": ("A1", "B1", "B2", "A2"), "abc": ("A1", "B1", "C1", "C2", "B2", "A2")}
PLE_RE = re.compile(r"(?i)(ple|mlock|memlock|hugepage|thp|madvise)")
BUILD_PROCS = {"nvcc", "ptxas", "cicc", "cc1plus", "nvlink", "gcc", "g++", "clang", "clang++"}
PAUSE_PROCS = BUILD_PROCS | {"ninja", "cmake", "ccache", "make", "ld", "ar"}


def pause_cpu_builds():
    paused = set()
    my_pid = os.getpid()
    for _ in range(8):
        out = subprocess.check_output(
            ["ps", "-u", str(os.getuid()), "-eo", "pid=,ppid=,stat=,comm="], text=True
        )
        rows = []
        children = defaultdict(list)
        info = {}
        for line in out.splitlines():
            parts = line.split(maxsplit=3)
            if len(parts) < 4:
                continue
            pid, ppid, st, comm = int(parts[0]), int(parts[1]), parts[2], parts[3].strip()
            info[pid] = (ppid, st, comm)
            children[ppid].append(pid)
            rows.append((pid, ppid, st, comm))
        roots = [pid for pid, _, st, comm in rows if comm in PAUSE_PROCS and pid != my_pid]
        targets = []
        seen = set()
        queue = list(roots)
        while queue:
            pid = queue.pop(0)
            if pid in seen or pid == my_pid:
                continue
            seen.add(pid)
            targets.append(pid)
            queue.extend(children.get(pid, []))
        newly = [pid for pid in targets if pid in info and info[pid][1][0] not in "TZ"]
        if not newly and not check_builds():
            break
        for pid in newly:
            try:
                os.kill(pid, 19)  # SIGSTOP
                paused.add(pid)
            except ProcessLookupError:
                pass
        time.sleep(0.2)
    return paused


def resume_cpu_builds(paused):
    for pid in sorted(paused):
        try:
            os.kill(pid, 18)  # SIGCONT
        except ProcessLookupError:
            pass


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wait_gpu_idle():
    for _ in range(120):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")


def check_builds():
    active = subprocess.check_output(["ps", "-eo", "stat=,comm="], text=True)
    return [cmd for line in active.splitlines() for st, cmd in [line.split(maxsplit=1)]
            if st[0] not in "TZ" and cmd in BUILD_PROCS]


def make_panel(mode: str, c: int, reps: int):
    spec = [("cold", "code")]
    for _ in range(reps):
        for wl in ("code", "prose", "structured"):
            spec.append(("steady", wl))
    panel = []
    for idx, (phase, wl) in enumerate(spec):
        raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
        assert len(raw) == CTX, f"Fixture {wl} len {len(raw)} != {CTX}"
        prompts = []
        for slot in range(c):
            p = list(raw)
            nonce = f"item250-abba:{mode}:c{c}:s{idx}:{wl}:slot{slot}"
            p[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
            p[21] = str(1000 + idx * 100 + slot)
            prompts.append(",".join(p))
        panel.append((idx, phase, wl, prompts))
    return panel


def parse_pdl_counts(log: str) -> dict:
    pdl = {}
    for m in re.finditer(r"captured the (\d+)-token window[^\n]*?,\s*(\d+)\s+programmatic dependent launches", log):
        pdl[f"T{m.group(1)}"] = int(m.group(2))
    return pdl


def run_sample(proc, read, prompts, nout):
    c = len(prompts)
    admitted = set()
    done = set()
    tok_counts = defaultdict(int)
    prompt_lens = []
    drafts_accepted = 0
    drafts_offered = 0
    engine_decode_ms = None
    engine_windows = None

    all_admitted_ns = None
    first_bdone_ns = None
    win_times = []
    win_tokens = []
    cur_win_toks = 0
    cur_win_slots = set()
    pending_first = 0

    if c == 1:
        proc.stdin.write(f"GEN {nout} temperature=0 seed=42 {prompts[0]}\n")
    else:
        for i, p in enumerate(prompts):
            more = " more=1" if i + 1 < c else ""
            proc.stdin.write(f"BGEN {i} {nout} temperature=0 seed=42{more} {p}\n")
    proc.stdin.flush()

    while len(done) < c or len(prompt_lens) < c:
        row, ts = read()
        if not row:
            continue
        head, *fields = row
        if head == "T":
            n = len(fields)
            if c == 1:
                tok_counts[0] += n
                if tok_counts[0] > n:
                    win_times.append(ts)
                    win_tokens.append(n)
                else:
                    all_admitted_ns = ts
            else:
                pending_first += n
        elif head == "BADM":
            slot = int(fields[0])
            tok_counts[slot] += pending_first
            pending_first = 0
            admitted.add(slot)
            if len(admitted) == c and all_admitted_ns is None:
                all_admitted_ns = ts
        elif head == "BT":
            slot = int(fields[0])
            n = len(fields) - 1
            tok_counts[slot] += n
            if all_admitted_ns is not None and first_bdone_ns is None:
                cur_win_toks += n
                cur_win_slots.add(slot)
                if len(cur_win_slots) == c:
                    win_times.append(ts)
                    win_tokens.append(cur_win_toks)
                    cur_win_toks = 0
                    cur_win_slots.clear()
        elif head == "BDONE":
            slot, length = int(fields[0]), int(fields[1])
            assert length == nout, f"Short BDONE slot {slot}: {length}/{nout}"
            if first_bdone_ns is None:
                first_bdone_ns = ts
            done.add(slot)
        elif head == "DONE":
            prompt_lens.append(int(fields[1]))
            if len(fields) >= 7:
                drafts_accepted += int(fields[5])
                drafts_offered += int(fields[6])
            if c == 1:
                assert int(fields[0]) == nout, f"Short solo DONE: {fields[0]}/{nout}"
                engine_decode_ms = float(fields[3])
                if len(fields) >= 16:
                    engine_windows = int(fields[15])
                done.add(0)

    assert len(prompt_lens) == c and all(pl == CTX for pl in prompt_lens), f"Bad prompt lens: {prompt_lens[:5]}"
    assert c == 1 or len(admitted) == c, f"Admitted {len(admitted)}/{c}"
    assert all(tok_counts[i] == nout for i in range(c)), "Token count mismatch"
    assert len(win_times) >= 4, f"Too few overlap windows: {len(win_times)}"

    n_wins = len(win_times) - 1
    wall_s = (win_times[-1] - win_times[0]) / 1e9
    emitted_tokens = sum(win_tokens[1:])
    agg_tok_s = emitted_tokens / wall_s
    ms_per_win = (wall_s * 1000.0) / n_wins
    passes_per_s = n_wins / wall_s
    dl = emitted_tokens / (c * n_wins)

    # For c=1, native engine DONE line provides exact verify-window count and decode_ms
    if c == 1 and engine_decode_ms and engine_windows:
        eng_tok_s = nout / (engine_decode_ms / 1000.0)
        eng_ms_per_win = engine_decode_ms / engine_windows
        eng_dl = nout / engine_windows
    else:
        eng_tok_s = agg_tok_s
        eng_ms_per_win = ms_per_win
        eng_dl = dl

    return {
        "live_slots": c,
        "overlap_windows": engine_windows if (c == 1 and engine_windows) else n_wins,
        "overlap_wall_s": round(wall_s, 4),
        "overlap_emitted_tokens": emitted_tokens,
        "aggregate_tok_s": round(agg_tok_s, 2),
        "engine_tok_s": round(eng_tok_s, 2),
        "engine_decode_ms": round(engine_decode_ms, 2) if engine_decode_ms is not None else round(wall_s * 1000.0, 2),
        "ms_per_window": round(eng_ms_per_win, 3),
        "wire_ms_per_step": round(ms_per_win, 3),
        "passes_per_s": round(1000.0 / eng_ms_per_win, 3) if eng_ms_per_win > 0 else round(passes_per_s, 3),
        "dl": round(eng_dl, 4),
        "kept_rows_total": c * nout,
        "offered_rows_total": drafts_offered,
        "accepted_rows_total": drafts_accepted,
    }


def parse_gpu_csv(gpu_csv: Path) -> dict:
    rows = []
    for line in gpu_csv.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            mem_used = float(parts[1])
            mem_free = float(parts[2])
            temp = float(parts[3])
            power = float(parts[4]) if parts[4] != "[N/A]" else None
            plim = float(parts[5]) if parts[5] != "[N/A]" else None
            sm_clk = float(parts[6]) if parts[6] != "[N/A]" else None
            util = float(parts[7]) if parts[7] != "[N/A]" else None
            rows.append((mem_used, mem_free, temp, power, plim, sm_clk, util))
        except ValueError:
            continue
    if not rows:
        return {}
    active = [r for r in rows if r[6] is not None and r[6] >= 50.0]
    if len(active) < 3:
        active = [r for r in rows if r[6] is not None and r[6] >= 20.0]
    if not active:
        active = rows
    clks = [r[5] for r in active if r[5] is not None]
    pwrs = [r[3] for r in active if r[3] is not None]
    all_pwrs = [r[3] for r in rows if r[3] is not None]
    plims = [r[4] for r in rows if r[4] is not None]
    return {
        "active_samples": len(active),
        "total_samples": len(rows),
        "active_sm_clock_median_mhz": round(statistics.median(clks), 1) if clks else None,
        "active_sm_clock_mean_mhz": round(statistics.mean(clks), 1) if clks else None,
        "active_power_median_w": round(statistics.median(pwrs), 1) if pwrs else None,
        "active_power_mean_w": round(statistics.mean(pwrs), 1) if pwrs else None,
        "peak_power_w": round(max(all_pwrs), 1) if all_pwrs else None,
        "power_limit_w": round(max(plims), 1) if plims else None,
        "peak_used_vram_mib": round(max(r[0] for r in rows), 1),
        "min_free_vram_mib": round(min(r[1] for r in rows), 1),
        "peak_temp_c": round(max(r[2] for r in rows), 1),
    }


def run_arm(mode: str, c: int, arm_name: str, role: str, ple_io: str, exp_flags: str, nout: int, panel, out_root):
    wait_gpu_idle()
    folder = out_root / mode / f"c{c}" / arm_name
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        BIN, "--serve", "--model", MODEL, "--max-context", "8704",
        "--max-running", str(c), "--kv", "int8", "--ple-io", ple_io,
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing",
        "--exp", exp_flags,
    ]
    if mode == "df2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]
    write_json(folder / "command.json", cmd)
    gpu_csv = folder / "gpu.csv"
    stop_watch = threading.Event()
    builds_seen = set()

    def watch_builds():
        while not stop_watch.is_set():
            builds_seen.update(check_builds())
            stop_watch.wait(1.0)

    paused_builds = pause_cpu_builds()
    if paused_builds:
        print(f"  [pause] SIGSTOPped {len(paused_builds)} CPU build procs for {mode} c={c} {arm_name}", flush=True)
    watcher = threading.Thread(target=watch_builds, daemon=True)
    watcher.start()
    gpu_mon = subprocess.Popen(
        ["nvidia-smi", "-i", "0",
         "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,power.draw,power.limit,clocks.current.sm,utilization.gpu",
         "--format=csv,noheader,nounits", "-lms", "250"],
        stdout=gpu_csv.open("w"), stderr=subprocess.DEVNULL, text=True, env=ENV,
    )

    samples = []
    t_boot = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)

        def read():
            line = proc.stdout.readline()
            ts = time.monotonic_ns()
            if not line or line.startswith(("ERR", "BWAIT")):
                msg = line.strip() or "engine exited"
                raise RuntimeError(f"{folder}: {msg}")
            wire.write(line)
            return line.split(), ts

        try:
            while read()[0][:1] != ["READY"]:
                pass
            load_s = round(time.monotonic() - t_boot, 2)
            proc_status = {}
            try:
                for ln in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                    if ln.startswith(("VmRSS", "RssAnon", "VmLck")):
                        k, v = ln.split(":", 1)
                        proc_status[k] = int(v.split()[0])
                for ln in Path(f"/proc/{proc.pid}/smaps_rollup").read_text().splitlines():
                    if ln.startswith("AnonHugePages"):
                        proc_status["AnonHugePages"] = int(ln.split()[1])
            except OSError:
                pass
            for idx, phase, wl, prompts in panel:
                s = run_sample(proc, read, prompts, nout)
                s["sample_idx"] = idx
                s["phase"] = phase
                s["workload"] = wl
                samples.append(s)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Nonzero exit in {folder}")
        finally:
            stop_watch.set()
            watcher.join()
            gpu_mon.terminate()
            gpu_mon.wait(timeout=15)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            wait_gpu_idle()
            resume_cpu_builds(paused_builds)

    if builds_seen:
        raise RuntimeError(f"Concurrent build detected during {folder}: {sorted(builds_seen)}")

    facts = (folder / "wire.log").read_text()
    eng = (folder / "engine.log").read_text()
    assert "spill_experts=0 spill_total=10240" in facts, f"Expert spill in {folder}"
    if mode == "df2":
        assert "drafter: DFlash 2" in eng, f"DFlash2 not loaded in {folder}"

    req_drafts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", eng)]
    if len(req_drafts) == len(samples) * c:
        for i, s in enumerate(samples):
            chunk = req_drafts[i * c : (i + 1) * c]
            s["accepted_rows_total"] = sum(a for a, _ in chunk)
            s["offered_rows_total"] = sum(b for _, b in chunk)

    telem = parse_gpu_csv(gpu_csv)
    widths = sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", eng))))
    pdl = parse_pdl_counts(eng)

    steady = samples[1:]
    # Pooled engine decode rate across all steady samples (total tokens / total decode_ms)
    tot_steady_toks = sum(s["kept_rows_total"] for s in steady)
    tot_steady_ms = sum(s["engine_decode_ms"] for s in steady)
    tot_steady_wins = sum(s["overlap_windows"] for s in steady)
    eng_pooled_tok_s = round(tot_steady_toks / (tot_steady_ms / 1000.0), 2) if (c == 1 and tot_steady_ms > 0) else round(statistics.mean(s["aggregate_tok_s"] for s in steady), 2)
    eng_pooled_ms_win = round(tot_steady_ms / tot_steady_wins, 3) if (c == 1 and tot_steady_wins > 0) else round(statistics.mean(s["ms_per_window"] for s in steady), 3)

    per_wl = {}
    for wl in ("code", "prose", "structured"):
        ws = [s for s in steady if s["workload"] == wl]
        if ws:
            per_wl[wl] = {
                "median_tok_s": round(statistics.median(s["aggregate_tok_s"] for s in ws), 2),
                "mean_tok_s": round(statistics.mean(s["aggregate_tok_s"] for s in ws), 2),
                "engine_median_tok_s": round(statistics.median(s["engine_tok_s"] for s in ws), 2),
                "ms_per_window_mean": round(statistics.mean(s["ms_per_window"] for s in ws), 3),
                "drafts_accepted": sum(s["accepted_rows_total"] for s in ws),
                "drafts_offered": sum(s["offered_rows_total"] for s in ws),
            }

    res = {
        "mode": mode,
        "c": c,
        "arm": arm_name,
        "role": role,
        "ple_io": ple_io,
        "exp": exp_flags,
        "proc_status_at_ready_kib": proc_status,
        "ple_log_lines": [ln for ln in eng.splitlines() if PLE_RE.search(ln)][:20],
        "nout": nout,
        "load_s": load_s,
        "captured_widths": widths,
        "pdl_launches": pdl,
        **telem,
        "cold_sample": samples[0],
        "steady_samples": steady,
        "per_workload": per_wl,
        "steady_median_tok_s": round(statistics.median(s["aggregate_tok_s"] for s in steady), 2),
        "steady_mean_tok_s": round(statistics.mean(s["aggregate_tok_s"] for s in steady), 2),
        "steady_engine_pooled_tok_s": eng_pooled_tok_s,
        "steady_engine_pooled_ms_per_window": eng_pooled_ms_win,
        "steady_median_ms_per_window": round(statistics.median(s["ms_per_window"] for s in steady), 3),
        "steady_median_passes_per_s": round(statistics.median(s["passes_per_s"] for s in steady), 3),
        "steady_median_dl": round(statistics.median(s["dl"] for s in steady), 4),
        "steady_drafts_accepted": sum(s["accepted_rows_total"] for s in steady),
        "steady_drafts_offered": sum(s["offered_rows_total"] for s in steady),
    }
    write_json(folder / "result.json", res)
    print(f"  [{mode} c={c} {arm_name}/{role}] mean={res['steady_mean_tok_s']:.2f} med={res['steady_median_tok_s']:.2f} "
          f"eng_pool={res['steady_engine_pooled_tok_s']:.2f} tok/s ms/win={res['steady_engine_pooled_ms_per_window']:.3f} "
          f"dl={res['steady_median_dl']:.3f} drafts={res['steady_drafts_accepted']}/{res['steady_drafts_offered']} "
          f"clk={telem.get('active_sm_clock_median_mhz')}MHz pwr={telem.get('active_power_median_w')}/{telem.get('peak_power_w')}W "
          f"vram={telem.get('peak_used_vram_mib')}MiB", flush=True)
    return res


def bootstrap_paired(a1_vals, a2_vals, b1_vals, b2_vals, seed: int = 185, stat_fn=statistics.mean):
    rng = random.Random(seed)
    n = len(a1_vals)
    eff_mean, eff_best = [], []
    for _ in range(10000):
        idx = rng.choices(range(n), k=n)
        ma1 = stat_fn(a1_vals[i] for i in idx)
        ma2 = stat_fn(a2_vals[i] for i in idx)
        mb1 = stat_fn(b1_vals[i] for i in idx)
        mb2 = stat_fn(b2_vals[i] for i in idx)
        b_mean = 0.5 * (mb1 + mb2)
        eff_mean.append(100.0 * (b_mean / (0.5 * (ma1 + ma2)) - 1.0))
        eff_best.append(100.0 * (b_mean / max(ma1, ma2) - 1.0))
    eff_mean.sort()
    eff_best.sort()
    return [round(eff_mean[250], 2), round(eff_mean[9750], 2)], [round(eff_best[250], 2), round(eff_best[9750], 2)]


def summarize_cell(legs: dict, a: str = "A", b: str = "B"):
    """Paired summary of cand legs b1/b2 vs base legs a1/a2, exposed under canonical A1/B1/B2/A2 keys."""
    arms = {"A1": legs[a + "1"], "A2": legs[a + "2"], "B1": legs[b + "1"], "B2": legs[b + "2"]}
    keys = ("A1", "B1", "B2", "A2")
    st_mean = {a: arms[a]["steady_mean_tok_s"] for a in keys}
    st_med = {a: arms[a]["steady_median_tok_s"] for a in keys}
    eng_pool = {a: arms[a]["steady_engine_pooled_tok_s"] for a in keys}
    eng_msw = {a: arms[a]["steady_engine_pooled_ms_per_window"] for a in keys}

    base_mean = statistics.mean((st_mean["A1"], st_mean["A2"]))
    base_best = max(st_mean["A1"], st_mean["A2"])
    cand_mean = statistics.mean((st_mean["B1"], st_mean["B2"]))
    delta_vs_mean = 100.0 * (cand_mean / base_mean - 1.0)
    delta_vs_best = 100.0 * (cand_mean / base_best - 1.0)

    med_base_mean = statistics.mean((st_med["A1"], st_med["A2"]))
    med_base_best = max(st_med["A1"], st_med["A2"])
    med_cand_mean = statistics.mean((st_med["B1"], st_med["B2"]))

    eng_base_mean = statistics.mean((eng_pool["A1"], eng_pool["A2"]))
    eng_base_best = max(eng_pool["A1"], eng_pool["A2"])
    eng_cand_mean = statistics.mean((eng_pool["B1"], eng_pool["B2"]))

    msw_base_mean = statistics.mean((eng_msw["A1"], eng_msw["A2"]))
    msw_base_best = min(eng_msw["A1"], eng_msw["A2"])
    msw_cand_mean = statistics.mean((eng_msw["B1"], eng_msw["B2"]))
    win_rate_vs_mean = 100.0 * (msw_base_mean / msw_cand_mean - 1.0)
    win_rate_vs_best = 100.0 * (msw_base_best / msw_cand_mean - 1.0)

    rates = {a: [s["aggregate_tok_s"] for s in arms[a]["steady_samples"]] for a in keys}
    ci_mean, ci_best = bootstrap_paired(rates["A1"], rates["A2"], rates["B1"], rates["B2"], seed=185, stat_fn=statistics.mean)
    med_ci_mean, med_ci_best = bootstrap_paired(rates["A1"], rates["A2"], rates["B1"], rates["B2"], seed=186, stat_fn=statistics.median)

    msw_rates = {a: [1000.0 / s["ms_per_window"] for s in arms[a]["steady_samples"]] for a in keys}
    win_ci_mean, win_ci_best = bootstrap_paired(msw_rates["A1"], msw_rates["A2"], msw_rates["B1"], msw_rates["B2"], seed=187, stat_fn=statistics.mean)

    a_spread_pct = round(100.0 * abs(st_mean["A1"] - st_mean["A2"]) / base_mean, 3)

    summary = {
        "steady_arm_mean_tok_s": st_mean,
        "steady_arm_median_tok_s": st_med,
        "steady_engine_pooled_tok_s": eng_pool,
        "steady_engine_pooled_ms_per_window": eng_msw,
        "steady_base_mean_tok_s": round(base_mean, 2),
        "steady_base_best_tok_s": round(base_best, 2),
        "steady_cand_mean_tok_s": round(cand_mean, 2),
        "steady_delta_vs_mean_pct": round(delta_vs_mean, 2),
        "steady_delta_vs_best_pct": round(delta_vs_best, 2),
        "steady_ci95_vs_mean_pct": ci_mean,
        "steady_ci95_vs_best_pct": ci_best,
        "a1_a2_spread_pct": a_spread_pct,
        "steady_median_base_mean_tok_s": round(med_base_mean, 2),
        "steady_median_cand_mean_tok_s": round(med_cand_mean, 2),
        "steady_median_delta_vs_mean_pct": round(100.0 * (med_cand_mean / med_base_mean - 1.0), 2),
        "steady_median_delta_vs_best_pct": round(100.0 * (med_cand_mean / med_base_best - 1.0), 2),
        "steady_median_ci95_vs_mean_pct": med_ci_mean,
        "steady_median_ci95_vs_best_pct": med_ci_best,
        "engine_pooled_base_mean_tok_s": round(eng_base_mean, 2),
        "engine_pooled_base_best_tok_s": round(eng_base_best, 2),
        "engine_pooled_cand_mean_tok_s": round(eng_cand_mean, 2),
        "engine_pooled_delta_vs_mean_pct": round(100.0 * (eng_cand_mean / eng_base_mean - 1.0), 2),
        "engine_pooled_delta_vs_best_pct": round(100.0 * (eng_cand_mean / eng_base_best - 1.0), 2),
        "window_rate_delta_vs_mean_pct": round(win_rate_vs_mean, 2),
        "window_rate_delta_vs_best_pct": round(win_rate_vs_best, 2),
        "window_rate_ci95_vs_mean_pct": win_ci_mean,
        "window_rate_ci95_vs_best_pct": win_ci_best,
        "ms_per_win_delta_ms": round(msw_cand_mean - msw_base_mean, 3),
        "steady_dl": {a: arms[a]["steady_median_dl"] for a in keys},
        "steady_drafts_accepted": {a: arms[a]["steady_drafts_accepted"] for a in keys},
        "steady_drafts_offered": {a: arms[a]["steady_drafts_offered"] for a in keys},
        "active_sm_clock_median_mhz": {a: arms[a].get("active_sm_clock_median_mhz") for a in keys},
        "active_power_median_w": {a: arms[a].get("active_power_median_w") for a in keys},
        "peak_power_w": {a: arms[a].get("peak_power_w") for a in keys},
        "peak_used_vram_mib": {a: arms[a].get("peak_used_vram_mib") for a in keys},
        "min_free_vram_mib": {a: arms[a].get("min_free_vram_mib") for a in keys},
        "peak_temp_c": {a: arms[a].get("peak_temp_c") for a in keys},
        "pdl_launches": {a: arms[a].get("pdl_launches") for a in ("A1", "B1")},
    }

    if "M1" in arms and "M2" in arms:
        m_mean = statistics.mean((arms["M1"]["steady_mean_tok_s"], arms["M2"]["steady_mean_tok_s"]))
        m_eng = statistics.mean((arms["M1"]["steady_engine_pooled_tok_s"], arms["M2"]["steady_engine_pooled_tok_s"]))
        m_msw = statistics.mean((arms["M1"]["steady_engine_pooled_ms_per_window"], arms["M2"]["steady_engine_pooled_ms_per_window"]))
        summary["ablation_mid_max_t4"] = {
            "arm_mean_tok_s": {"M1": arms["M1"]["steady_mean_tok_s"], "M2": arms["M2"]["steady_mean_tok_s"]},
            "arm_engine_pooled_tok_s": {"M1": arms["M1"]["steady_engine_pooled_tok_s"], "M2": arms["M2"]["steady_engine_pooled_tok_s"]},
            "arm_ms_per_window": {"M1": arms["M1"]["steady_engine_pooled_ms_per_window"], "M2": arms["M2"]["steady_engine_pooled_ms_per_window"]},
            "mean_tok_s": round(m_mean, 2),
            "engine_pooled_tok_s": round(m_eng, 2),
            "ms_per_window": round(m_msw, 3),
            "delta_m_vs_base_pct": round(100.0 * (m_mean / base_mean - 1.0), 2),
            "pillar3_isolated_tok_s_pct": round(100.0 * (cand_mean / m_mean - 1.0), 2),
            "pillar3_isolated_win_rate_pct": round(100.0 * (m_msw / msw_cand_mean - 1.0), 2),
            "pillar3_isolated_ms_per_win": round(msw_cand_mean - m_msw, 3),
            "active_sm_clock_median_mhz": {"M1": arms["M1"].get("active_sm_clock_median_mhz"), "M2": arms["M2"].get("active_sm_clock_median_mhz")},
            "active_power_median_w": {"M1": arms["M1"].get("active_power_median_w"), "M2": arms["M2"].get("active_power_median_w")},
            "peak_used_vram_mib": {"M1": arms["M1"].get("peak_used_vram_mib"), "M2": arms["M2"].get("peak_used_vram_mib")},
            "pdl_launches": arms["M1"].get("pdl_launches"),
        }

    return summary


def finish_pair(cell: dict):
    a_min = min(cell["steady_arm_mean_tok_s"]["A1"], cell["steady_arm_mean_tok_s"]["A2"])
    a_max = max(cell["steady_arm_mean_tok_s"]["A1"], cell["steady_arm_mean_tok_s"]["A2"])
    b_vals = (cell["steady_arm_mean_tok_s"]["B1"], cell["steady_arm_mean_tok_s"]["B2"])
    cell["b_legs_above_max_a"] = sum(v > a_max for v in b_vals)
    cell["b_legs_below_min_a"] = sum(v < a_min for v in b_vals)
    return cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bracket", choices=sorted(BRACKETS), required=True)
    ap.add_argument("--mode", choices=["plain", "df2"], required=True)
    ap.add_argument("--concurrencies", required=True, help="Comma-separated concurrencies")
    ap.add_argument("--gen", type=int, default=128, help="Output tokens per request")
    ap.add_argument("--reps", type=int, default=2, help="Steady workload repetitions (3 workloads/rep) for c>=16")
    ap.add_argument("--reps-small", type=int, default=4, help="Steady reps for 1<c<=8")
    ap.add_argument("--reps-c1", type=int, default=4, help="Steady reps for c=1")
    args = ap.parse_args()

    assert sha256_file(BIN) == BIN_SHA, "BIN sha mismatch"
    order = BRACKETS[args.bracket]
    out_root = ABBA_OUT / args.bracket
    cs = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    summary_path = out_root / f"summary-{args.mode}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {
        "bracket": args.bracket, "order": order, "mode": args.mode, "bin_sha256": BIN_SHA, "ctx": CTX,
        "arms": {k: {"ple_io": v[0], "exp": v[1]} for k, v in ARMS.items()}, "cells": {},
    }

    for c in cs:
        cell_sum_path = out_root / args.mode / f"c{c}" / "summary.json"
        if cell_sum_path.exists():
            cell = json.loads(cell_sum_path.read_text())
            summary["cells"][f"c{c}"] = cell
            write_json(summary_path, summary)
            print(f"=== SKIP {args.bracket} {args.mode} c={c} (done) ===", flush=True)
            continue
        reps = args.reps_c1 if c == 1 else (args.reps_small if c <= 8 else args.reps)
        print(f"=== {args.bracket.upper()} {args.mode} c={c} order={'->'.join(order)} (ctx={CTX}, gen={args.gen}, steady={reps*3}) ===", flush=True)
        panel = make_panel(args.mode, c, reps=reps)
        legs = {}
        for leg in order:
            arm_full = LEG[leg[0]]
            ple_io, exp_flags = ARMS[arm_full]
            for attempt in range(3):
                try:
                    legs[leg] = run_arm(args.mode, c, leg, arm_full, ple_io, exp_flags, args.gen, panel, out_root)
                    break
                except RuntimeError as e:
                    if "Concurrent build detected" in str(e) and attempt < 2:
                        print(f"  [retry] {e}; re-pausing and retrying {args.mode} c={c} {leg} (attempt {attempt+2}/3)", flush=True)
                        continue
                    raise
        cell = {"gen": args.gen, "reps": reps, "order": order, "pairs": {}}
        pairs = [("B", "A")] + ([("C", "A"), ("C", "B")] if args.bracket == "abc" else [])
        for cand, base in pairs:
            pc = finish_pair(summarize_cell(legs, a=base, b=cand))
            cell["pairs"][f"{cand}_vs_{base}"] = pc
            print(f">>> {args.mode} c={c} {LEG[cand]} vs {LEG[base]}: {pc['steady_base_mean_tok_s']} -> {pc['steady_cand_mean_tok_s']} "
                  f"(vs_mean={pc['steady_delta_vs_mean_pct']:+.2f}% CI95={pc['steady_ci95_vs_mean_pct']}, "
                  f"vs_best={pc['steady_delta_vs_best_pct']:+.2f}% CI95={pc['steady_ci95_vs_best_pct']}, "
                  f"base-spread={pc['a1_a2_spread_pct']}%, cand>max(base)={pc['b_legs_above_max_a']}/2, "
                  f"win_rate={pc['window_rate_delta_vs_mean_pct']:+.2f}% [{pc['ms_per_win_delta_ms']:+.3f} ms/win])", flush=True)
        cell["leg_mean_tok_s"] = {k: v["steady_mean_tok_s"] for k, v in legs.items()}
        cell["leg_proc_status_at_ready_kib"] = {k: v.get("proc_status_at_ready_kib") for k, v in legs.items()}
        summary["cells"][f"c{c}"] = cell
        write_json(cell_sum_path, cell)
        write_json(summary_path, summary)


if __name__ == "__main__":
    main()
