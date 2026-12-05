#!/usr/bin/env python3
"""Item #70 Step 3: Cold bracketed ABBA on RTX PRO 6000 Blackwell (RTX PRO 6000 box) using official #1263 pack.
Candidate 6fea459319 vs Baseline 6bd4e41480.
Three cold 4-arm brackets (A1 -> B1 -> B2 -> A2):
  1) DFlash2 c=1,4,8:   --dflash2 /data/hf/RadixArk--Qwen4-35B-A3B-Dflash2 --max-running 8 --max-context 131072
  2) MTP c=1,4,8:       --drafter mtp --max-running 8 --max-context 131072
  3) DFlash2 c=32,64:   --dflash2 /data/hf/RadixArk--Qwen4-35B-A3B-Dflash2 --max-running 64 --max-context 16384
All arms hold --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0, --kv int8 --ple-io direct
--expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0
--prompt-cache 0 --answer-room 0 --calibrate-prompts --nonce-seed abba-v1.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import contextlib, json, os, pathlib, re, signal, statistics, subprocess as sp, time, urllib.request as http
from datetime import datetime, timezone

OUT = pathlib.Path("/scratch/work/item70-wave8-champion-pro6000/abba")
OUT.mkdir(parents=True, exist_ok=True)

BIN_BASE = "/scratch/work/optbot52/reference-portable/basalt"
BIN_CAND = "/scratch/cas/13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05/basalt"
REPO_DIR = "/scratch/work/item65-wave8-pro6000/src"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/item65-wave8-pro6000/src/data/profiles/qwen4exp-40x256.prof"
VENV_PY = "/scratch/ocr-6000-venv/bin/python"
SPEED_RECEIPT = "/scratch/work/item65-wave8-pro6000/speed_receipt.py"

EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0"

PORT = 18470
URL = f"http://127.0.0.1:{PORT}/v1"
ALIAS = "jesdga--Qwen4-35B-A3B-Basalt"

ENV = os.environ.copy()
ENV["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ENV["CUDA_VISIBLE_DEVICES"] = "0"

DONE_RE = re.compile(
    r"\[server\]\s+s(\d+)\s+done\s+pp=(\d+)/\d+c\s+[\d.]+s\s+([\d.]+)t/s\s+tg=(\d+)\s+([\d.]+)t/s(?:\s+acc=(\d+)%\s+dl=([\d.]+))?"
)

def wait_gpu_idle():
    for _ in range(120):
        out = sp.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")

@contextlib.contextmanager
def serve(arm_name, bin_path, extra_args, max_running=8, max_context=131072):
    wait_gpu_idle()
    cmd = [
        VENV_PY, "-m", "serve.server",
        "--engine-bin", bin_path,
        "--model", MODEL,
        "--alias", ALIAS,
        "--port", str(PORT),
        "--max-running", str(max_running),
        "--spec", "8",
        "--max-context", str(max_context),
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--answer-room", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--decode-timing",
        "--exp", EXP_FIXED,
    ] + extra_args
    (OUT / f"{arm_name}.cmd.json").write_text(json.dumps(cmd, indent=2))
    srv_log = OUT / f"{arm_name}.server.log"
    gpu_csv = OUT / f"{arm_name}.gpu.csv"
    with srv_log.open("w") as sf, gpu_csv.open("w") as gf:
        mon = sp.Popen(
            ["nvidia-smi", "-i", "0",
             "--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,power.draw,power.limit",
             "--format=csv,noheader,nounits", "-lms", "500"],
            stdout=gf, env=ENV
        )
        proc = sp.Popen(cmd, cwd=REPO_DIR, env=ENV, stdout=sf, stderr=sp.STDOUT, start_new_session=True)
        try:
            ready = False
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"Server {arm_name} exited early:\n" + srv_log.read_text()[-2000:])
                try:
                    with http.urlopen(URL + "/models", timeout=2) as r:
                        r.read()
                    txt = srv_log.read_text()
                    if "weights  loaded" in txt or "listening on" in txt.lower() or "ready" in txt.lower():
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(1)
            if not ready:
                raise RuntimeError(f"Server {arm_name} startup timeout:\n" + srv_log.read_text()[-2000:])
            time.sleep(1)
            yield
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(20)
                except sp.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            mon.terminate()
            try:
                mon.wait(5)
            except sp.TimeoutExpired:
                mon.kill()
            wait_gpu_idle()

def parse_gpu_csv(csv_path):
    vrams, powers, limits = [], [], []
    if not csv_path.exists():
        return {"peak_vram_mib": None, "power_limit_w": None, "mean_power_w": None}
    for line in csv_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            try:
                vrams.append(float(parts[1]))
                powers.append(float(parts[4]))
                limits.append(float(parts[5]))
            except ValueError:
                pass
    return {
        "peak_vram_mib": round(max(vrams), 1) if vrams else None,
        "power_limit_w": round(statistics.median(limits), 2) if limits else None,
        "mean_power_w": round(statistics.mean(powers), 1) if powers else None,
    }

def parse_server_done_lines(log_path, concs, workloads, reps):
    """Parse [server] sX done lines (skipping 1-token calibration probes where tg<=2)
    and group sequentially by (c, workload) cell matching speed_receipt order."""
    if not log_path.exists():
        return {}
    events = []
    for line in log_path.read_text().splitlines():
        m = DONE_RE.search(line)
        if not m:
            continue
        tg = int(m.group(4))
        if tg < 10:
            continue
        events.append({
            "slot": int(m.group(1)),
            "pp": int(m.group(2)),
            "pp_tok_s": float(m.group(3)),
            "tg": tg,
            "tg_tok_s": float(m.group(5)),
            "acc_pct": float(m.group(6)) if m.group(6) is not None else 0.0,
            "dl": float(m.group(7)) if m.group(7) is not None else 1.0,
        })
    # speed_receipt iterates: for ctx in contexts: for wl in workloads: for c in concs: for rep in range(reps): c requests
    by_c = {}
    idx = 0
    for wl in workloads:
        for c in concs:
            n_req = c * reps
            chunk = events[idx:idx + n_req]
            idx += n_req
            if not chunk:
                continue
            by_c.setdefault(str(c), []).extend(chunk)
    stats = {}
    for c_str, chunk in by_c.items():
        dls = [e["dl"] for e in chunk]
        accs = [e["acc_pct"] for e in chunk]
        stats[c_str] = {
            "n_requests": len(chunk),
            "mean_acc_pct": round(statistics.mean(accs), 2) if accs else 0.0,
            "mean_dl_per_slot": round(statistics.mean(dls), 3) if dls else 1.0,
        }
    return stats

def run_arm(arm_name, bin_path, extra_args, drafter_label, engine_label, concs, max_running, max_context, reps=3):
    out_json = OUT / f"{arm_name}.receipt.json"
    workloads = ["code", "prose", "structured"]
    if out_json.exists():
        print(f"=== [cached] {arm_name} ===", flush=True)
        data = json.loads(out_json.read_text())
        gpu = parse_gpu_csv(OUT / f"{arm_name}.gpu.csv")
        srv_stats = parse_server_done_lines(OUT / f"{arm_name}.server.log", concs, workloads, reps)
        return data, gpu, srv_stats
    print(f"=== Running {arm_name} ({engine_label}, c={concs}, max_running={max_running}) ===", flush=True)
    t0 = time.time()
    with serve(arm_name, bin_path, extra_args, max_running=max_running, max_context=max_context):
        cmd = [
            VENV_PY, SPEED_RECEIPT,
            "--base-url", URL,
            "--model", ALIAS,
            "--engine", engine_label,
            "--quant", "nvfp4",
            "--card", "rtxpro6000",
            "--drafter", drafter_label,
            "--contexts", "8192",
            "--concurrency", ",".join(map(str, concs)),
            "--workloads", ",".join(workloads),
            "--reps", str(reps),
            "--max-tokens", "400",
            "--temperature", "0.0",
            "--calibrate-prompts",
            "--nonce-seed", "abba-v1",
            "--out", str(out_json),
        ]
        p = sp.run(cmd, cwd=REPO_DIR, env=ENV, capture_output=True, text=True, timeout=1800)
        (OUT / f"{arm_name}.harness.log").write_text(p.stdout + "\n---STDERR---\n" + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"speed_receipt failed on {arm_name}:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    data = json.loads(out_json.read_text())
    gpu = parse_gpu_csv(OUT / f"{arm_name}.gpu.csv")
    srv_stats = parse_server_done_lines(OUT / f"{arm_name}.server.log", concs, workloads, reps)
    print(f"  {arm_name} finished in {time.time()-t0:.1f}s | peak_vram={gpu['peak_vram_mib']} MiB | plim={gpu['power_limit_w']} W", flush=True)
    for c in concs:
        e2e = [cell["median_agg_tok_s"] for cell in data["cells"] if cell["concurrency"] == c]
        dec = [cell["median_stream_tok_s"] * c for cell in data["cells"] if cell["concurrency"] == c]
        ss = srv_stats.get(str(c), {})
        print(f"  {arm_name} c={c}: E2E={statistics.mean(e2e):.2f}, agg_decode={statistics.mean(dec):.2f}, acc={ss.get('mean_acc_pct')}% dl={ss.get('mean_dl_per_slot')}", flush=True)
    return data, gpu, srv_stats

def summarize_bracket(arms, gpus, srvs, a_keys, b_keys, concs):
    def agg(keys):
        out = {
            "peak_vram_mib": max(gpus[k]["peak_vram_mib"] for k in keys if gpus[k]["peak_vram_mib"] is not None),
            "power_limit_w": gpus[keys[0]]["power_limit_w"],
            "by_c": {},
        }
        for c in concs:
            c_str = str(c)
            by_wl_e2e, by_wl_dec, by_wl_stream = {}, {}, {}
            accs, dls = [], []
            for k in keys:
                if c_str in srvs[k]:
                    accs.append(srvs[k][c_str]["mean_acc_pct"])
                    dls.append(srvs[k][c_str]["mean_dl_per_slot"])
                for cell in arms[k]["cells"]:
                    if cell["concurrency"] != c:
                        continue
                    wl = cell["workload"]
                    by_wl_e2e.setdefault(wl, []).append(cell["median_agg_tok_s"])
                    by_wl_dec.setdefault(wl, []).append(cell["median_stream_tok_s"] * c)
                    by_wl_stream.setdefault(wl, []).append(cell["median_stream_tok_s"])
            wl_e2e_means = {wl: round(statistics.mean(vs), 2) for wl, vs in by_wl_e2e.items()}
            wl_dec_means = {wl: round(statistics.mean(vs), 2) for wl, vs in by_wl_dec.items()}
            e2e_mean = round(statistics.mean(wl_e2e_means.values()), 2)
            dec_mean = round(statistics.mean(wl_dec_means.values()), 2)
            stream_mean = statistics.mean(statistics.mean(vs) for vs in by_wl_stream.values())
            mean_dl = round(statistics.mean(dls), 3) if dls else 1.0
            mean_acc = round(statistics.mean(accs), 2) if accs else 0.0
            passes_s = round(stream_mean / mean_dl, 2) if mean_dl > 0 else None
            win_ms = round(1000.0 / passes_s, 3) if passes_s and passes_s > 0 else None
            out["by_c"][c_str] = {
                "e2e_mean": e2e_mean,
                "decode_mean": dec_mean,
                "mean_acc_pct": mean_acc,
                "kept_tokens_per_window_per_slot": mean_dl,
                "kept_tokens_per_window_agg": round(mean_dl * c, 2),
                "passes_per_s": passes_s,
                "decode_window_ms": win_ms,
                "by_workload_e2e": wl_e2e_means,
                "by_workload_decode": wl_dec_means,
            }
        return out
    sum_a = agg(a_keys)
    sum_b = agg(b_keys)
    deltas = {}
    for c in concs:
        c_str = str(c)
        ae, be = sum_a["by_c"][c_str]["e2e_mean"], sum_b["by_c"][c_str]["e2e_mean"]
        ad, bd = sum_a["by_c"][c_str]["decode_mean"], sum_b["by_c"][c_str]["decode_mean"]
        deltas[c_str] = {
            "e2e_pct": round((be - ae) / ae * 100.0, 2),
            "decode_pct": round((bd - ad) / ad * 100.0, 2),
        }
    return {"arm_A_6bd4e414": sum_a, "arm_B_6fea4593": sum_b, "deltas_B_vs_A": deltas}

def main():
    df2_args = ["--dflash2", DFLASH2]
    mtp_args = ["--drafter", "mtp"]

    arms, gpus, srvs = {}, {}, {}
    schedule = [
        # Bracket 1: DFlash2 c=1,4,8
        ("A1_6bd4_df2", BIN_BASE, df2_args, "dflash2", "basalt-6bd4e414-df2-t8", [1, 4, 8], 8, 131072, 3),
        ("B1_6fea_df2", BIN_CAND, df2_args, "dflash2", "basalt-6fea4593-df2-t8", [1, 4, 8], 8, 131072, 3),
        ("B2_6fea_df2", BIN_CAND, df2_args, "dflash2", "basalt-6fea4593-df2-t8", [1, 4, 8], 8, 131072, 3),
        ("A2_6bd4_df2", BIN_BASE, df2_args, "dflash2", "basalt-6bd4e414-df2-t8", [1, 4, 8], 8, 131072, 3),
        # Bracket 2: MTP c=1,4,8
        ("A1_6bd4_mtp", BIN_BASE, mtp_args, "mtp", "basalt-6bd4e414-mtp", [1, 4, 8], 8, 131072, 3),
        ("B1_6fea_mtp", BIN_CAND, mtp_args, "mtp", "basalt-6fea4593-mtp", [1, 4, 8], 8, 131072, 3),
        ("B2_6fea_mtp", BIN_CAND, mtp_args, "mtp", "basalt-6fea4593-mtp", [1, 4, 8], 8, 131072, 3),
        ("A2_6bd4_mtp", BIN_BASE, mtp_args, "mtp", "basalt-6bd4e414-mtp", [1, 4, 8], 8, 131072, 3),
        # Bracket 3: DFlash2 High-Concurrency c=32,64
        ("A1_6bd4_df2_hi", BIN_BASE, df2_args, "dflash2", "basalt-6bd4e414-df2-t8-hi", [32, 64], 64, 16384, 3),
        ("B1_6fea_df2_hi", BIN_CAND, df2_args, "dflash2", "basalt-6fea4593-df2-t8-hi", [32, 64], 64, 16384, 3),
        ("B2_6fea_df2_hi", BIN_CAND, df2_args, "dflash2", "basalt-6fea4593-df2-t8-hi", [32, 64], 64, 16384, 3),
        ("A2_6bd4_df2_hi", BIN_BASE, df2_args, "dflash2", "basalt-6bd4e414-df2-t8-hi", [32, 64], 64, 16384, 3),
    ]
    for name, bpath, args, dlab, elab, concs, mr, mc, reps in schedule:
        data, gpu, srv = run_arm(name, bpath, args, dlab, elab, concs, mr, mc, reps)
        arms[name] = data
        gpus[name] = gpu
        srvs[name] = srv

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "model_sha256": "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625",
        "dflash2_dir": DFLASH2,
        "exp_fixed": EXP_FIXED,
        "baseline_commit": "6bd4e4148035c62dc48501e44976f39dec952ab3",
        "baseline_binary": BIN_BASE,
        "baseline_sha256": "41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463",
        "candidate_commit": "6fea45931921c69e71ea48935dcafc3044f28420",
        "candidate_binary": BIN_CAND,
        "candidate_sha256": "13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05",
        "nonce_seed": "abba-v1",
        "bracket_dflash2_t8": summarize_bracket(arms, gpus, srvs, ["A1_6bd4_df2", "A2_6bd4_df2"], ["B1_6fea_df2", "B2_6fea_df2"], [1, 4, 8]),
        "bracket_mtp": summarize_bracket(arms, gpus, srvs, ["A1_6bd4_mtp", "A2_6bd4_mtp"], ["B1_6fea_mtp", "B2_6fea_mtp"], [1, 4, 8]),
        "bracket_dflash2_t8_c32_64": summarize_bracket(arms, gpus, srvs, ["A1_6bd4_df2_hi", "A2_6bd4_df2_hi"], ["B1_6fea_df2_hi", "B2_6fea_df2_hi"], [32, 64]),
        "per_run_gpu": gpus,
        "per_run_server_stats": srvs,
    }
    (OUT / "abba_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== ABBA SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
