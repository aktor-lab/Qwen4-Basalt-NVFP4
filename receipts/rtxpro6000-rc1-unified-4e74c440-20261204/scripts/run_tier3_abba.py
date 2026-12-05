#!/usr/bin/env python3
"""Item #94 Tier-3 Cold ABBA (base/RC/RC/base) at 8K c=1,4,8 on RTX PRO 6000 Blackwell (RTX PRO 6000 box).
Candidate RC1: 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc (SHA256 72cc3331...)
Baseline:      1a4c7f073aabe5f684a9faf156c2b479f0999675 (SHA256 0c1c45f4...)
Reports cold (rep 0) and warm-steady (reps 1..2) separately.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import contextlib, json, os, pathlib, re, signal, statistics, subprocess as sp, time, urllib.request as http
from datetime import datetime, timezone

OUT = pathlib.Path("/scratch/work/item94-rc1-pro6000/tier3_abba")
OUT.mkdir(parents=True, exist_ok=True)

BIN_BASE = "/scratch/cas/0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be/basalt"
BIN_RC1  = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
REPO_DIR = "/scratch/work/optbot84/src"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
VENV_PY = "/scratch/ocr-6000-venv/bin/python"
SPEED_RECEIPT = "/scratch/work/item94-rc1-pro6000/speed_receipt_rc1.py"

EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8"
PORT = 18494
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
def serve(arm_name, bin_path):
    wait_gpu_idle()
    cmd = [
        VENV_PY, "-m", "serve.server",
        "--engine-bin", bin_path,
        "--model", MODEL,
        "--alias", ALIAS,
        "--port", str(PORT),
        "--max-running", "8",
        "--spec", "8",
        "--dflash2", DFLASH2,
        "--max-context", "131072",
        "--kv", "int8",
        "--ple-io", "direct",
        "--expert-cache", "10240",
        "--expert-profile", PROFILE,
        "--resident-experts",
        "--adapt-swaps", "0",
        "--peer-adapt-swaps", "0",
        "--prompt-cache", "0",
        "--answer-room", "0",
        "--suffix-draft", "0",
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--decode-timing",
        "--exp", EXP_FIXED,
    ]
    (OUT / f"{arm_name}.cmd.json").write_text(json.dumps(cmd, indent=2))
    srv_log = OUT / f"{arm_name}.server.log"
    gpu_csv = OUT / f"{arm_name}.gpu.csv"
    with srv_log.open("w") as sf, gpu_csv.open("w") as gf:
        mon = sp.Popen(
            ["nvidia-smi", "-i", "0",
             "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,power.limit",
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
            time.sleep(1.5)
            yield srv_log, gpu_csv
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except sp.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            mon.terminate()
            try:
                mon.wait(timeout=5)
            except sp.TimeoutExpired:
                mon.kill()
                mon.wait()
            wait_gpu_idle()

def parse_gpu_csv(path):
    used, free, temp, clk, pwr, plim = [], [], [], [], [], []
    for line in path.read_text().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            used.append(float(parts[1]))
            free.append(float(parts[2]))
            temp.append(float(parts[3]))
            clk.append(float(parts[4]))
            pwr.append(float(parts[5]))
            plim.append(float(parts[6]))
        except ValueError:
            pass
    return {
        "peak_vram_mib": round(max(used), 1) if used else None,
        "min_free_vram_mib": round(min(free), 1) if free else None,
        "max_temp_c": round(max(temp), 1) if temp else None,
        "median_sm_mhz": round(statistics.median(clk), 1) if clk else None,
        "max_power_w": round(max(pwr), 1) if pwr else None,
        "power_limit_w": round(statistics.median(plim), 1) if plim else None,
    }

def parse_server_log(path):
    txt = path.read_text()
    rows = []
    for m in DONE_RE.finditer(txt):
        slot, pp, pp_tps, tg, tg_tps, acc, dl = m.groups()
        tg_i = int(tg)
        if tg_i < 16:  # skip 1-token calibration probes
            continue
        rows.append({
            "slot": int(slot),
            "pp": int(pp),
            "pp_tps": float(pp_tps),
            "tg": tg_i,
            "tg_tps": float(tg_tps),
            "acc_pct": float(acc) if acc is not None else None,
            "dl": float(dl) if dl is not None else None,
        })
    slots_seen = sorted(set(r["slot"] for r in rows))
    prefilled = re.findall(r"pre-filled (\d+) of (\d+) slots", txt)
    return {
        "n_timed_requests": len(rows),
        "slots_seen": slots_seen,
        "expert_prefilled": list(prefilled[0]) if prefilled else None,
        "requests": rows,
    }

def run_arm(arm_name, bin_path, engine_label):
    out_json = OUT / f"{arm_name}.receipt.json"
    gpu_json = OUT / f"{arm_name}.gpu.json"
    srv_json = OUT / f"{arm_name}.srv.json"
    if out_json.exists() and gpu_json.exists() and srv_json.exists():
        print(f"  [cached] {arm_name}", flush=True)
        return json.loads(out_json.read_text()), json.loads(gpu_json.read_text()), json.loads(srv_json.read_text())
    print(f"=== Running cold arm {arm_name} ({engine_label}) ===", flush=True)
    t0 = time.time()
    with serve(arm_name, bin_path) as (srv_log, gpu_csv):
        cmd = [
            VENV_PY, SPEED_RECEIPT,
            "--base-url", URL,
            "--model", ALIAS,
            "--engine", engine_label,
            "--quant", "nvfp4",
            "--card", "rtxpro6000",
            "--drafter", "dflash2",
            "--contexts", "8192",
            "--concurrency", "1,4,8",
            "--workloads", "code,prose,structured",
            "--reps", "3",
            "--max-tokens", "256",
            "--temperature", "0",
            "--calibrate-prompts",
            "--nonce-seed", "rc1-abba-v1",
            "--out", str(out_json),
        ]
        sp.run(cmd, check=True, env=ENV)
    gpu_stats = parse_gpu_csv(gpu_csv)
    srv_stats = parse_server_log(srv_log)
    gpu_json.write_text(json.dumps(gpu_stats, indent=2))
    srv_json.write_text(json.dumps(srv_stats, indent=2))
    print(f"  [done] {arm_name} in {time.time()-t0:.1f}s | peak_vram={gpu_stats['peak_vram_mib']} MiB | min_free={gpu_stats['min_free_vram_mib']} MiB | slots={srv_stats['slots_seen']}", flush=True)
    return json.loads(out_json.read_text()), gpu_stats, srv_stats

def summarize_arm_pair(arm_names, arms, gpus, srvs):
    # Separate cold (rep 0) and warm-steady (reps 1..2) across workloads for each c in [1, 4, 8]
    out = {"by_c": {}, "peak_vram_mib": max(gpus[a]["peak_vram_mib"] for a in arm_names),
           "min_free_vram_mib": min(gpus[a]["min_free_vram_mib"] for a in arm_names)}
    # Group server log requests by (c) in order: for each workload (3), for each c in [1,4,8], 3 reps * c requests
    # Order in speed_receipt.py: for ctx in [8192]: for wl in [code,prose,structured]: for c in [1,4,8]: for rep in 0..2: c requests
    by_c_dl_cold, by_c_acc_cold = {1: [], 4: [], 8: []}, {1: [], 4: [], 8: []}
    by_c_dl_warm, by_c_acc_warm = {1: [], 4: [], 8: []}, {1: [], 4: [], 8: []}
    for a in arm_names:
        reqs = srvs[a]["requests"]
        idx = 0
        for _wl in range(3):
            for c in [1, 4, 8]:
                for rep in range(3):
                    chunk = reqs[idx:idx+c]
                    idx += c
                    for r in chunk:
                        if r["dl"] is not None:
                            (by_c_dl_cold if rep == 0 else by_c_dl_warm)[c].append(r["dl"])
                        if r["acc_pct"] is not None:
                            (by_c_acc_cold if rep == 0 else by_c_acc_warm)[c].append(r["acc_pct"])

    for c in [1, 4, 8]:
        c_str = str(c)
        cold_e2e, cold_dec, cold_str, cold_ttft, cold_pp = [], [], [], [], []
        warm_e2e, warm_dec, warm_str, warm_ttft, warm_pp = [], [], [], [], []
        med_e2e, med_dec = [], []
        for a in arm_names:
            for cell in arms[a]["cells"]:
                if cell["concurrency"] != c:
                    continue
                cold_e2e.append(cell["cold_agg_tok_s"])
                cold_dec.append(cell["cold_agg_decode_tok_s"])
                cold_str.append(cell["cold_stream_tok_s"])
                cold_ttft.append(cell["cold_ttft_s"])
                cold_pp.append(cell["cold_prefill_tok_s"])
                warm_e2e.append(cell["warm_agg_tok_s"])
                warm_dec.append(cell["warm_agg_decode_tok_s"])
                warm_str.append(cell["warm_stream_tok_s"])
                warm_ttft.append(cell["warm_ttft_s"])
                warm_pp.append(cell["warm_prefill_tok_s"])
                med_e2e.append(cell["median_agg_tok_s"])
                med_dec.append(cell["median_agg_decode_tok_s"])
        def pack(e2e_l, dec_l, str_l, ttft_l, pp_l, dl_l, acc_l):
            s_mean = statistics.mean(str_l)
            dl_mean = statistics.mean(dl_l) if dl_l else 1.0
            passes_s = s_mean / dl_mean if dl_mean > 0 else None
            win_ms = 1000.0 / passes_s if passes_s and passes_s > 0 else None
            return {
                "agg_decode_tok_s": round(statistics.mean(dec_l), 2),
                "agg_e2e_tok_s": round(statistics.mean(e2e_l), 2),
                "stream_decode_tok_s": round(s_mean, 2),
                "ttft_s": round(statistics.mean(ttft_l), 3),
                "prefill_tok_s": round(statistics.mean(pp_l), 1),
                "acceptance_pct": round(statistics.mean(acc_l), 2) if acc_l else None,
                "kept_tokens_per_window_per_slot": round(dl_mean, 3),
                "kept_tokens_per_window_agg": round(dl_mean * c, 2),
                "passes_per_s": round(passes_s, 2) if passes_s else None,
                "ms_per_window": round(win_ms, 3) if win_ms else None,
            }
        out["by_c"][c_str] = {
            "cold": pack(cold_e2e, cold_dec, cold_str, cold_ttft, cold_pp, by_c_dl_cold[c], by_c_acc_cold[c]),
            "warm_steady": pack(warm_e2e, warm_dec, warm_str, warm_ttft, warm_pp, by_c_dl_warm[c], by_c_acc_warm[c]),
            "overall_median_mean_e2e": round(statistics.mean(med_e2e), 2),
            "overall_median_mean_decode": round(statistics.mean(med_dec), 2),
        }
    return out

def main():
    schedule = [
        ("A1_base_1a4c", BIN_BASE, "basalt-1a4c7f07-df2-t8"),
        ("B1_rc1_4e74",  BIN_RC1,  "basalt-4e74c440-df2-t8"),
        ("B2_rc1_4e74",  BIN_RC1,  "basalt-4e74c440-df2-t8"),
        ("A2_base_1a4c", BIN_BASE, "basalt-1a4c7f07-df2-t8"),
    ]
    arms, gpus, srvs = {}, {}, {}
    for name, bpath, elab in schedule:
        arms[name], gpus[name], srvs[name] = run_arm(name, bpath, elab)

    sum_base = summarize_arm_pair(["A1_base_1a4c", "A2_base_1a4c"], arms, gpus, srvs)
    sum_rc1  = summarize_arm_pair(["B1_rc1_4e74", "B2_rc1_4e74"], arms, gpus, srvs)
    deltas = {}
    for c_str in ["1", "4", "8"]:
        deltas[c_str] = {}
        for phase in ["cold", "warm_steady"]:
            bd = sum_base["by_c"][c_str][phase]["agg_decode_tok_s"]
            rd = sum_rc1["by_c"][c_str][phase]["agg_decode_tok_s"]
            be = sum_base["by_c"][c_str][phase]["agg_e2e_tok_s"]
            re_ = sum_rc1["by_c"][c_str][phase]["agg_e2e_tok_s"]
            deltas[c_str][phase] = {
                "agg_decode_pct": round((rd - bd) / bd * 100.0, 2),
                "agg_e2e_pct": round((re_ - be) / be * 100.0, 2),
            }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "card": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, sm_120)",
        "model": MODEL,
        "model_sha256": "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625",
        "dflash2_dir": DFLASH2,
        "dflash2_sha256": "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
        "exp_fixed": EXP_FIXED,
        "baseline_commit": "1a4c7f073aabe5f684a9faf156c2b479f0999675",
        "baseline_sha256": "0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be",
        "rc1_commit": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        "rc1_sha256": "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a",
        "arm_A_base_1a4c7f07": sum_base,
        "arm_B_rc1_4e74c440": sum_rc1,
        "deltas_RC1_vs_base": deltas,
        "per_run_gpu": gpus,
    }
    (OUT / "abba_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== TIER-3 COLD ABBA SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
