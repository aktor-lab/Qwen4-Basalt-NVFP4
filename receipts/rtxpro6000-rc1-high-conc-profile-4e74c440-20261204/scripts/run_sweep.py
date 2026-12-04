#!/usr/bin/env python3
"""Item #102: RTX PRO 6000 Blackwell (96 GB, sm_120) high-concurrency sweep c=1..64.
RC1 4e74c440 (CAS 72cc3331...) + Official #1263 pack + RadixArk NVFP4 DFlash2 drafter.
Full residency (10240/10240 experts), --kv int8, --prompt-cache 0, --answer-room 0,
--exp a3b_down_stream_min=65,df2_max_t=8.
Runs DFlash2 (--spec 8) at c=1,4,8,16,32,64 and Plain (--spec 0) at c=1,8,16,32,64.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import contextlib, json, os, pathlib, re, signal, statistics, subprocess as sp, time, urllib.request as http
from datetime import datetime, timezone

OUT = pathlib.Path("/scratch/work/item102-pro6000-high-conc-profile/sweep")
OUT.mkdir(parents=True, exist_ok=True)

BIN_RC1 = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
REPO_DIR = "/scratch/work/optbot84/src"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
VENV_PY = "/scratch/ocr-6000-venv/bin/python"
SPEED_RECEIPT = "/scratch/work/item94-rc1-pro6000/speed_receipt_rc1.py"

EXP_FIXED = "a3b_down_stream_min=65,df2_max_t=8"
PORT = 18502
URL = f"http://127.0.0.1:{PORT}/v1"
ALIAS = "jesdga--Qwen4-35B-A3B-Basalt"

ENV = os.environ.copy()
ENV["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ENV["CUDA_VISIBLE_DEVICES"] = "0"

DONE_RE = re.compile(
    r"\[server\]\s+s(\d+)\s+done\s+pp=(\d+)/\d+c\s+[\d.]+s\s+([\d.]+)t/s\s+tg=(\d+)\s+([\d.]+)t/s(?:\s+acc=(\d+)%\s+dl=([\d.]+))?"
)
KV_RE = re.compile(r"\[server\]\s+kv\s+([\d.]+)/([\d.]+)GiB")
ENGINE_LOG_RE = re.compile(r"\[server\]\s+engine log:\s+(\S+)")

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

def sample_vram_mib():
    out = sp.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True, env=ENV
    ).strip()
    u, f = [float(x.strip()) for x in out.split(",")]
    return u, f

def parse_gpu_csv(path):
    used, free, temp, clk, pwr, util = [], [], [], [], [], []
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
            util.append(float(parts[6]))
        except ValueError:
            pass
    return {
        "peak_vram_mib": round(max(used), 1) if used else None,
        "min_free_vram_mib": round(min(free), 1) if free else None,
        "max_temp_c": round(max(temp), 1) if temp else None,
        "median_sm_mhz": round(statistics.median(clk), 1) if clk else None,
        "max_power_w": round(max(pwr), 1) if pwr else None,
        "median_gpu_util_pct": round(statistics.median(util), 1) if util else None,
    }

@contextlib.contextmanager
def serve(arm_name, spec_mode):
    wait_gpu_idle()
    cmd = [
        VENV_PY, "-m", "serve.server",
        "--engine-bin", BIN_RC1,
        "--model", MODEL,
        "--alias", ALIAS,
        "--port", str(PORT),
        "--max-running", "64",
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
    if spec_mode == "dflash2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]

    (OUT / f"{arm_name}.cmd.json").write_text(json.dumps(cmd, indent=2))
    srv_log = OUT / f"{arm_name}.server.log"
    with srv_log.open("w") as sf:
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
                    if "weights  loaded" in txt:
                        ready = True
                        break
                except OSError:
                    pass
                time.sleep(1)
            if not ready:
                raise RuntimeError(f"Server {arm_name} timeout:\n" + srv_log.read_text()[-2000:])
            time.sleep(1.5)
            yield srv_log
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
            wait_gpu_idle()

def parse_log_slice(txt):
    rows = []
    for m in DONE_RE.finditer(txt):
        slot, pp, pp_tps, tg, tg_tps, acc, dl = m.groups()
        tg_i = int(tg)
        if tg_i < 16:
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
    return rows

def run_arm(arm_name, spec_mode, concs):
    summary = {"arm": arm_name, "spec_mode": spec_mode, "concs": {}}
    with serve(arm_name, spec_mode) as srv_log:
        loaded_used, loaded_free = sample_vram_mib()
        startup_txt = srv_log.read_text()
        kv_m = KV_RE.search(startup_txt)
        eng_m = ENGINE_LOG_RE.search(startup_txt)
        summary["loaded_vram_mib"] = loaded_used
        summary["loaded_free_mib"] = loaded_free
        summary["startup_kv_gib"] = [float(kv_m.group(1)), float(kv_m.group(2))] if kv_m else None
        summary["engine_log_path"] = eng_m.group(1) if eng_m else None
        kv_str = summary["startup_kv_gib"]
        print(f"[{arm_name}] loaded VRAM={loaded_used:.0f} MiB (free={loaded_free:.0f} MiB) kv={kv_str}", flush=True)

        for c in concs:
            cell_tag = f"{arm_name}_c{c}"
            out_json = OUT / f"{cell_tag}.receipt.json"
            gpu_csv = OUT / f"{cell_tag}.gpu.csv"
            log_offset = len(srv_log.read_text())
            eng_offset = 0
            eng_path = pathlib.Path(summary["engine_log_path"]) if summary["engine_log_path"] else None
            if eng_path and eng_path.exists():
                eng_offset = eng_path.stat().st_size

            print(f"  [{cell_tag}] starting c={c} (ctx=8192, code/prose/structured, reps=2)...", flush=True)
            t0 = time.time()
            with gpu_csv.open("w") as gf:
                mon = sp.Popen(
                    ["nvidia-smi", "-i", "0",
                     "--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,clocks.sm,power.draw,utilization.gpu",
                     "--format=csv,noheader,nounits", "-lms", "250"],
                    stdout=gf, env=ENV
                )
                try:
                    cmd = [
                        VENV_PY, SPEED_RECEIPT,
                        "--base-url", URL,
                        "--model", ALIAS,
                        "--engine", f"basalt-rc1-4e74c440-{spec_mode}",
                        "--quant", "nvfp4",
                        "--card", "rtxpro6000",
                        "--drafter", spec_mode,
                        "--contexts", "8192",
                        "--concurrency", str(c),
                        "--workloads", "code,prose,structured",
                        "--reps", "2",
                        "--max-tokens", "256",
                        "--temperature", "0",
                        "--calibrate-prompts",
                        "--nonce-seed", "item102-pro6000-v1",
                        "--out", str(out_json),
                    ]
                    sp.run(cmd, check=True, env=ENV)
                finally:
                    mon.terminate()
                    try:
                        mon.wait(timeout=5)
                    except sp.TimeoutExpired:
                        mon.kill()
                        mon.wait()

            gpu_stats = parse_gpu_csv(gpu_csv)
            srv_slice = srv_log.read_text()[log_offset:]
            srv_rows = parse_log_slice(srv_slice)
            eng_slice = ""
            if eng_path and eng_path.exists():
                with eng_path.open("rb") as ef:
                    ef.seek(eng_offset)
                    eng_slice = ef.read().decode("utf-8", errors="replace")
            (OUT / f"{cell_tag}.engine.slice.log").write_text(eng_slice)

            round_groups = re.findall(r"basalt batch: round groups:\s*(.+)", eng_slice)
            ms_win_matches = re.findall(r"([\d.]+)\s*ms/win", eng_slice)
            receipt = json.loads(out_json.read_text())
            cells = receipt["cells"]

            agg_dec_warm = statistics.mean(x["warm_agg_decode_tok_s"] for x in cells)
            agg_dec_cold = statistics.mean(x["cold_agg_decode_tok_s"] for x in cells)
            agg_e2e_warm = statistics.mean(x["warm_agg_tok_s"] for x in cells)
            agg_e2e_cold = statistics.mean(x["cold_agg_tok_s"] for x in cells)
            stream_warm = statistics.mean(x["warm_stream_tok_s"] for x in cells)
            ttft_warm = statistics.mean(x["warm_ttft_s"] for x in cells)
            pp_warm = statistics.mean(x["warm_prefill_tok_s"] for x in cells)

            accs = [r["acc_pct"] for r in srv_rows if r["acc_pct"] is not None]
            dls = [r["dl"] for r in srv_rows if r["dl"] is not None]
            mean_acc = round(statistics.mean(accs), 2) if accs else None
            mean_dl = round(statistics.mean(dls), 3) if dls else None
            eff_dl = mean_dl if mean_dl else 1.0
            est_ms_per_win = round(1000.0 * c * eff_dl / agg_dec_warm, 2) if agg_dec_warm > 0 else None

            peak_vram = gpu_stats["peak_vram_mib"]
            kv_delta_mib = round(peak_vram - loaded_used, 1) if peak_vram else None
            wall_s = round(time.time() - t0, 1)

            summary["concs"][str(c)] = {
                "c": c,
                "wall_s": wall_s,
                "warm_agg_decode_tok_s": round(agg_dec_warm, 2),
                "cold_agg_decode_tok_s": round(agg_dec_cold, 2),
                "warm_agg_e2e_tok_s": round(agg_e2e_warm, 2),
                "cold_agg_e2e_tok_s": round(agg_e2e_cold, 2),
                "warm_stream_tok_s": round(stream_warm, 2),
                "warm_ttft_s": round(ttft_warm, 3),
                "warm_prefill_tok_s": round(pp_warm, 1),
                "mean_acc_pct": mean_acc,
                "mean_dl": mean_dl,
                "est_ms_per_window": est_ms_per_win,
                "peak_vram_mib": peak_vram,
                "kv_delta_vram_mib": kv_delta_mib,
                "min_free_vram_mib": gpu_stats["min_free_vram_mib"],
                "median_sm_mhz": gpu_stats["median_sm_mhz"],
                "max_power_w": gpu_stats["max_power_w"],
                "max_temp_c": gpu_stats["max_temp_c"],
                "median_gpu_util_pct": gpu_stats["median_gpu_util_pct"],
                "n_srv_requests": len(srv_rows),
                "round_groups_tail": round_groups[-3:] if round_groups else [],
                "ms_win_samples": [float(x) for x in ms_win_matches[-10:]],
                "by_workload": {
                    x["workload"]: {
                        "warm_agg_decode_tok_s": x["warm_agg_decode_tok_s"],
                        "warm_agg_e2e_tok_s": x["warm_agg_tok_s"],
                        "warm_stream_tok_s": x["warm_stream_tok_s"],
                        "warm_ttft_s": x["warm_ttft_s"],
                    } for x in cells
                },
            }
            print(
                f"  [{cell_tag}] DONE in {wall_s}s | "
                f"pure_dec={agg_dec_warm:.1f} t/s | e2e={agg_e2e_warm:.1f} t/s | "
                f"stream={stream_warm:.1f} t/s | ttft={ttft_warm:.2f}s | "
                f"acc={mean_acc}% dl={mean_dl} ms/win={est_ms_per_win} | "
                f"peak_vram={peak_vram} MiB (+{kv_delta_mib} MiB)",
                flush=True
            )
    return summary

def main():
    t0 = time.time()
    out = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "gpu": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, sm_120)",
        "commit": "4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        "artifact_sha256": "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a",
        "model_pack": "jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt",
        "drafter": "RadixArk--Qwen4-35B-A3B-Dflash2",
        "flags": "--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --exp a3b_down_stream_min=65,df2_max_t=8",
        "arms": {},
    }
    out["arms"]["dflash2"] = run_arm("rc1_dflash2", "dflash2", [1, 4, 8, 16, 32, 64])
    (OUT / "sweep_summary.json").write_text(json.dumps(out, indent=2))
    out["arms"]["plain"] = run_arm("rc1_plain", "plain", [1, 8, 16, 32, 64])
    out["total_wall_s"] = round(time.time() - t0, 1)
    (OUT / "sweep_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\nALL SWEEP DONE in {out['total_wall_s']}s -> {OUT / 'sweep_summary.json'}", flush=True)

if __name__ == "__main__":
    main()
