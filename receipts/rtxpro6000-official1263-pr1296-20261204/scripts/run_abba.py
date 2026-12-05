#!/usr/bin/env python3
"""Item #42 Step 3: Cold bracketed ABBA on RTX PRO 6000 Blackwell (RTX PRO 6000 box) using official #1263 pack.
Compares:
  Arm A: cafda9ea + --drafter mtp
  Arm B: cafda9ea + --dflash2 /data/hf/RadixArk--Qwen4-35B-A3B-Dflash2 --dflash2-features hc_block_input --exp df2_max_t=40
at 8192 context, c=1,4,8 (code, prose, structured), 3 reps x 400 tokens, --calibrate-prompts, --prompt-cache 0, --answer-room 0.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import contextlib, json, os, pathlib, signal, statistics, subprocess as sp, time, urllib.request as http
from datetime import datetime, timezone

OUT = pathlib.Path("/scratch/work/item42-official1263-pack/abba")
OUT.mkdir(parents=True, exist_ok=True)

BIN_CAFD = "/scratch/cas/6d05daaaea2678cffb1ac85007129c6f8f1bea103e5b27f7b0c736b3b17a47ff/basalt"
REPO_DIR = "/scratch/work/basalt-1263-pr1296/repo"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/basalt-1263-pr1296/repo/data/profiles/qwen4exp-40x256.prof"
VENV_PY = "/scratch/ocr-6000-venv/bin/python"
SPEED_RECEIPT = "/scratch/work/wave6-carbon2-pro6000/qwen4/bench/speed_receipt.py"

PORT = 18442
URL = f"http://127.0.0.1:{PORT}/v1"
ALIAS = "jesdga--Qwen4-35B-A3B-Basalt"

ENV = os.environ.copy()
ENV["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
ENV["CUDA_VISIBLE_DEVICES"] = "0"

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
def serve(arm_name, extra_args):
    wait_gpu_idle()
    cmd = [
        VENV_PY, "-m", "serve.server",
        "--engine-bin", BIN_CAFD,
        "--model", MODEL,
        "--alias", ALIAS,
        "--port", str(PORT),
        "--max-running", "8",
        "--spec", "8",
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
        "--ram-reserve-mib", "4096",
        "--vram-reserve-mib", "6200",
        "--pool-workers", "4",
        "--prefill-cpu-share", "0",
        "--decode-timing",
    ] + extra_args
    (OUT / f"{arm_name}.cmd.json").write_text(json.dumps(cmd, indent=2))
    srv_log = OUT / f"{arm_name}.server.log"
    gpu_csv = OUT / f"{arm_name}.gpu.csv"
    with srv_log.open("w") as sf, gpu_csv.open("w") as gf:
        mon = sp.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,power.draw",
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

def peak_vram_from_csv(csv_path):
    vals = []
    for line in csv_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            try:
                vals.append(float(parts[1]))
            except ValueError:
                pass
    return max(vals) if vals else None

def run_arm(arm_name, extra_args, drafter_label, engine_label):
    out_json = OUT / f"{arm_name}.receipt.json"
    print(f"=== ARM {arm_name} ({engine_label}, drafter={drafter_label}) ===", flush=True)
    t0 = time.time()
    with serve(arm_name, extra_args):
        cmd = [
            VENV_PY, SPEED_RECEIPT,
            "--base-url", URL,
            "--model", ALIAS,
            "--engine", engine_label,
            "--quant", "nvfp4",
            "--card", "rtxpro6000",
            "--drafter", drafter_label,
            "--contexts", "8192",
            "--concurrency", "1,4,8",
            "--workloads", "code,prose,structured",
            "--reps", "3",
            "--max-tokens", "400",
            "--temperature", "0.0",
            "--calibrate-prompts",
            "--out", str(out_json),
        ]
        p = sp.run(cmd, cwd=REPO_DIR, env=ENV, capture_output=True, text=True, timeout=900)
        (OUT / f"{arm_name}.harness.log").write_text(p.stdout + "\n---STDERR---\n" + p.stderr)
        if p.returncode != 0:
            raise RuntimeError(f"speed_receipt failed on {arm_name}:\n{p.stdout[-1500:]}\n{p.stderr[-1500:]}")
    data = json.loads(out_json.read_text())
    pv = peak_vram_from_csv(OUT / f"{arm_name}.gpu.csv")
    print(f"  {arm_name} finished in {time.time()-t0:.1f}s | peak_vram={pv:.0f} MiB", flush=True)
    for c in (1, 4, 8):
        e2e = [cell["median_agg_tok_s"] for cell in data["cells"] if cell["concurrency"] == c]
        dec = [cell["median_stream_tok_s"] * c for cell in data["cells"] if cell["concurrency"] == c]
        print(f"  {arm_name} c={c}: E2E={statistics.mean(e2e):.2f} ({[round(x,2) for x in e2e]}), pure_decode={statistics.mean(dec):.2f} ({[round(x,2) for x in dec]})", flush=True)
    return data, pv

def main():
    mtp_args = ["--drafter", "mtp"]
    df2_args = ["--dflash2", DFLASH2, "--dflash2-features", "hc_block_input", "--exp", "df2_max_t=40"]

    arms = {}
    vrams = {}
    for name, args, dlab, elab in [
        ("A1_mtp", mtp_args, "mtp", "basalt-cafda9ea-mtp"),
        ("B1_df2_hc_block_input", df2_args, "dflash2", "basalt-cafda9ea-df2-hc-block-input-t40"),
        ("B2_df2_hc_block_input", df2_args, "dflash2", "basalt-cafda9ea-df2-hc-block-input-t40"),
        ("A2_mtp", mtp_args, "mtp", "basalt-cafda9ea-mtp"),
    ]:
        data, pv = run_arm(name, args, dlab, elab)
        arms[name] = data
        vrams[name] = pv

    def summarize(keys):
        out = {"peak_vram_mib": max(vrams[k] for k in keys if vrams[k] is not None), "by_c": {}}
        for c in (1, 4, 8):
            by_wl_e2e, by_wl_dec = {}, {}
            for k in keys:
                for cell in arms[k]["cells"]:
                    if cell["concurrency"] != c:
                        continue
                    wl = cell["workload"]
                    by_wl_e2e.setdefault(wl, []).append(cell["median_agg_tok_s"])
                    by_wl_dec.setdefault(wl, []).append(cell["median_stream_tok_s"] * c)
            wl_e2e_means = {wl: round(statistics.mean(vs), 2) for wl, vs in by_wl_e2e.items()}
            wl_dec_means = {wl: round(statistics.mean(vs), 2) for wl, vs in by_wl_dec.items()}
            out["by_c"][str(c)] = {
                "e2e_mean": round(statistics.mean(wl_e2e_means.values()), 2),
                "decode_mean": round(statistics.mean(wl_dec_means.values()), 2),
                "by_workload_e2e": wl_e2e_means,
                "by_workload_decode": wl_dec_means,
            }
        return out

    sum_a = summarize(["A1_mtp", "A2_mtp"])
    sum_b = summarize(["B1_df2_hc_block_input", "B2_df2_hc_block_input"])
    deltas = {}
    for c in ("1", "4", "8"):
        ae, be = sum_a["by_c"][c]["e2e_mean"], sum_b["by_c"][c]["e2e_mean"]
        ad, bd = sum_a["by_c"][c]["decode_mean"], sum_b["by_c"][c]["decode_mean"]
        deltas[c] = {
            "e2e_pct": round((be - ae) / ae * 100.0, 2),
            "decode_pct": round((bd - ad) / ad * 100.0, 2),
        }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "model_sha256": "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625",
        "binary": BIN_CAFD,
        "commit": "cafda9ea56127a664ef0a5ce0e107d704d27fbea",
        "arm_A_mtp": sum_a,
        "arm_B_df2_hc_block_input_t40": sum_b,
        "deltas_B_vs_A": deltas,
        "per_run_peak_vram_mib": vrams,
    }
    (OUT / "abba_summary.json").write_text(json.dumps(summary, indent=2))
    print("=== ABBA SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
