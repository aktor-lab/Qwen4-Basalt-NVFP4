# Internal run — Strike #1 (62efa29d) cross-arch on GB10 DGX Spark #1 (sm_121a)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Verdict: PASS / KEEP-compatible on sm_121 (exact, no regression) — not a ≥+5% breakthrough on GB10.**

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

| | |
|---|---|
| Candidate (B) | `private lab engine` `neon/sm120-c1-decode-fusion` @ `62efa29daa75f19cee7ca64c5e4896ee6bc0cf24`, sm_121a CAS `af003978a01a1fc3…` |
| Baseline (A) | RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, sm_121a CAS `481a9b54e5c0b06d…` |
| Hardware | NVIDIA GB10 DGX Spark (DGX Spark #1), 48 SM, 121 GiB unified, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) |
| Model | Qwen4-35B-A3B NVFP4 (.basalt), full residency `--expert-cache 10240` (40×256) |
| Flags (both) | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`; DF2 arms `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`; Plain arms `--spec 0` |
| Workload | 8192-token calibrated prompts (8198–8219 actual), code/prose/structured, 400 max tokens, temp 0, 3 reps; prefill skipped per owner directive |
| Guard | every engine/server under `guard.py` → `memguard.sh` 2.5 GiB soft / 4 s / 1.0 GiB hard; 0 guard kills, min MemAvailable ≥ 68.1 GiB |

## Tier-0 (build gate)

- Built on DGX Spark #1 Grace cores 12–19, `CUDACXX=/usr/local/cuda/bin/nvcc`, `BASALT_MODELS=qwen4exp`, `CMAKE_CUDA_ARCHITECTURES=121a-real`, `~/qwen4-ccache`.
- ptxas diff vs RC1 (`tier0/tier0_ptxas_diff_vs_4e74c440.json`): **passed** — 0 new/increased stack or spill records, spill/stack totals identical (37,036 B stores / 83,128 B loads / 20,472 B stack), max static SMEM 48,128 B (limit 101,376 B). +4 kernels: `combine4_pdl_kernel<8|10, false|true>`; `combine` gained the shared-gate argument.
- CPU CTest (`ctest -L cpu`): **106/106 passed** (`tier0/ctest.out`).

## Parity (exact greedy token IDs, engine-direct, 8192-token prompts, 256 tok/slot)

| Mode | A/B (A1 vs B1) | A/B (A2 vs B2) | A/A | B/B |
|---|---|---|---|---|
| DFlash2 `--spec 8` c=1/4/8 | exact | exact | exact | exact |
| Plain `--spec 0` c=1/4/8 | exact | exact | exact | exact |

3,110 tokens compared per comparison (c=1 256, c=4 915, c=8 1,939), 0 mismatched slots in all 8 comparisons (`raw/parity/*.json`).

## Performance — cold A→B→A (`gpu_run.py --profile iterate`), A = mean(A1, A2)

### c=1

| Cell | A1 | B1 | A2 | A mean → B | Δ |
|---|---|---|---|---|---|
| DF2 decode tok/s | 105.37 | 106.16 | 106.94 | 106.16 → 106.16 | **0.00%** (A/A spread 1.5%) |
| DF2 E2E tok/s | 68.81 | 69.09 | 69.48 | 69.15 → 69.09 | −0.08% |
| DF2 ms/window (1000/step-rate) | 24.63 | 24.51 | 25.19 | 24.91 → 24.51 | **−0.40 ms (−1.6%)** |
| DF2 tokens/window | 2.56 | 2.57 | 2.69 | 2.63 → 2.57 | acceptance noise offsets the window saving |
| Plain decode tok/s | 68.69 | 69.83 | 68.59 | 68.64 → 69.83 | **+1.73%** (A/A spread 0.15%) |
| Plain ms/token | 14.56 | 14.32 | 14.58 | 14.57 → 14.32 | **−0.25 ms** |
| Plain E2E tok/s | 51.15 | 51.64 | 51.01 | 51.08 → 51.64 | +1.10% |

### c=8 (regression gate)

| Cell | A1 | B1 | A2 | A mean → B | Δ |
|---|---|---|---|---|---|
| DF2 E2E agg tok/s | 107.89 | 108.86 | 107.34 | 107.62 → 108.86 | +1.16% |
| DF2 stream tok/s | 29.47 | 30.09 | 29.25 | 29.36 → 30.09 | +2.49% |
| DF2 engine ms/window | 33.95 | 33.03 | 34.01 | 33.98 → 33.03 | **−2.8%** |
| DF2 engine agg tok/s | 235.7 | 242.0 | 235.1 | 235.4 → 242.0 | +2.8% |
| Plain E2E agg tok/s | 106.16 | 107.79 | 106.23 | 106.20 → 107.79 | +1.50% |
| Plain stream tok/s | 28.08 | 29.25 | 28.40 | 28.24 → 29.25 | +3.58% |
| Plain engine ms/window | 34.97 | 33.92 | 34.42 | 34.70 → 33.92 | −2.2% |
| Plain engine agg tok/s | 227.9 | 234.9 | 231.9 | 229.9 → 234.9 | +2.2% |

The c=8 harness metric `agg_decode` has a two-peak spread across reps (~113 vs 125–160 tok/s from staggered stream finishes, in A and B alike; see `rep_agg_decode_tok_s` in `raw/*/receipt.json`). The Plain c=8 `agg_decode` median of +7.7% (113.5 → 122.2) is that artefact, not a clean cell. Engine-side window timing (−2.2%) and E2E (+1.5%) are the clean c=8 signals.

**Breakthrough check (≥ +5% on a clean cell): none.** Best clean cells: c=8 DF2 engine window −2.8% / stream +2.5%, c=8 Plain stream +3.6%, c=1 Plain decode +1.7%.

## Interpretation

- On sm_121 the fusions are exact and every cell is neutral or better. The gains are about half of what PRO 4500 internal run showed (DF2 c=1 +4.4% pooled / +5.6% HTTP, Plain c=1 +2.5%, c=8 +2.95%/+1.08%).
- GB10 is LPDDR5X bandwidth-bound (~273 GB/s) with ~25 ms DF2 windows, so cutting ~160 launches per window (~0.4 ms) is a ~1.6% window saving. On the PRO 4500 the windows are shorter and launch overhead is a larger fraction. Pillar 3 (k_mid T=5..8, ≥160 SM) is inactive on the 48-SM GB10, as expected.
- DF2 c=1 tok/s is flat because A2 drew a higher accept length (2.69 vs 2.56/2.57 tok/window). Time per window, which does not depend on acceptance, improves 1.6%.
- nsys traced graphs at graph level, so its kernel counts (3,754 in both A and B for the c=1 128-token profile) cannot show the in-graph launch reduction. Total GPU kernel time went 1.958 s → 1.934 s (−1.2%) (`raw/prof/*_cuda_gpu_kern_sum.csv`).

## Layout

- `harness/` — build.sh, main.sh, arm.sh, run_arm.py, parity.py, cmp.py, analyze.py, speed_receipt.py
- `tier0/` — ptxas diff JSON, CTest output, build status, build log (gz)
- `raw/` — per-arm receipts, server logs, engine window extracts (gz), guard/telemetry, parity IDs and comparisons, nsys kernel summaries, main.out
- `summary.json` — analyze.py output for all six arms
