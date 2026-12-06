# GB10 (DGX Spark #1, sm_121a): NVFP4 DFlash2 2-bit draft head screen `02399f7b`, `--exp df2_nvfp4_head_screen=1` vs `=0` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

**Verdict: PASS (CONDITIONAL). The screen is exact and runs on the card path, and it saves 124.7 MiB of drafter memory. Throughput is neutral. Not a breakthrough.**

- Tier-0 passes and the CPU CTest (`df2_head_screen_cpu_test`) passes.
- Parity is exact. Greedy token IDs for screen=1 and screen=0 match at c = 1, 4 and 8, under both DFlash2 and spec-0. The screen=0 A/A check also reproduces.
- **The 2-bit screen runs on the production `--dflash2 <RadixArk dir>` path.** This is the fix for internal run, which never reached that path.
  - The engine log reports `DFlash 2 2-bit head screen + scratch ready (total 594.47 MiB)`, against `NVFP4 head … 719.18 MiB`. That is **−124.71 MiB**.
  - nsys shows `q4df2_head_screen_pack_kernel<true>` (q80p layout) running once at bind. The screen=0 run has no such kernel.
- Cold A→B→A results are all within the A/A noise band:
  - E2E aggregate tok/s: −1.4% / +0.2% / +0.5% at c = 1 / 4 / 8.
  - c=1 draft+verify window: 24.42 → 24.27 ms (−0.6%). The expected saving was about 0.45 ms per step, and it does not show at the window level.
- **Breakthrough (≥ +5%): no.** The flag is a safe, default-off way to save VRAM. It is not a speed lever on GB10.

| | |
|---|---|
| Card / lane | DGX Spark #1 (DGX Spark GB10, sm_121a, 121 GiB unified) |
| Candidate | `private lab engine` `opt/qwen4-rc1-nvfp4-df2-2bit-screen` @ `02399f7b` on RC1 `4e74c440`. basalt sha256 `dd5b2c91ca90fcafc70e72210e30b35aecafb6a9f825123f45f533dc91325ae8`, built on DGX Spark #1 (Grace cores 12-19, `~/qwen4-ccache`, `CUDACXX=/usr/local/cuda/bin/nvcc`, `BASALT_MODELS=qwen4exp`, `121a-real`). Staged in CAS `<cas>/dd5b2c91…/` with its tier0 receipt and ptxas log. |
| A / B | The same binary in every run. A = `--exp …,df2_nvfp4_head_screen=0` (the default NVFP4 head). B = `…,df2_nvfp4_head_screen=1`. |
| Model | `Qwen4-35B-A3B-NVFP4.basalt` (Q8_0 head, n_embd 2048; `q80p_2048=1`). DFlash2 = `RadixArk--Qwen4-35B-A3B-Dflash2` (NVFP4 engine, `dflash2_nvfp4.cpp`). |
| Flags | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --spec 8 --dflash2 <dir> --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8[,df2_nvfp4_head_screen=0/1]`, `--expert-cache 10240` (40×256 profile, full residency), `--max-context 8848 --max-running 8` |
| Prefill | **Skipped**, per the owner directive to run decode and concurrency only. TTFT is still recorded at 8K. |
| Guard | `memguard.sh` (2.5 GiB soft floor, 4 s hold, 1.0 GiB hard floor) on every engine, server and nsys process, via `sm121-39/guard.py`. No kills. |

## 0. Change and Tier-0

With `df2_nvfp4_head_screen=1`, `Qwen4Dflash2Weights::finish` skips the 272.81 MiB NVFP4 copy of the draft head and packs a 2-bit `head_proxy` copy instead (`q4df2_head_screen_pack`). It also drops the full-vocabulary `logits` / `tail_lse` / `hd` / `head_act` / `top16` scratch. In each draft step, `bp::fp4_dense::quantize` + `product` + `q4df2_top16` are replaced by `q4df2_head_screen_top16`. That call makes one pass over the 2-bit copy, using 8 columns for c=1 and 16 for batched steps. It then rescores the ≤128 rows nearest each draft row's best exactly, on the Q8_0 / q80p target head, and writes straight into `cand`. `q4df2_select` runs with `tail_lse = nullptr`. Only drafts can change; target verification stays exact.

Tier-0 is a ptxas diff against the `4e74c440` log (`tier0/tier0_ptxas_diff_vs_4e74c440.json`). Result: **PASS**.
- 114/114 CUDA units. Functions go from 4058 to 4064; the 6 new records are all in `dflash2_q4.cu`.
- Spill and stack bytes are identical (37036 / 83128 / 20472), with 0 new or increased spill records.
- Max static smem is unchanged at 48128 B, against a 101376 B limit.
- New kernels (`tier0/q4df2_screen_ptxas.txt`) all have 0 spill:
  - `q4df2_screen_score_cols_kernel<8>`: 114 registers, 20480 B smem
  - `q4df2_screen_score_cols_kernel<16>`: 116 registers, 40960 B smem
  - `q4df2_screen_top16_kernel<0/1>`: 58 / 64 registers, 6232 B smem
  - `q4df2_head_screen_pack_kernel<0/1>`: 56 registers
- CTest `df2_head_screen_cpu_test`: **Passed** (`tier0/ctest_df2_head_screen_cpu_test.out`).

## 1. The screen runs on the card path

| Evidence | screen=0 (A) | screen=1 (B) |
|---|---|---|
| Engine log `drafter:` line (`dflash2_nvfp4.cpp`) | `DFlash 2 NVFP4 head + scratch ready (total 719.18 MiB)` | `DFlash 2 2-bit head screen + scratch ready (total 594.47 MiB)` |
| nsys bind-time kernel (c=1, 128 tokens) | none | `q4df2_head_screen_pack_kernel<true>`, 1×, 8.65 ms |
| Drafter head + scratch | 719.18 MiB | 594.47 MiB (**−124.71 MiB**; the card notes predicted −121.25 MiB for the head alone) |

Decode windows run as CUDA graphs, so the per-step head kernels do not show up separately in `cuda_gpu_kern_sum`. The bind-time pack kernel and the footprint line are the dispatch evidence. The drafter line appears in every parity, profile and server run: 2-bit in each screen=1 run and NVFP4 in each screen=0 run.

## 2. Exact greedy token-ID parity (parity first)

The engine was driven directly over stdin (`--serve --max-running 8`) with the card flags above, one fresh engine per run. Every slot gets its own 8192-token prompt: a distinct slice of `long32k.ids` followed by a fixture tail. All slots decode 256 tokens together at temperature 0, at c = 1, 4 and 8. Order: DFlash2 A1 (s0), B1 (s1), A2 (s0), then spec-0 s0, then spec-0 s1.

| Comparison | c = 1 / 4 / 8 tokens compared | Result |
|---|---|---|
| DFlash2 A1 s0 vs A2 s0 (A/A) | 256 / 915 / 1939 | **exact** |
| DFlash2 A1 s0 vs B1 s1 | 256 / 915 / 1939 | **exact** |
| DFlash2 A2 s0 vs B1 s1 | 256 / 915 / 1939 | **exact** |
| spec-0 s0 vs spec-0 s1 | 256 / 915 / 1939 | **exact** |
| spec-0 vs DFlash2 s0 (diagnostic) | 256 / 915 / 1939 | c=1 exact; c=4: 2 slots (first diff 61, 133); c=8: 1 slot (65) |
| spec-0 vs DFlash2 s1 (diagnostic) | 256 / 915 / 1939 | **the same** as s0: c=1 exact; c=4 slots 0/2 at 61/133; c=8 slot 0 at 65 |

The spec-0 vs DFlash2 divergence at c ≥ 4 is the known RC1 batched-verify numerics pattern, with the same slots and positions as the internal run receipt. The screen does not change it: B's DFlash2 tokens match A's exactly.

## 3. Cold A→B→A decode + concurrency (card DFlash2 path)

The server path is `serve.server` + `speed_receipt.py` (`--profile iterate`), with a fresh process per arm. Prompts are calibrated to 8192 tokens; workloads are code, prose and structured; output is 400 tokens at temperature 0; there are 3 cold reps per (workload, c) at c = 1, 4, 8. Order: A1 22:41, B1 22:49, A2 22:58 CET. All arms rc=0, with 117/117 timed requests per arm valid and on-length. The Δ column compares B with the mean of A1 and A2.

| c | E2E agg tok/s A1 / A2 → B | Δ | per-stream decode tok/s A1 / A2 → B | Δ | ms/window A1 / A2 → B | Δ | acceptance A1 / A2 → B |
|---|---|---|---|---|---|---|---|
| 1 | 65.45 / 68.67 → 66.09 | −1.4% | 98.0 / 105.8 → 99.2 (server 97.7 / 98.8 → 99.1, +0.9%) | −2.6% | 24.27 / 24.57 → 24.27 (41.2 / 40.7 → 41.2 windows/s) | −0.6% | 37.7 / 37.9 → 34.1 % (2.44 / 2.53 → 2.47 tok/window) |
| 4 | 96.34 / 96.21 → 96.50 | +0.2% | 46.27 / 47.10 → 47.59 | +1.9% | 39.91 / 40.97 → 40.12 | −0.8% | 49.5 / 51.8 → 49.2 % (2.15 / 2.30 → 2.21 kept/slot) |
| 8 | 107.59 / 107.87 → 108.25 | +0.5% | 29.51 / 29.63 → 29.50 | −0.2% | 33.36 / 33.69 → 34.14 | +1.8% | no drafts: `df2_busy_slots=8` gives 1-token windows |

- At c = 1 the window comes from the server's per-request `dl` and tok/s. At c ≥ 4 it is the engine's batched window over the 256-window blocks (`engine.arm.log`).
- Engine-kept aggregate tok/s: c=4 211.7 / 223.1 → 217.8 (+0.2%); c=8 239.8 / 237.5 → 234.3 (−1.8%).
- The A/A spread is ±2.4% for c=1 E2E and ±3.8% for c=1 client stream, so every Δ above is inside the noise.
- The screen's draft acceptance at c=1 is lower by draft count (34.1% vs 37.8%). Tokens kept per window are unchanged (2.47 vs 2.49), so the top-128 exact rescoring keeps the accepted prefix length.
- TTFT at 8K: 2.02 / 8.06 / 16.07 s for B, against 2.04 / 8.12 / 16.21 s for the A mean.

### Memory

| | A1 s0 | B1 s1 | A2 s0 |
|---|---|---|---|
| Drafter head + scratch | 719.18 MiB | **594.47 MiB** | 719.18 MiB |
| Peak RSS (server group, GiB) | 46.70 | 46.51 | 46.69 |
| Min MemAvailable (GiB) | 68.0 | 68.3 | 68.1 |
| memguard kills / OOM | 0 | 0 | 0 |

## 4. Summary for the release notes

`02399f7b --exp df2_nvfp4_head_screen=0 → =1` on GB10 DGX Spark #1, 8K calibrated, DFlash2 card path:
- E2E agg tok/s: c=1 67.1 → 66.1, c=4 96.3 → 96.5, c=8 107.7 → 108.3.
- Drafter VRAM: **−124.7 MiB** (719.18 → 594.47 MiB).
- Parity: exact at c = 1, 4, 8, for DFlash2 and spec-0.
- Breakthrough: **no**. It is neutral on throughput at GB10's 273 GB/s. Keep the flag default-off; it is an optional VRAM saver for tight-memory cards.
- Next: an nsys run with graphs disabled (or NVTX inside the window) to see whether the ~0.45 ms head saving is real but hidden by the window's other costs, or whether the 16-column batched path costs back what the screen saves.

## Files

- `summary.json`: `analyze.py` output for the three arms.
- `tier0/`: the ptxas diff receipt, the q4df2 screen ptxas records, the CTest output and the build log (`build.out.gz`).
- `harness/`: `build.sh`, `main.sh`, `parity.py`, `cmp.py`, `arm.sh`, `run_arm.py`, `speed_receipt.py`, `analyze.py`.
- `raw/parity/`: token IDs, commands, engine stderr, guard logs, and the A/A, A/B, spec-0 and cross-arm comparisons.
- `raw/prof/`: nsys kernel summaries (CSV) for screen=0 and screen=1.
- `raw/DF_*`: per-arm `receipt.json`, `bench.log`, `server.log`, `engine.arm.log` (the engine log trimmed to the arm's span), launch command, engine sha256, meminfo/vmstat, memguard log and telemetry.
- `raw/main.out`: the job log.
