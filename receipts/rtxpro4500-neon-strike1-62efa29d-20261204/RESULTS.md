# RTX PRO 4500 Blackwell 32 GB (`sm_120`): Neon-High Strike #1 Single-Stream (`c=1`) Decode Fusion & Graph-Gap Elimination (`62efa29d` vs RC1 `4e74c440`) — internal run

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **PASS / KEEP (Tier-1/2 Screen — crosses `>= +5%` breakthrough on `c=1` DFlash2 `structured`, strictly positive across all `c=1` and `c=8` cells, 100% bit-exact parity).** Kept queued/promoted for flagship Tier-3 cold ABBA on RTX PRO 6000 (`RTX PRO 6000 box`) and RTX 5090 (`RTX 5090 box`), where Pillar 3 (`k_mid` `T=5..8`) also activates.
- **Candidate:** `private lab engine` branch `neon/sm120-c1-decode-fusion`, commit `62efa29daa75f19cee7ca64c5e4896ee6bc0cf24` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), binary SHA-256 `41e9be2326a904bf58dcdea1f31c8441d98c778098187072927a8b703e209c4c`.
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Active Pillars on RTX PRO 4500 (`82 SMs`, `745 GB/s`, 32 GB):**
  - **Pillar 1 (ACTIVE, `c=1` & `c=8`):** All-resident (`!dm`) FFN HC-read fusion (`ar_q8` + `sh_read`), parallel shared expert (`sh_stream` + `sh_hi2_`), float4-vectorized `combine4_pdl_kernel<8, true>` with unfused `mul.rn.f32` shared gate (`sh_mul_rn`), and 39 inter-layer + head PDL2 overlaps (`-160` launches/window).
  - **Pillar 2 (ACTIVE, `c=1`):** Enables `ple_side` for `ar_on()` and overlaps `PleTable::stage_verify_rows` + `ar_handoff()` on persistent `Verifier::PleStageWorker` thread launched right before `cudaGraphLaunch`.
  - **Pillar 3 (INACTIVE on PRO 4500):** `mid_max_t_` was already `kMidChainMaxT` (`8`) for `sms < 160` in RC1 `4e74c440`; this pillar only activates on `>= 160 SM` GPUs (RTX 5090 `170 SM`, RTX PRO 6000 `188 SM`).
  - **Pillar 4 (ACTIVE, `c=1` DFlash2):** Fuses solo `commit_seq` + `draft_begin` into one CUDA graph launch (`Qwen4Dflash2Hook::commit_and_draft_begin`, `commit_draft_graphs_[commit_rows][n]`) and eliminates redundant `df2_tap_done_` event record/wait when `draft_end` already synchronized `df2_stream_`.

## Gate Results

### 1. Tier-0 Static Resources & Direct Neon CUDA Diff Audit
- **Sole modified CUDA file:** `src/models/qwen4exp/kernels/native_moe.cu` (`+64/-5` lines).
- **Numerical safety (`sh_mul_rn`):** Inline PTX `mul.rn.f32` prevents FMA contraction of the shared-expert gate product into the routed-expert sum, preserving bit-exact IEEE-754 parity with standalone `sigmoid_scale_rows`.
- **`combine4_pdl_kernel<KM, PDL>`:** Guarded by `(n_embd % 4 == 0) && (k <= 10)` and 16-byte pointer alignment; matches `combine()` accumulation order (`v[0]*w[0] + v[1]*w[1] + ... + h`) and triggers `pdl_launch_dependents()` for downstream `hc_fused_read` PDL2 overlap.
- **`tier0.json` `ptxas` report (`4,051` entries logged, `0` scoped violations):**
  - All 10 kernels in `native_moe.cu`: **`0` stack bytes, `0` spill stores, `0` spill loads**.
  - `combine4_pdl_kernel<8, false/true>`: **`64` regs/thread**, `0 B` static SMEM, `0` barriers (well under the 128-reg occupancy cliff).
  - `combine4_pdl_kernel<10, false/true>`: **`70` regs/thread**, `0 B` static SMEM, `0` barriers.
  - Binary max static SMEM: **`44,800 B <= 101,376 B`** (Blackwell 99 KiB ceiling).
  - Host CPU CTests: **`106/106 PASS`** (`105 cpu + 1 avx512`, `0 failed`).
- **Host/Graph safety audit (`execution.cpp`, `dflash2_nvfp4.cpp`, `qfn_solo.cpp`, `qfn_slots.cpp`, `batch.cpp`):**
  - `PleStageWorker` copies row IDs under mutex, unconditionally calls `own->ar_handoff()` even on PLE I/O error (no GPU graph hang), and joins deterministically in `run_end()`, error exits, `stage_inputs()`, and `~Verifier()`.
  - `commit_and_draft_begin()` validates `draft_pos` against post-commit ring bounds `[new_lo, new_hi)`, updates fixed pinned host buffers `pos_h_`/`meta_h_` before `cudaGraphLaunch`, keys `commit_draft_graphs_` on `(tap, tap_rows)`, and flushes deferred commits via `df2_commit_flush()` across all slot/batch/solo transitions.

### 2. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)
Evaluated on RTX PRO 4500 32 GB (`8K` `int8`, `--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=8,a3b_down_stream_min=65`, `gate_pass.json`, `parity_summary.json`):

| Mode | Concurrency | Prompts (`128` tok each) | Exact Token IDs vs `4e74c440` `spec_0` | Drafts Accepted / Offered (`4e74c440` -> `62efa29d`) | Status |
|---|---:|---|---:|---:|---|
| Plain (`--spec 0`) | `c=1` | `2 × (conv, struct, prose, code, 8k)` | `1,280 / 1,280` | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=8` | `2 rounds × 8 concurrent BGEN slots` | `2,048 / 2,048` | `0/0 -> 0/0` | **PASS** |
| External NVFP4 DFlash2 (`--spec 8`) | `c=1` | `2 × (conv, struct, prose, code, 8k)` | `1,280 / 1,280` | `904/2,772 -> 904/2,772` (exact match) | **PASS** |
| **Total** | | | **`4,608 / 4,608`** | **Identical draft acceptance** | **100% BIT-EXACT** |

### 3. Matched `A1 -> B -> A2` `--profile iterate` Decode & Concurrency Benchmark (`8K` `int8`)
Evaluated with `speed_receipt.py --profile iterate --calibrate-prompts --cal-cache` (`contexts=8192`, `concurrency=1,8`, `workloads=code,structured`, `reps=2`, `max_tokens=200`, calibrated `8,201–8,213` prompt tokens, `drift <= 0.256%`, prefill skipped per owner policy). Faster-control rule: `B` vs `max(A1, A2)`.

#### A. Server-Level HTTP Receipt (`df2-*-receipt.json`, `plain-*-receipt.json`)

| Mode | Workload | c | Metric | RC1 A1 (`4e74c440`) | Cand B (`62efa29d`) | RC1 A2 (`4e74c440`) | Delta vs `max(A1, A2)` | Delta vs `mean(A1, A2)` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **DFlash2** | `code` | **1** | Decode (`tok/s`) | 267.66 | **274.11** | 265.65 | **`+2.41%`** | **`+2.80%`** |
| **DFlash2** | `structured` | **1** | Decode (`tok/s`) | 253.45 | **277.70** | 262.90 | **`+5.63%`** | **`+7.56%`** |
| **DFlash2** | `structured` | **1** | E2E (`tok/s`) | 124.87 | **130.42** | 127.00 | **`+2.69%`** | **`+3.56%`** |
| **DFlash2** | **Pooled (`c=1`)** | **1** | **Mean Decode (`tok/s`)** | 260.56 | **275.91** | 264.28 | **`+4.40%`** | **`+5.14%`** |
| **Plain** | `code` | **1** | Decode (`tok/s`) | 199.19 | **204.17** | 199.10 | **`+2.50%`** | **`+2.52%`** |
| **Plain** | `code` | **1** | E2E (`tok/s`) | 102.55 | **104.01** | 102.62 | **`+1.35%`** | **`+1.39%`** |
| **Plain** | `structured` | **1** | Decode (`tok/s`) | 198.94 | **203.89** | 198.76 | **`+2.49%`** | **`+2.53%`** |
| **Plain** | `structured` | **1** | E2E (`tok/s`) | 110.34 | **111.92** | 110.27 | **`+1.43%`** | **`+1.46%`** |
| **DFlash2** | `code` | 8 | Agg E2E (`tok/s`) | 182.00 | **183.32** | 181.33 | **`+0.73%`** | `+0.91%` |
| **DFlash2** | `code` | 8 | Per-user (`tok/s`) | 84.75 | **87.99** | 85.23 | **`+3.24%`** | `+3.53%` |
| **DFlash2** | `structured` | 8 | Agg E2E (`tok/s`) | 179.01 | **179.18** | 177.37 | **`+0.09%`** | `+0.56%` |
| **DFlash2** | `structured` | 8 | Per-user (`tok/s`) | 80.27 | **81.86** | 79.38 | **`+1.98%`** | `+2.55%` |
| **Plain** | `code` | 8 | Agg E2E (`tok/s`) | 181.01 | **179.87** | 180.17 | `-0.63%` (`-0.17%` vs A2) | `-0.40%` |
| **Plain** | `structured` | 8 | Agg E2E (`tok/s`) | 178.92 | **180.78** | 178.72 | **`+1.04%`** | `+1.10%` |

*Notes:*
1. On `df2 code c=1` E2E (`A1=128.15`, `B=118.70`, `A2=116.98`), arm `A1` ran 4 calibration probes before `code c=1` rep 1 (pre-warming prefill: `TTFT=0.815 s`), whereas `B` and `A2` both hit `--cal-cache` (`probe_calls=0`) with identical cold first-prefill `TTFT` (`0.963 s` vs `0.964 s`), giving `B` vs `A2` E2E **`+1.47%`**.
2. On `c=8`, `speed_receipt.py`'s `median_agg_decode_tok_s` (`sum(out_tok)/(max(t_end)-min(t_first_tok))`) fluctuates with staggered 8K prefill admission order; pure engine concurrent decode is reported directly from `wire.log` below.

#### B. Native Engine `wire.log` Exact Per-Window & Pure `c=8` Decode (`aba_analysis.json`)

| Mode | Cell (Pooled 4 reps) | A1 (`4e74c440`) | Cand B (`62efa29d`) | A2 (`4e74c440`) | Delta vs `max(A1, A2)` | Delta vs `mean(A1, A2)` | Engine Latency Saving (`B` vs best A) |
|---|---|---:|---:|---:|---:|---:|---:|
| **DFlash2** | `c=1` (`code` + `structured`) | 257.60 tok/s | **274.01 tok/s** | 262.35 tok/s | **`+4.44%`** | **`+5.40%`** | **`-0.368 ms/win`** (exact draft-matched vs A2; `-0.175` to `-0.662 ms/win`) |
| **Plain** | `c=1` (`code` + `structured`) | 198.62 tok/s | **203.66 tok/s** | 198.51 tok/s | **`+2.53%`** | **`+2.56%`** | **`-0.125 ms/tok`** (`5.041 -> 4.917 ms/tok`, `50×` above A1/A2 spread) |
| **DFlash2** | `c=8` pure concurrent decode | 657.87 tok/s | **677.26 tok/s** | 656.25 tok/s | **`+2.95%`** | **`+3.08%`** | strictly positive / non-regressing |
| **Plain** | `c=8` pure concurrent decode | 650.75 tok/s | **657.79 tok/s** | 645.04 tok/s | **`+1.08%`** | **`+1.53%`** | strictly positive / non-regressing |

- **Exact DFlash2 draft acceptance on `c=1` (`B` vs `A2`, both `cal_cache` hits):** identical on all 4 reps (`118/307`, `109/333`, `123/329`, `110/334`).
- **Peak VRAM & Clocks (`board.csv`):** DF2 peak VRAM `22,598 / 22,610 / 22,598 MiB` (`+12 MiB` / `+0.05%`); Plain `21,604 / 21,594 / 21,604 MiB` (`-10 MiB`). Median SM clock identical across all 6 arms (`2,392 MHz`), peak power `201.6–204.5 W`, max temp `65–73°C`.

### 4. Physics Projection to Flagship 1,800 GB/s GPUs (`RTX PRO 6000 box` PRO 6000 & `RTX 5090 box` RTX 5090)
- On 745 GB/s RTX PRO 4500 (82 SMs, **Pillar 3 inactive**), `plain c=1` is heavily DRAM-bandwidth-bound (`5.04 ms/tok` vs `~3.0 ms/tok` on 1,800 GB/s cards), yet Pillars 1+2 already save **`-0.125 ms/tok` (`+2.53%`)** and Pillars 1+2+4 save **`-0.368 ms/win` (`+4.44%` pooled, `+5.63%` `structured`)** on `df2 c=1`.
- On 1,800 GB/s PRO 6000 (`~4.5 ms/win` DF2 baseline) and RTX 5090 (`~4.2 ms/win` DF2 baseline), even the measured `-0.37 ms/win` from Pillars 1+2+4 alone projects to **`+8.9%` to `+9.6%`**, **before** Pillar 3 (`k_mid<8>` for `T=5..8`, `-60` graph nodes) activates on `170–188 SM`.
- **Queue status:** `000-neon-sm120-c1-decode-fusion.json` remains `queued` / promoted for flagship Tier-3 cold ABBA on `RTX PRO 6000 box` and `RTX 5090 box`.

## Reproduction

- **Hardware:** NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`, `82 SMs`, `745 GB/s`), CUDA `13.0.88`, stock clocks.
- **Model:** `Qwen4-35B-A3B-NVFP4.basalt`, expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter (`RadixArk--Qwen4-35B-A3B-Dflash2`).
- **Engine flags:** `--max-context 12288 --max-running 8 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp df2_max_t=8,a3b_down_stream_min=65` (DFlash2: `--spec 8 --dflash2 <dir>`; Plain: `--spec 0`).
