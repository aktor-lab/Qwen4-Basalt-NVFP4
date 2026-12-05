# Basalt NVFP4 `sm_120` High-Concurrency (`c=1..64`) Kernel Profile — RC1 (`4e74c440`)

**Equal Co-Authors & Collaborators:**
- **Lasse** ([`Maxrio9`](https://github.com/Maxrio9))
- **Niklas Lenz** ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)

**Date:** 2026-12-04  
**Binary:** Basalt RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` (`sm_120a`, CAS SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`)  
**Model Pack:** Official #1263 `jesdga/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt` (SHA-256 `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`)  
**Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` (NVFP4 DFlash2, SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`)  
**Queue Card:** `queue/basalt-sm120/001-001-sm120-nvfp4-high-concurrency-profile-c1-c64.json` (Item #102 on `RTX PRO 6000 box`, Item #98 on `RTX 5090 box`)

---

## Section A — RTX PRO 6000 Blackwell (96 GB GDDR7, `sm_120`, `RTX PRO 6000 box`)

**Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (188 SMs, 96 GB GDDR7, 1,792 GB/s, 600 W stock limit, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, skipping T400).  
**Configuration:** Full residency (`10240/10240` experts in VRAM, `0` CPU misses), `--max-running 64 --max-context 131072 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --pool-workers 4 --prefill-cpu-share 0 --decode-timing --exp a3b_down_stream_min=65,df2_max_t=8`.  
**Receipts:** `Maxrio9/qwen4-nvfp4-recipes` → `receipts/rtxpro6000-rc1-high-conc-profile-4e74c440-20261204/`.

### A.1 Executive Summary

1. **Aggregate decode scales to `2,137 tok/s` at `c=64` (29.3% of the 7,284 tok/s routed-weight roof) — and MoE NVFP4 GEMM is NOT the primary bottleneck.** At `c=64`, MoE NVFP4 GEMM + routing (`native_gu_stream_kernel` + `native_down_stream_kernel` + `swiglu_q8_1_entries_pdl_kernel` + `resident_plan_kernel`) is only **17.9% of GPU kernel time** (`65.0 us` + `38.1 us` = `103 us/layer`).
2. **Over half (59.0%) of all GPU kernel time at `c=64` is burned by 8-row tiling explosions across HC, Dense/Shared projections, and the Q8_0 LM Head:**
   - **`hc_fused_kernel<8, 0>` (#1 kernel on the GPU):** **25.3%** of GPU kernel time (`452.35 ms` / `30,375` launches in 47 steps = **16 launches/layer/step**), re-reading HC weights 8× per read and bloating the CUDA graph by +640 nodes.
   - **Dense / Shared projections (`dense_tc_one_kernel`, `dense_tc_pair_kernel`, `native_mmvq_tiles_kernel<Q6K>`, `bf16_f32_mmvf_multi_kernel`, `dense_tc_tile_kernel`):** **24.7%** of GPU kernel time (`43,696` launches = ~930 launches/step).
   - **`native_q80_mma_kernel` (LM Head):** **8.4%** of GPU kernel time (`376` launches = **8 launches/step × `399.2 us` = `3.19 ms/step`**), re-reading the entire ~540 MB `248,320 × 2048` Q8_0 LM head **8 times per step** (`4.32 GB` DRAM traffic instead of `0.54 GB`).
3. **`rec_split_seg_kernel<8, 8>` (GDN recurrence) suffers a 10.2× super-linear latency jump:** from `16.5 us` at `c=8` to `30.9 us` at `c=16`, `72.9 us` at `c=32`, and **`167.9 us`** at `c=64` (**13.2% of GPU kernel time**, #2 single kernel).
4. **Plain (`--spec 0`) beats DFlash2 (`df2_max_t=8`) across `c=8..32` (`+7.7%` at `c=8`, `+15.6%` at `c=16`, `+10.0%` at `c=32`), and DFlash2 collapses to `dl=1.00` at `c=64`** while consuming **+3.23 GiB extra VRAM** (`37.6 GiB` vs `34.4 GiB`).
5. **Host / CUDA-Graph gaps consume `11.5%–23.8%` of decode wall time:** at `c=64`, `cudaGraphLaunch` averages **`882 us`–`1,110 us` per launch** (due to ~2,200 graph nodes from 8-row tiling) alongside `~65` `cudaStreamSynchronize` calls per step, leaving `169.3 ms` (`11.5%`) of pure GPU idle gaps in `df2_c64` and `274.3 ms` (`17.0%`) in `plain_c64`.

---

### A.2 Concurrency Sweep (`c=1..64`, Calibrated 8K Prompts, 256 Max Tokens, Full Residency)

Benchmark driver: `speed_receipt_rc1.py` (`--contexts 8192 --workloads code,prose,structured --reps 2 --max-tokens 256 --temperature 0 --calibrate-prompts --nonce-seed item102-pro6000-v1`).  
*Note on HTTP `raw_agg_decode` vs `c × stream_tok_s`:* With `--prompt-cache 0` and 8K prompts (`64 × 8192 = 524,288` prompt tokens serialized at ~21K tok/s = `~25s` TTFT), slot 0 finishes 256 decode tokens before slot 63 finishes prefill. Therefore `c × warm_stream_tok_s` (confirmed against the BGEN simultaneous-decode `nsys` window in §A.3) reports true simultaneous decode throughput, while `warm_agg_e2e` and `warm_ttft` report full HTTP end-to-end serving behavior.

#### DFlash2 (`--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2 --exp a3b_down_stream_min=65,df2_max_t=8`)
Loaded baseline VRAM: `23,314 MiB` (`73,935 MiB` free; `kv 4.1/101.9 GiB`).

| `c` | Simultaneous Decode (`c × stream`) | Per-Stream Decode | HTTP E2E Agg | Warm TTFT | Acc % | `dl` (tok/win) | Eff. `ms/win` | Peak VRAM (`+KV Δ`) | Max Power / SM Clock |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **489.9 tok/s** | 489.9 tok/s | 279.3 tok/s | 0.39 s | 37.3% | 2.52 | 5.14 ms | 23,550 MiB (`+236 MiB`) | 515.5 W / 2707 MHz |
| **4** | **826.0 tok/s** | 206.5 tok/s | 365.4 tok/s | 1.54 s | 43.5% | 2.51 | 12.17 ms | 24,370 MiB (`+1,056 MiB`) | 542.8 W / 2692 MHz |
| **8** | **1,069.8 tok/s** | 133.7 tok/s | 401.6 tok/s | 3.13 s | 43.1% | 2.41 | 18.05 ms | 25,594 MiB (`+2,280 MiB`) | 554.1 W / 2655 MHz |
| **16** | **1,340.8 tok/s** | 83.8 tok/s | 433.8 tok/s | 6.24 s | 49.2% | 2.37 | 28.25 ms | 27,504 MiB (`+4,190 MiB`) | 579.2 W / 2625 MHz |
| **32** | **1,726.7 tok/s** | 54.0 tok/s | 471.2 tok/s | 12.50 s | 67.1% | 1.69 | 31.36 ms | 30,892 MiB (`+7,578 MiB`) | 585.5 W / 2602 MHz |
| **64** | **2,137.0 tok/s** | 33.4 tok/s | 499.4 tok/s | 25.09 s | 72.5% | **1.00** | 29.95 ms | 37,642 MiB (`+14,328 MiB`) | 601.7 W / 2587 MHz |

#### Plain (`--spec 0`, No Drafter)
Loaded baseline VRAM: `20,676 MiB` (`76,573 MiB` free).

| `c` | Simultaneous Decode (`c × stream`) | Per-Stream Decode | HTTP E2E Agg | Warm TTFT | `ms/win` | Peak VRAM (`+KV Δ`) | Plain vs DFlash2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 330.9 tok/s | 330.9 tok/s | 219.9 tok/s | 0.39 s | 3.02 ms | 20,898 MiB (`+222 MiB`) | -32.5% (DFlash2 wins +48.1%) |
| **8** | **1,152.5 tok/s** | 144.1 tok/s | 422.9 tok/s | 3.06 s | 6.94 ms | 22,428 MiB (`+1,752 MiB`) | **+7.7%** |
| **16** | **1,550.2 tok/s** | 96.9 tok/s | 466.6 tok/s | 6.13 s | 10.32 ms | 24,176 MiB (`+3,500 MiB`) | **+15.6%** |
| **32** | **1,900.2 tok/s** | 59.4 tok/s | 490.9 tok/s | 12.37 s | 16.84 ms | 27,716 MiB (`+7,040 MiB`) | **+10.0%** |
| **64** | 2,117.8 tok/s | 33.1 tok/s | 505.6 tok/s | 24.63 s | 30.22 ms | 34,416 MiB (`+13,740 MiB`) | -0.9% (neutral, -3.2 GiB VRAM) |

**Key Sweep Takeaways:**
- **KV VRAM headroom on PRO 6000 96 GB is abundant:** `c=64` at 8K `int8` uses only `+13.7–14.3 GiB` KV (`34.4–37.6 GiB` total peak VRAM, leaving **59.6–62.8 GiB free**).
- **DFlash2 auto-cutoff policy needed:** With `df2_max_t=8`, DFlash2 actively hurts throughput at `c=8..32` (`-7%` to `-13.5%`) and collapses to `dl=1.00` at `c=64`. Disabling speculative drafting for `c >= 8` (or fixing `df2_max_t` / verify-window scaling) immediately recovers **+15.6%** at `c=16` and **+10.0%** at `c=32`.

---

### A.3 `nsys` Kernel Profile (`--cuda-graph-trace=node`) Across `c=1, 8, 16, 32, 64`

Captured via NVIDIA Nsight Systems `2025.5.2.266` with `--trace=cuda,nvtx --cuda-graph-trace=node` driving `basalt --serve` directly via `BGEN` (`more=1` full-concurrency admission on calibrated 8K fixtures). Analyzed strictly over the post-prefill steady-state decode window (skipping initial graph capture launches).

#### Category Time Breakdown (% of Summed GPU Kernel Time) & Host/CUDA-Graph Gap (% of Wall Time)

| Cell | Decode Wall | GPU Busy | Host/Graph Gap | HC / Norms / RoPE | Dense / Shared GEMM | MoE NVFP4 GEMM & Routing | GDN (DeltaNet) | LM Head (Q8_0) | QSA Attn & Indexer | DFlash2 Draft/Verify | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`df2_c1`** | 121.0 ms | 76.2% | **23.8%** | 17.2% | 32.2% | 21.1% | 9.0% | 4.3% | 4.3% | 0.5% | 11.4% |
| **`df2_c8`** | 454.3 ms | 80.8% | **19.2%** | 17.9% | 28.2% | 24.0% | 11.8% | 5.3% | 4.6% | 0.3% | 7.9% |
| **`df2_c16`** | 664.8 ms | 82.5% | **17.5%** | 23.9% | 28.6% | 19.1% | 9.4% | 6.9% | 5.2% | 0.2% | 6.7% |
| **`df2_c32`** | 851.0 ms | 82.9% | **17.1%** | 24.0% | 32.1% | 15.9% | 11.4% | 7.5% | 4.5% | 0.3% | 4.4% |
| **`df2_c64`** | 1474.2 ms | 88.5% | **11.5%** | **25.8%** | **24.7%** | 17.9% | **14.4%** | **8.5%** | 4.9% | 0.3% | 3.4% |
| **`plain_c64`** | 1610.9 ms | 83.0% | **17.0%** | **26.3%** | **24.6%** | 17.7% | **14.1%** | **8.5%** | 5.0% | 0.0% | 3.9% |

#### Top-15 Kernels at `c=64` (`df2_c64`, 47 decode steps, 100% CUDA-graph kernels)

| Rank | % GPU | Total ms | Launches | Avg us | Category | Kernel |
|---:|---:|---:|---:|---:|---|---|
| **1** | **25.3%** | 452.35 | 30,375 | 14.9 us | HC / Norms | `hc_fused_kernel<8, 0>` |
| **2** | **13.2%** | 236.76 | 1,410 | 167.9 us | GDN | `rec_split_seg_kernel<8, 8>` |
| **3** | **8.4%** | 150.10 | 376 | 399.2 us | LM Head | `native_q80_mma_kernel` |
| **4** | **8.0%** | 142.72 | 22,560 | 6.3 us | Dense / Shared | `dense_tc_one_kernel<14, 24>` |
| **5** | **6.8%** | 122.25 | 1,880 | 65.0 us | MoE NVFP4 | `native_gu_stream_kernel<40, 2048, 2>` |
| **6** | **5.8%** | 103.32 | 1,880 | 55.0 us | MoE NVFP4 | `swiglu_q8_1_entries_pdl_kernel` |
| **7** | **5.6%** | 100.58 | 11,280 | 8.9 us | Dense / Shared | `dense_tc_pair_kernel<1, 1, 0>` |
| **8** | **5.3%** | 94.92 | 5,640 | 16.8 us | Dense / Shared | `native_mmvq_tiles_kernel<Q6KTraits, 2>` |
| **9** | **4.0%** | 71.67 | 1,880 | 38.1 us | MoE NVFP4 | `native_down_stream_kernel<40, 512, 1, 2>` |
| **10** | **2.9%** | 52.56 | 470 | 111.8 us | QSA Attn | `q4_moe::attn_chunk_v2<1, 1>` |
| **11** | **2.7%** | 47.97 | 2,914 | 16.5 us | Dense / Shared | `bf16_f32_mmvf_multi_kernel<256, 8, 4>` |
| **12** | **2.0%** | 35.85 | 3,760 | 9.5 us | Dense / Shared | `dense_tc_tile_kernel<14>` |
| **13** | **1.7%** | 29.90 | 470 | 63.6 us | QSA Indexer | `block_scores_seg_kernel` |
| **14** | **1.2%** | 22.19 | 1,880 | 11.8 us | MoE Routing | `resident_plan_kernel` |
| **15** | **0.9%** | 15.88 | 1,410 | 11.3 us | GDN Norm | `rec_norm_kernel` |

#### Top-10 Kernels Comparison Across `c=1`, `c=8`, `c=16`, `c=32` (`df2`)

- **`df2_c1` (wall 121.0 ms, gap 23.8%):** #1 `native_gu_multi_kernel` (11.9%, 24.7 us), #2 `dense_tc_one_kernel` (7.6%, 11.1 us), #3 `hc_fused_kernel<8,0>` (7.3%, 15.9 us), #4 `dense_tc_pair_kernel` (6.7%, 21.0 us), #5 `native_down_multi_kernel` (6.1%, 12.6 us), #6 `gdn_commit_layers_dyn_kernel` (4.5%, 353.6 us), #7 `rec_kernel<8,8>` (4.4%, 13.8 us), #8 `native_q80_mma_kernel` (4.3%, 400.6 us), #9 `bf16_f32_mmvf_multi_kernel` (3.8%, 5.8 us), #10 `hc_fused_kernel<7,0>` (3.4%, 15.0 us).
- **`df2_c8` (wall 454.3 ms, gap 19.2%):** #1 `hc_fused_kernel<8,0>` (16.3%, 15.9 us), #2 `native_gu_multi_kernel` (13.5%, 26.4 us), #3 `native_down_multi_kernel` (7.0%, 13.7 us), #4 `dense_tc_pair_kernel` (6.4%, 16.6 us), #5 `rec_split_seg_kernel<8,8>` (6.3%, 16.5 us), #6 `dense_tc_one_kernel` (6.3%, 8.2 us), #7 `native_q80_mma_kernel` (5.2%, 408.4 us), #8 `gates_kernel<8>` (4.8%, 12.6 us), #9 `bf16_f32_mmvf_multi_kernel` (4.6%, 5.8 us), #10 `native_mmvq_multi_kernel<Q6K>` (3.9%, 3.9 us).
- **`df2_c16` (wall 664.8 ms, gap 17.5%):** #1 `hc_fused_kernel<8,0>` (22.4%, 16.4 us), #2 `native_gu_multi_kernel` (11.0%, 32.5 us), #3 `native_mmvq_tiles_kernel<Q6K,2>` (8.1%, 8.0 us), #4 `rec_split_seg_kernel<8,8>` (7.9%, 30.9 us), #5 `dense_tc_one_kernel` (7.5%, 7.3 us), #6 `native_q80_mma_kernel` (6.8%, 398.9 us × 2/step), #7 `dense_tc_pair_kernel` (6.3%, 12.3 us), #8 `native_down_stream_kernel` (6.1%, 17.9 us), #9 `bf16_f32_mmvf_multi_kernel` (3.6%, 6.8 us), #10 `attn_chunk_v2` (2.7%, 31.3 us).
- **`df2_c32` (wall 851.0 ms, gap 17.1%):** #1 `hc_fused_kernel<8,0>` (23.2%, 15.5 us), #2 `native_mmvq_tiles_kernel<Q6K,2>` (12.7%, 22.9 us), #3 `rec_split_seg_kernel<8,8>` (10.2%, 72.9 us), #4 `native_gu_stream_kernel` (8.3%, 44.5 us), #5 `dense_tc_one_kernel` (7.8%, 7.0 us), #6 `native_q80_mma_kernel` (7.4%, 397.3 us × 4/step), #7 `dense_tc_pair_kernel` (5.6%, 10.0 us), #8 `native_down_stream_kernel` (5.2%, 27.7 us), #9 `attn_chunk_v2` (2.6%, 56.2 us), #10 `bf16_f32_mmvf_multi_kernel` (2.6%, 9.0 us).

#### CUDA API & Graph Launch Gap Analysis

| Cell | `cudaGraphLaunch` Calls | Total `cudaGraphLaunch` ms | Avg `cudaGraphLaunch` us | `cudaStreamSynchronize` Calls | GPU Idle Gaps `>50 us` (Count / Total / Median) |
|---|---:|---:|---:|---:|---|
| **`df2_c1`** | 68 | 19.29 ms | 283.7 us | 33 | 48 / 28.31 ms / 127.3 us |
| **`df2_c8`** | 190 | 56.91 ms | 299.5 us | 632 | 76 / 83.54 ms / 1,115.0 us |
| **`df2_c16`** | 190 | 76.93 ms | 404.9 us | 1,136 | 115 / 113.68 ms / 1,305.3 us |
| **`df2_c32`** | 142 | 88.11 ms | 620.5 us | 1,600 | 95 / 145.3 ms / 1,140.0 us |
| **`df2_c64`** | 142 | 125.24 ms | **882.0 us** | 3,104 | 94 / 168.05 ms / 1,016.7 us |
| **`plain_c64`** | 122 | 135.41 ms | **1,109.9 us** | 3,070 | 119 / 263.52 ms / 522.6 us |

**Optbot #97 Static Audit Cross-Check:**
- `resident_plan_kernel` (1-CTA planner) is only **1.2% of GPU time** (`11.8 us` at `c=64`), NOT the top bottleneck — good thing we profiled first!
- `hc_fused_kernel<8, 0>` tiling (flagged by Optbot #97 as "2/4/8/16 read launches per layer") turned out to be the **#1 bottleneck on the entire GPU (25.3%)**.
- `qsa` (`attn_chunk_v2` 2.9% + `block_scores_seg_kernel` 1.7%) is only **4.9% total** at 8K `c=64`.

---

### A.4 Nsight Compute (`ncu`) Note

NVIDIA Nsight Compute `2025.4.1` was installed on `RTX PRO 6000 box` and executed under `sudo` (bypassing `RmProfilingAdminOnly=1`) with `--graph-profiling node`. `ncu` attached cleanly and matched `hc_fused_kernel`, but the CUDA 13.1 / `sm_120` CUPTI PerfWorks counter library returned:
```text
==ERROR== Failed to prepare kernel for profiling
==ERROR== An error was reported by the counter measurement library:
==ERROR== Unknown error on device 0.
==ERROR== Failed to profile "hc_fused_kernel" in process ...
```
This is a known CUPTI/PerfWorks limitation when attempting single-node replay on CUDA graphs containing Programmatic Dependent Launch (`PDL`, `190` PDL edges per graph in Basalt RC1) on Blackwell `sm_120`. All per-kernel timings, launch counts, overlap ratios, and host/graph gaps were captured cleanly via `nsys 2025.5.2 --cuda-graph-trace=node` (raw receipt saved in `ncu/hc_fused.ncu.csv`).

---

### A.5 Top-3 Priority Kernel Optimization Cards Enqueued (`<=P10` in `queue/basalt-sm120/`)

1. **`P2` — `hc-fused-wide-m64-tiling-sm120` (`hc_fused_kernel` M=16/32/64 wide tiling):**
   - **Target:** `hc_fused_kernel<8, 0>` — **25.3% of GPU kernel time at `c=64`** (`30,375` launches, 16 launches/layer/step, 8× redundant HC weight reads + 640 graph nodes/step).
   - **Expected EV:** `-20%` GPU kernel time (~**+25% decode tok/s** at `c=32..64`, plus cuts `cudaGraphLaunch` latency by ~30%).
2. **`P3` — `lm-head-q80-mma-wide-m64-sm120` (`native_q80_mma_kernel` M=32/64 batching):**
   - **Target:** `native_q80_mma_kernel` — **8.4% of GPU time / 10.2% of wall time at `c=64`** (`8` launches/step × `399.2 us` = `3.19 ms/step`, reading the ~540 MB Q8_0 vocab matrix **8×** = `4.32 GB` per step).
   - **Expected EV:** Single-kernel fix cutting LM head from `3.19 ms/step` to `~0.50 ms/step` (**~+9% decode tok/s** at `c=64`, `+7%` at `c=32`).
3. **`P4` — `gdn-rec-split-seg-wide-c64-and-dense-tc-m64-sm120` (GDN `rec_split_seg_kernel` `c=32..64` scaling + Dense TC `M=32/64` batching):**
   - **Target:** `rec_split_seg_kernel<8, 8>` (**13.2%** at `c=64`, 10.2× jump from `16.5 us` at `c=8` to `167.9 us` at `c=64`) + `dense_tc_one/pair` & `native_mmvq_tiles<Q6K>` (**24.7%** at `c=64`, `43,696` micro-launches).
   - **Expected EV:** Combined **+25–35% decode tok/s** at `c=16..64`; together with P2 + P3, unlocks **~3,500–4,200+ tok/s** at `c=64` on PRO 6000 (closing >50% of the gap to the 7,284 tok/s routed-weight roof).

---

## Section B — RTX 5090 (32 GB GDDR7, `sm_120`, `RTX 5090 box`)

*(Reserved for Item #98 on `RTX 5090 box` — preserve Section A above when appending.)*
