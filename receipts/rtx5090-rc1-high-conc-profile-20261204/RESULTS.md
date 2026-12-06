# RTX 5090 32 GB (`RTX 5090 box`, `sm_120`): RC1 `4e74c440` high-concurrency (`c=1..64`) sweep + `nsys` kernel profile — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

Companion to the PRO 6000 profile (`receipts/rtxpro6000-rc1-high-conc-profile-4e74c440-20261204/`). Fleet report: `<control-repo>:fleet/BASALT_SM120_HIGH_CONCURRENCY_PROFILE.md` Section B (identical content below).


**Internal run** · · · equal credit **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.
**Host / GPU:** `RTX 5090 box`: NVIDIA GeForce RTX 5090 (170 SMs, 32,607 MiB, 1,792 GB/s). The power limit was 450 W on every cell. Driver 610.43.02 / CUDA 13.3.
**Binary:** RC1 `4e74c440`, verified on arrival as SHA-256 `72cc3331…0c4a` (the internal run staged copy, not rebuilt). **Model:** `<models>/Qwen4-35B-A3B-NVFP4.basalt` with profile `qwen4exp-40x256.prof`. **Drafter:** `<models>/RadixArk--Qwen4-35B-A3B-Dflash2` (external NVFP4 DFlash2).
**Flags (all cells):** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-running 64 --exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0`. DFlash2 cells add `--spec 8 --dflash2 <dir>`; plain cells use `--spec 0`. 8K cells use `--max-context 12288` (elastic KV backs only the cells in use) and 2K cells use `4096`.
**Sweep method:** `speed_receipt.py --calibrate-prompts --contexts {8192|2048} --workloads code,prose,structured --reps 2 --max-tokens 1024 --temperature 0`. Prompts are 8,216–8,239 / 2,071–2,116 tokens. There is one server per (mode, context) leg, and concurrency steps 1→64 inside it.
**`nsys` method:** Nsight Systems 2026.1.3 `launch --trace=cuda,nvtx,osrt --cuda-graph-trace=node`. Load comes from N streaming requests with long `max_tokens`. Each capture is a 3 s `nsys start/stop` window that opens 4 s after **every** stream has emitted a real content token, so it is steady decode with no prefill. Kernel buckets come from an explicit kernel→bucket map built from RC1 source (`harness/nsys_analyze.py`). "Exclusive" time is the part of a kernel's interval during which no other kernel runs. Windows are counted as `resident_plan` launches / 40, falling back to LM-head launches / 8 when the plan is not launched every layer.

> [!IMPORTANT]
> **RTX 5090 bottom line**
> 1. **DFlash2 crosses below plain between `c=4` and `c=8`.** On 8K aggregate E2E, DF2 vs plain is **+46.8% / +12.0% / −2.6% / −4.1% / −1.9% / −22.5%** at c=1/4/8/16/32/64. At 2K it is −6.3% / −2.9% / −0.6% at c=16/32/64. The drafter kernels are not the cost, since they run ≤1% exclusive on a side stream. The cost is the **target verifying ~63 rows at c≥16** (a 64-row allocation with `--max-running 64`) against 16/32 rows plain, and **verify-window cost is ~linear in rows**: about +0.45–0.5 ms per row.
> 2. **32 GB VRAM cliff at 8K c=64.** c=32 at 8K is fully resident (peak 30.2 GB DF2 / 27.3 GB plain). At c=64 the elastic KV **evicts experts** (10,240 → 7,131 DF2 / 8,520 plain slots), and the verifier switches to the host-doorbell graph. `wait_flag_ge_kernel` becomes **62% of GPU kernel time** and aggregate decode falls to **597 / 771 tok/s**, below c=16. At 2K, c=64 stays fully resident and reaches **1,659 / 1,652 tok/s** (dl=1.00, zero spare draft rows).
> 3. **The same top kernels as PRO 6000 internal run (8-row tiling).** These are `hc_fused_kernel` (#1 at every c, 81 → 648 launches per window, ~29% of the window at 64 rows), the Q8_0 LM head (ceil(rows/8) launches of ~0.5 ms, **100% exclusive**), `rec_split_seg_kernel` (166 µs at 64 rows, 96–98% exclusive) and `dense_tc_pair` (100% exclusive). MoE NVFP4 GEMM is 24–34% of kernel time but mostly overlapped (gate_up stream 20% exclusive). `resident_plan` is **≤1.5% of the window**.
> 4. **`ncu` is blocked on `RTX 5090 box`.** It returns `ERR_NVGPUCTRPERM` (`RmProfilingAdminOnly: 1`, no sudo). Grid, block, register and SMEM data come from nsys and `cuobjdump --dump-resource-usage`.


## B.1 Concurrency sweep (`c=1..64`, 8K and 2K, DFlash2 vs plain)

| ctx | mode | c | Agg E2E tok/s | Agg decode tok/s (client) | Steady agg decode (engine) | Per-user decode | TTFT s | Eff. rows/window | ms/window | Cycle ms (win+between) | Passes/s | dl | Acc % | Peak VRAM MiB | Expert slots (min) | CPU experts/layer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | DF2 | 1 | 425.4 | 526.7 | 524.6 | 526.7 | 0.46 | — | 4.77 | — | 209.7 | 2.50 | 56.2 | 23,366 | 10240 | — |
| 8K | DF2 | 4 | 622.7 | 695.1 | 488.9 | 126.3 | 1.85 | 18.1 | 11.81 | 31.4 | 46.5 | 2.83 | 49.6 | 24,070 | 10240 | 0.0 |
| 8K | DF2 | 8 | 716.0 | 900.0 | 723.1 | 94.7 | 3.68 | 34.8 | 18.41 | 32.2 | 35.9 | 2.70 | 47.7 | 25,128 | 10240 | 0.0 |
| 8K | DF2 | 16 | 827.3 | 912.3 | 1,316.4 | 83.3 | 7.36 | 62.8 | 29.06 | 32.7 | 30.5 | 2.73 | 58.0 | 26,890 | 10240 | 0.0 |
| 8K | DF2 | 32 | 932.7 | 1,059.9 | 1,196.6 | 38.6 | 14.70 | 62.8 | 29.62 | 60.1 | 21.4 | 1.78 | 76.4 | 30,226 | 10240 | 0.0 |
| 8K | DF2 | 64 | 496.8 | 499.3 | 597.0 | 9.9 | 29.40 | 63.9 | 98.85 | 109.1 | 9.5 | 1.04 | 76.2 | 31,056 | 7131 | 41.9 |
| 8K | plain | 1 | 289.8 | 333.1 | 332.4 | 333.1 | 0.46 | — | 3.01 | — | 332.4 | 1.00 | — | 20,712 | 10240 | — |
| 8K | plain | 4 | 555.7 | 665.9 | 630.6 | 158.3 | 1.83 | 4.0 | 5.23 | 8.5 | 158.2 | 1.00 | — | 21,346 | 10240 | 0.0 |
| 8K | plain | 8 | 735.1 | 766.8 | 916.7 | 115.1 | 3.65 | 8.0 | 7.16 | 12.2 | 115.1 | 1.00 | — | 22,274 | 10240 | 0.0 |
| 8K | plain | 16 | 863.0 | 1,096.3 | 1,133.5 | 71.2 | 7.28 | 15.9 | 11.17 | 20.2 | 71.1 | 1.00 | — | 23,946 | 10240 | 0.0 |
| 8K | plain | 32 | 950.7 | 1,075.1 | 1,358.7 | 42.6 | 14.55 | 31.9 | 19.11 | 33.3 | 42.6 | 1.00 | — | 27,332 | 10240 | 0.0 |
| 8K | plain | 64 | 640.8 | 644.3 | 770.8 | 12.1 | 29.03 | 63.6 | 70.72 | 98.8 | 12.1 | 1.00 | — | 31,046 | 8520 | 23.1 |
| 2K | DF2 | 16 | 1,091.1 | 1,102.8 | 1,232.1 | 80.4 | 2.52 | 61.1 | 28.17 | 34.1 | 29.7 | 2.70 | 56.9 | 30,512 | 10240 | 0.0 |
| 2K | DF2 | 32 | 1,292.3 | 1,350.0 | 1,347.7 | 43.2 | 5.02 | 63.2 | 29.54 | 43.8 | 24.3 | 1.77 | 75.4 | 30,528 | 10240 | 0.0 |
| 2K | DF2 | 64 | 1,456.9 | 1,461.1 | 1,659.3 | 25.9 | 10.01 | 64.0 | 33.74 | 43.2 | 25.9 | 1.00 | 26.7 | 30,534 | 10240 | 0.0 |
| 2K | plain | 16 | 1,164.0 | 1,215.2 | 1,236.2 | 77.7 | 2.43 | 15.9 | 11.13 | 14.2 | 77.7 | 1.00 | — | 27,496 | 10240 | 0.0 |
| 2K | plain | 32 | 1,331.2 | 1,492.3 | 1,487.2 | 46.6 | 4.83 | 31.9 | 19.00 | 23.2 | 46.7 | 1.00 | — | 27,522 | 10240 | 0.0 |
| 2K | plain | 64 | 1,466.2 | 1,536.8 | 1,651.6 | 25.9 | 9.65 | 63.7 | 33.59 | 43.0 | 25.9 | 1.00 | — | 27,562 | 10240 | 0.0 |

*Columns:*
- **Agg E2E** is total completion tokens divided by wall time per cell (median of 2 reps, mean of 3 workloads). It is the robust throughput metric and includes serialized prefill: 64 × 8K prompts at about 18K tok/s gives a ~29 s TTFT.
- **Steady agg decode** and **cycle** come from the engine's own 256-window telemetry blocks with `slots ≥ 0.9c`. They are reliable for plain. For DF2 at c=4–32 there are only 4–13 steady blocks, and "between windows" absorbs interleaved prefill, so treat those DF2 steady numbers as noisy.
- **dl** is tokens kept per slot per window. **Acc** is accepted / offered drafts. **Expert slots (min)** is the smallest resident expert cache logged during the cell.
- The c=1 DF2 decode (526.7 tok/s) sits about 9% below the earlier run's 576 tok/s. Two settings differ: `--max-running 64` here (8 there) and 1,024-token generations here (400 there).

#### DFlash2 vs plain crossover

| ctx | c | DF2 E2E | plain E2E | DF2 vs plain E2E | DF2 steady agg | plain steady agg | DF2 vs plain steady | DF2 rows vs plain rows | DF2 extra VRAM MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 1 | 425.4 | 289.8 | **+46.8%** | 524.6 | 332.4 | +57.8% | — vs 1.0 | +2,654 |
| 8K | 4 | 622.7 | 555.7 | **+12.0%** | 488.9 | 630.6 | -22.5% | 18.1 vs 4.0 | +2,724 |
| 8K | 8 | 716.0 | 735.1 | **-2.6%** | 723.1 | 916.7 | -21.1% | 34.8 vs 8.0 | +2,854 |
| 8K | 16 | 827.3 | 863.0 | **-4.1%** | 1,316.4 | 1,133.5 | +16.1% | 62.8 vs 15.9 | +2,944 |
| 8K | 32 | 932.7 | 950.7 | **-1.9%** | 1,196.6 | 1,358.7 | -11.9% | 62.8 vs 31.9 | +2,894 |
| 8K | 64 | 496.8 | 640.8 | **-22.5%** | 597.0 | 770.8 | -22.5% | 63.9 vs 63.6 | +10 |
| 2K | 16 | 1,091.1 | 1,164.0 | **-6.3%** | 1,232.1 | 1,236.2 | -0.3% | 61.1 vs 15.9 | +3,016 |
| 2K | 32 | 1,292.3 | 1,331.2 | **-2.9%** | 1,347.7 | 1,487.2 | -9.4% | 63.2 vs 31.9 | +3,006 |
| 2K | 64 | 1,456.9 | 1,466.2 | **-0.6%** | 1,659.3 | 1,651.6 | +0.5% | 64.0 vs 63.7 | +2,972 |

Traced cross-check from the nsys windows (tokens per window ÷ traced cycle) agrees:

| c (8K) | DF2 tok/ms | plain tok/ms | DF2 vs plain |
|---:|---:|---:|---:|
| 8 | 0.889 | 0.988 | −10.0% |
| 16 | 1.199 | 1.240 | −3.3% |
| 32 | 1.497 | 1.490 | +0.5% |

**Crossover: DF2 helps at c≤4 and is neutral-to-negative from c=8 up on the 5090.** At c=64 neither mode drafts usefully: at 2K, dl=1.00 with 0.006 drafts offered per window. DF2 still carries +2.7–3.0 GB of VRAM, which on 32 GB pulls the expert-eviction cliff earlier. This matches PRO 6000 internal run, where plain was +7.7/+15.6/+10.0% at c=8/16/32 with `df2_max_t=8`.

## B.2 VRAM boundary on 32 GB (8K)

- **Fully resident through c=32 at 8K.** Peak VRAM is 30,226 MiB (DF2) / 27,332 MiB (plain) with all 10,240 expert slots resident and 0 CPU experts. KV and state cost about 210 MiB per 8K slot (DF2 c=16→32: +3,336 MiB for 16 slots), so the estimated fully resident ceiling is **~40 slots DF2 / ~48 slots plain at 8K**. c=48 was not measured.
- **c=64 at 8K is VRAM-capped.** There was no OOM: the elastic KV backs 64 × ~8.3K cells by lending expert-cache slots. Peak reaches 31,056 / 31,046 MiB, and the expert cache drops to **7,131 (DF2) / 8,520 (plain)** slots. At startup the engine reported *"the other 3.25 GiB of KV are the expert cache's last 1972 slots until a request needs them"* (`speed/probe_mr64_9k_server.log`). Per layer per window the verifier then does 359 VRAM hits + **42 CPU experts** (DF2) or 429 + 23 (plain). It flipped between the doorbell and zero-doorbell graphs 6 times per leg. Window time is 98.9 / 70.7 ms against 33.7 ms fully resident at 2K c=64.
- **Full c=64 fully-resident profiles were therefore taken at 2K** (peak 30.5 GB DF2 / 27.6 GB plain).
- **PRO 6000 (96 GB) does not need a new c=32/64 8K run.** Internal run already measured it fully resident at 37.6 GB.

## B.3 `nsys` bucket breakdown (% of summed GPU kernel time, steady 3 s decode windows)

| cell | GPU busy | idle ≥100 µs gaps (ms / 3 s) | 1a MoE NVFP4 GEMM+plan | 1b router + hc_fused | 2 GDN | 3 QSA int8 | 4 dense proj + LM head | 5 DFlash2 draft/commit | 6 norm/elem/copy/**sync-wait** | cudaStreamSync calls | graph instantiate (n / ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DF2 8K c=1 | 92.17% | 124 | 19.2% | 20.3% | 16.6% | 7.6% | 22.3% | 11.4% | 2.5% | 1156 | 0 / 0.0 |
| DF2 8K c=8 | 87.94% | 333 | 24.1% | 21.5% | 6.0% | 3.0% | 33.5% | 9.8% | 2.1% | 1439 | 63 / 15.4 |
| DF2 8K c=16 | 92.31% | 214 | 27.7% | 24.2% | 7.2% | 3.4% | 27.0% | 8.8% | 1.8% | 1625 | 46 / 28.7 |
| DF2 8K c=32 | 94.15% | 159 | 26.2% | 22.6% | 10.4% | 3.3% | 24.9% | 10.9% | 1.6% | 2815 | 15 / 2.6 |
| DF2 8K c=64 † | 97.38% | 66 | 6.9% | 9.9% | 5.0% | 1.9% | 10.2% | 0.6% | 65.6% | 1914 | 0 / 0.0 |
| DF2 2K c=64 | 89.8% | 284 | 26.8% | 23.9% | 11.1% | 3.4% | 26.0% | 1.4% | 7.4% | 5040 | 1 / 12.6 |
| plain 8K c=1 | 94.84% | 3 | 19.8% | 24.7% | 18.5% | 10.0% | 23.8% | 0.0% | 3.2% | 965 | 0 / 0.0 |
| plain 8K c=8 | 87.92% | 299 | 31.8% | 19.9% | 7.0% | 6.0% | 26.3% | 0.0% | 9.0% | 3706 | 0 / 0.0 |
| plain 8K c=16 | 89.42% | 282 | 30.6% | 22.2% | 6.7% | 5.4% | 31.4% | 0.0% | 3.8% | 4230 | 0 / 0.0 |
| plain 8K c=32 | 88.71% | 312 | 33.5% | 21.8% | 7.6% | 3.7% | 30.7% | 0.0% | 2.7% | 4630 | 0 / 0.0 |
| plain 8K c=64 † | 93.82% | 166 | 12.1% | 13.1% | 6.4% | 2.5% | 13.3% | 0.0% | 52.7% | 2452 | 0 / 0.0 |
| plain 2K c=64 | 90.61% | 262 | 29.3% | 25.6% | 11.4% | 3.6% | 28.1% | 0.0% | 2.0% | 5282 | 0 / 0.0 |


† marks partial residency at 8K c=64: bucket 6 is dominated by `wait_flag_ge_kernel`, the GPU spinning on host CPU-expert work (DF2: 3,442 waits × 570 µs = 1,964 ms of a 2,970 ms span), plus `copy_rows_from_mapped_kernel`.

## B.4 Per-window kernel cost (ms per target window, launches per window in parentheses)

| cell | windows / 3 s | cycle ms (traced) | GPU busy | HC fused | router BF16 | MoE GU | MoE down | SwiGLU (PDL) | resident_plan | LM head Q8_0 | GDN rec | GDN commit | QSA attn | DF2 wgemm | DF2 norm_pack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DF2 8K c=1 | 577 | 5.25 | 92.17% | 1.26 (81) | 0.22 (62) | 0.70 (40) | 0.39 (40) | 0.16 (80) | 0.11 (40) | 0.39 (1) | 0.12 (8) | 0.33 (1) | 0.30 (20) | 0.45 (37) | 0.03 (2) |
| DF2 8K c=8 | 124 | 24.29 | 87.94% | 6.71 (401) | 0.66 (62) | 3.84 (40) | 2.57 (40) | 1.48 (80) | 0.30 (40) | 2.37 (5) | 0.61 (30) | 0.86 (1) | 0.61 (20) | 2.21 (37) | 0.07 (2) |
| DF2 8K c=16 | 83 | 36.45 | 92.31% | 10.89 (648) | 1.19 (62) | 5.43 (40) | 3.39 (40) | 4.37 (80) | 0.54 (40) | 4.05 (8) | 1.07 (30) | 1.73 (1) | 1.11 (20) | 2.61 (37) | 0.68 (2) |
| DF2 8K c=32 | 79 | 38.11 | 94.15% | 10.94 (648) | 1.20 (62) | 5.51 (40) | 3.43 (40) | 4.52 (80) | 0.55 (40) | 4.07 (8) | 1.64 (30) | 3.35 (1) | 1.21 (20) | 2.35 (37) | 2.23 (2) |
| DF2 2K c=64 | 75 | 40.09 | 89.8% | 10.64 (652) | 1.02 (62) | 5.14 (52) | 3.23 (52) | 4.20 (92) | 0.38 (28) | 3.93 (8) | 5.02 (30) | 0.32 (1) | 1.33 (20) | 0.27 (6) | 0.27 (1) |
| plain 8K c=1 | 966 | 3.14 | 94.84% | 1.03 (81) | 0.13 (62) | 0.36 (40) | 0.23 (40) | 0.20 (80) | 0.10 (40) | 0.33 (1) | 0.00 (0) | 0.05 (1) | 0.27 (20) | 0.00 (0) | 0.00 (0) |
| plain 8K c=8 | 374 | 8.10 | 87.92% | 1.42 (81) | 0.32 (62) | 1.51 (40) | 0.90 (40) | 0.17 (80) | 0.14 (40) | 0.47 (1) | 0.52 (30) | 0.05 (1) | 0.22 (20) | 0.00 (0) | 0.00 (0) |
| plain 8K c=16 | 234 | 12.90 | 89.42% | 2.99 (162) | 0.41 (62) | 2.51 (40) | 1.77 (40) | 0.19 (80) | 0.16 (40) | 0.99 (2) | 0.89 (30) | 0.10 (1) | 0.36 (20) | 0.00 (0) | 0.00 (0) |
| plain 8K c=32 | 141 | 21.48 | 88.71% | 5.54 (315) | 0.60 (62) | 3.78 (40) | 2.53 (40) | 2.82 (80) | 0.24 (40) | 1.91 (4) | 1.92 (29) | 0.17 (1) | 0.63 (20) | 0.00 (0) | 0.00 (0) |
| plain 2K c=64 | 81 | 37.05 | 90.61% | 10.58 (640) | 1.20 (62) | 5.25 (40) | 3.28 (40) | 4.33 (80) | 0.53 (40) | 3.94 (8) | 4.88 (30) | 0.30 (1) | 1.33 (20) | 0.00 (0) | 0.00 (0) |


**Row scaling (plain 8K):** rows 4 / 8 / 16 / 32 → window 5.2 / 7.2 / 11.2 / 19.1 ms (engine, uninstrumented). That is about **0.45–0.5 ms per extra verify row** on top of ~3.2 ms fixed. Most of the slope comes from launches that scale with ceil(rows/8):
- `hc_fused` makes 2 reads × ceil(T/8) × 40 layers of launches (81 → 162 → 315 → 640 per window).
- The LM head makes ceil(T/8) launches of ~0.5 ms each.
- `rec_split_seg` grows from 20 µs (8 rows) to 166 µs (64 rows).

#### Exclusive (critical-path) time: the same 3 s windows

| kernel | DF2 8K c=32 total → exclusive ms | DF2 2K c=64 | plain 8K c=32 |
|---|---|---|---|
| `hc_fused_kernel` | 867 → **259 (30%)** | 798 → 238 (30%) | 779 → 286 (37%) |
| `native_q80_mma_kernel` (LM head) | 322 → **322 (100%)** | 295 → 295 (100%) | 268 → 268 (100%) |
| `dense_tc_pair_kernel` | 185 → **185 (100%)** | 171 → 171 (100%) | 174 → 174 (100%) |
| `rec_split_seg_kernel` (GDN) | 130 → 125 (96%) | 377 → **368 (98%)** | 270 → 255 (95%) |
| `native_down_stream_kernel` | 272 → 106 (39%) | 243 → 128 (53%) | 356 → 25 (7%) |
| `native_gu_stream_kernel` | 437 → 87 (20%) | 386 → 80 (21%) | 525 → 61 (12%) |
| `attn_chunk_v2` (QSA int8) | 86 → 86 (100%) | 88 → 88 (100%) | 79 → 79 (99%) |
| `gdn_commit_layers_seg_kernel` (DF2 accept replay) | 265 → 55 (21%) | — | — |
| `swiglu_q8_1_entries_pdl_kernel` | 336 → **4 (1%)** | 303 → 5 (2%) | 362 → 0 (0%) |
| `wgemm_kernel` (DF2 context/draft) | 187 → **2 (1%)** | — | — |
| `norm_pack_kernel` (DF2, 59 CTAs) | 176 → **0 (0%)** | — | — |

The large SwiGLU "duration" at T≥20 (2.8–4.5 ms per window) is a PDL pre-launch artifact. The kernel is resident while it waits on `griddepcontrol` behind gate_up stream, and it is not on the critical path.

#### Top-15 kernels (by summed kernel time; calls per window; launch geometry, registers and dynamic SMEM from CUPTI)

**DF2 8K c=1** — span 3027 ms, GPU busy 92.17%, kernel-sum 4203 ms, 577.0 windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `hc_fused_kernel` | HC/router | 17.3 | 81.0 | 15.6 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 2 | `native_gu_multi_kernel` | MoE | 9.6 | 40.0 | 17.4 | 128x24x1 × 256x1x1 | 59 | 0 |
| 3 | `k_mid` | GDN | 8.4 | 21.5 | 28.5 | 170x1x1 × 512x1x1 | 128 | 101376 |
| 4 | `wgemm_kernel` | DF2 | 6.1 | 37.1 | 12.0 | 160x1x1 × 128x1x1 | 120 | 65536 |
| 5 | `native_mmvq_multi_kernel` | dense/head | 5.6 | 116.0 | 3.5 | 512x1x1 × 32x4x1 | 96 | 0 |
| 6 | `native_down_multi_kernel` | MoE | 5.3 | 40.0 | 9.7 | 64x24x1 × 256x1x1 | 77 | 0 |
| 7 | `dense_tc_one_kernel` | dense/head | 5.0 | 38.5 | 9.5 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 8 | `gdn_commit_layers_dyn_kernel` | GDN | 4.5 | 1.0 | 329.7 | 32x1x1 × 32x4x1 | 156 | 0 |
| 9 | `qproj_half_kernel` | dense/head | 3.0 | 20.0 | 10.9 | 170x1x1 × 256x1x1 | 64 | 57984 |
| 10 | `native_q80_mma_kernel` | dense/head | 3.0 | 0.5 | 443.4 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 11 | `bf16_f32_mmvf_multi_kernel` | HC/router | 2.9 | 60.0 | 3.5 | 1x1x1 × 256x1x1 | 40 | 0 |
| 12 | `dense_tc_pair_kernel` | dense/head | 2.6 | 8.5 | 22.4 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 13 | `kernel` | DF2 | 2.5 | 1.0 | 183.8 | 1940x1x1 × 384x1x1 | 168 | 34432 |
| 14 | `attn_chunk_v2` | QSA | 2.5 | 10.0 | 17.9 | 33x2x8 × 256x1x1 | 116 | 38400 |
| 15 | `native_small_q80_kernel` | dense/head | 2.4 | 0.5 | 338.1 | 248320x1x1 × 32x4x1 | 64 | 0 |

**DF2 8K c=8** — span 3018 ms, GPU busy 87.94%, kernel-sum 4258 ms, 124.2 windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `hc_fused_kernel` | HC/router | 19.6 | 401.3 | 16.7 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 2 | `native_gu_stream_kernel` | MoE | 11.2 | 40.0 | 96.0 | 170x1x1 × 256x1x1 | 244 | 46080 |
| 3 | `native_mmvq_multi_kernel` | dense/head | 8.3 | 107.5 | 26.4 | 512x1x1 × 32x4x1 | 80 | 0 |
| 4 | `native_down_stream_kernel` | MoE | 7.5 | 40.0 | 64.2 | 340x1x1 × 256x1x1 | 115 | 23040 |
| 5 | `native_q80_mma_kernel` | dense/head | 6.6 | 4.6 | 489.2 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 6 | `native_mmvq_tiles_kernel` | dense/head | 6.5 | 120.0 | 18.6 | 256x4x1 × 32x4x1 | 128 | 0 |
| 7 | `wgemm_kernel` | DF2 | 6.5 | 37.2 | 59.5 | 160x1x1 × 256x1x1 | 138 | 65536 |
| 8 | `dense_tc_one_kernel` | dense/head | 5.3 | 297.2 | 6.2 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 9 | `dense_tc_pair_kernel` | dense/head | 4.3 | 148.7 | 10.0 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 10 | `swiglu_q8_1_entries_pdl_kernel` | MoE | 4.0 | 40.0 | 34.4 | 608x1x1 × 256x1x1 | 27 | 0 |
| 11 | `gdn_commit_layers_seg_kernel` | GDN | 2.5 | 1.0 | 850.9 | 32x34x1 × 32x4x1 | 166 | 0 |
| 12 | `bf16_f32_mmvf_multi_kernel` | HC/router | 1.9 | 62.0 | 10.6 | 1x5x1 × 256x1x1 | 78 | 0 |
| 13 | `rec_split_seg_kernel` | GDN | 1.8 | 30.0 | 20.3 | 128x38x1 × 128x1x1 | 166 | 0 |
| 14 | `attn_chunk_v2` | QSA | 1.6 | 10.0 | 54.0 | 33x2x38 × 256x1x1 | 118 | 38400 |
| 15 | `dense_tc_tile_kernel` | dense/head | 1.6 | 49.5 | 10.8 | 170x1x1 × 256x1x1 | 64 | 57984 |

**DF2 8K c=16** — span 3026 ms, GPU busy 92.31%, kernel-sum 4149 ms, 83.0 windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `hc_fused_kernel` | HC/router | 21.8 | 648.0 | 16.8 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 2 | `native_gu_stream_kernel` | MoE | 10.9 | 40.0 | 135.9 | 170x1x1 × 256x1x1 | 244 | 46080 |
| 3 | `swiglu_q8_1_entries_pdl_kernel` | MoE | 8.2 | 40.0 | 102.4 | 1024x1x1 × 256x1x1 | 27 | 0 |
| 4 | `native_q80_mma_kernel` | dense/head | 8.1 | 8.0 | 506.4 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 5 | `native_down_stream_kernel` | MoE | 6.8 | 40.0 | 84.8 | 340x1x1 × 256x1x1 | 115 | 23040 |
| 6 | `native_mmvq_tiles_kernel` | dense/head | 6.1 | 120.0 | 25.3 | 256x8x1 × 32x4x1 | 128 | 0 |
| 7 | `dense_tc_one_kernel` | dense/head | 6.0 | 480.0 | 6.3 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 8 | `wgemm_kernel` | DF2 | 5.2 | 37.0 | 70.5 | 160x1x1 × 256x1x1 | 166 | 65536 |
| 9 | `dense_tc_pair_kernel` | dense/head | 4.6 | 240.0 | 9.7 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 10 | `gdn_commit_layers_seg_kernel` | GDN | 3.5 | 1.0 | 1731.6 | 32x64x1 × 32x4x1 | 166 | 0 |
| 11 | `bf16_f32_mmvf_multi_kernel` | HC/router | 2.4 | 62.0 | 19.3 | 1x8x1 × 256x1x1 | 78 | 0 |
| 12 | `rec_split_seg_kernel` | GDN | 2.1 | 30.0 | 35.6 | 128x64x1 × 128x1x1 | 166 | 0 |
| 13 | `attn_chunk_v2` | QSA | 2.0 | 10.0 | 98.8 | 33x2x64 × 256x1x1 | 118 | 38400 |
| 14 | `dense_tc_tile_kernel` | dense/head | 1.7 | 80.0 | 10.5 | 170x1x1 × 256x1x1 | 64 | 57984 |
| 15 | `norm_pack_kernel` | DF2 | 1.4 | 2.0 | 338.4 | 50x1x1 × 512x1x1 | 54 | 0 |

**DF2 8K c=32** — span 3020 ms, GPU busy 94.15%, kernel-sum 4260 ms, 79.2 windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `hc_fused_kernel` | HC/router | 20.4 | 648.5 | 16.9 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 2 | `native_gu_stream_kernel` | MoE | 10.2 | 40.0 | 137.8 | 170x1x1 × 256x1x1 | 244 | 46080 |
| 3 | `swiglu_q8_1_entries_pdl_kernel` | MoE | 7.9 | 40.0 | 106.1 | 1024x1x1 × 256x1x1 | 27 | 0 |
| 4 | `native_q80_mma_kernel` | dense/head | 7.6 | 8.0 | 510.0 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 5 | `native_down_stream_kernel` | MoE | 6.4 | 40.0 | 85.8 | 340x1x1 × 256x1x1 | 115 | 23040 |
| 6 | `gdn_commit_layers_seg_kernel` | GDN | 6.2 | 1.0 | 3313.6 | 32x64x1 × 32x4x1 | 166 | 0 |
| 7 | `native_mmvq_tiles_kernel` | dense/head | 5.7 | 120.1 | 25.4 | 256x8x1 × 32x4x1 | 128 | 0 |
| 8 | `dense_tc_one_kernel` | dense/head | 5.6 | 480.2 | 6.3 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 9 | `wgemm_kernel` | DF2 | 4.4 | 37.4 | 63.0 | 160x1x1 × 256x1x1 | 166 | 65536 |
| 10 | `dense_tc_pair_kernel` | dense/head | 4.3 | 240.3 | 9.7 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 11 | `norm_pack_kernel` | DF2 | 4.1 | 2.0 | 1102.7 | 59x1x1 × 512x1x1 | 54 | 0 |
| 12 | `rec_split_seg_kernel` | GDN | 3.0 | 30.0 | 54.6 | 128x64x1 × 128x1x1 | 166 | 0 |
| 13 | `bf16_f32_mmvf_multi_kernel` | HC/router | 2.2 | 62.0 | 19.3 | 1x8x1 × 256x1x1 | 78 | 0 |
| 14 | `attn_chunk_v2` | QSA | 2.0 | 10.0 | 108.5 | 33x2x64 × 256x1x1 | 118 | 38400 |
| 15 | `dense_tc_tile_kernel` | dense/head | 1.6 | 80.0 | 10.6 | 170x1x1 × 256x1x1 | 64 | 57984 |

**plain 8K c=32** — span 3022 ms, GPU busy 88.71%, kernel-sum 3968 ms, 140.7 windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `hc_fused_kernel` | HC/router | 19.6 | 314.8 | 17.6 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 2 | `native_gu_stream_kernel` | MoE | 13.2 | 38.3 | 97.5 | 170x1x1 × 256x1x1 | 244 | 46080 |
| 3 | `native_mmvq_tiles_kernel` | dense/head | 12.2 | 116.6 | 29.6 | 256x4x1 × 32x4x1 | 128 | 0 |
| 4 | `swiglu_q8_1_entries_pdl_kernel` | MoE | 9.1 | 40.0 | 64.3 | 512x1x1 × 256x1x1 | 27 | 0 |
| 5 | `native_down_stream_kernel` | MoE | 9.0 | 38.9 | 65.0 | 340x1x1 × 256x1x1 | 115 | 23040 |
| 6 | `rec_split_seg_kernel` | GDN | 6.8 | 29.1 | 65.7 | 128x32x1 × 128x1x1 | 166 | 0 |
| 7 | `native_q80_mma_kernel` | dense/head | 6.7 | 3.8 | 495.5 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 8 | `dense_tc_one_kernel` | dense/head | 5.6 | 232.3 | 6.8 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 9 | `dense_tc_pair_kernel` | dense/head | 4.4 | 115.7 | 10.7 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 10 | `bf16_f32_mmvf_multi_kernel` | HC/router | 2.1 | 60.2 | 10.0 | 1x4x1 × 256x1x1 | 78 | 0 |
| 11 | `attn_chunk_v2` | QSA | 2.0 | 10.0 | 56.3 | 33x2x32 × 256x1x1 | 118 | 38400 |
| 12 | `dense_tc_tile_kernel` | dense/head | 1.7 | 38.6 | 12.2 | 170x1x1 × 256x1x1 | 64 | 57984 |
| 13 | `block_scores_seg_kernel` | QSA | 1.1 | 9.7 | 31.7 | 256x2x1 × 256x1x1 | 46 | 0 |
| 14 | `rec_norm_kernel` | misc/sync | 0.9 | 29.1 | 9.1 | 256x1x1 × 128x1x1 | 32 | 0 |
| 15 | `native_swiglu_quantize_q8_1_kernel` | MoE | 0.9 | 40.0 | 6.3 | 64x1x1 × 256x1x1 | 20 | 0 |

**DF2 2K c=64 (fully resident)** — span 3007 ms, GPU busy 89.8%, kernel-sum 3655 ms, 75.0 windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `hc_fused_kernel` | HC/router | 21.8 | 652.4 | 16.3 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 2 | `native_gu_stream_kernel` | MoE | 10.6 | 52.3 | 98.5 | 170x1x1 × 256x1x1 | 244 | 46080 |
| 3 | `rec_split_seg_kernel` | GDN | 10.3 | 30.2 | 166.2 | 128x64x1 × 128x1x1 | 166 | 0 |
| 4 | `swiglu_q8_1_entries_pdl_kernel` | MoE | 8.3 | 52.3 | 77.3 | 1024x1x1 × 256x1x1 | 27 | 0 |
| 5 | `native_q80_mma_kernel` | dense/head | 8.1 | 8.0 | 491.7 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 6 | `native_down_stream_kernel` | MoE | 6.6 | 52.3 | 61.9 | 340x1x1 × 256x1x1 | 115 | 23040 |
| 7 | `dense_tc_one_kernel` | dense/head | 6.0 | 483.2 | 6.1 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 8 | `native_mmvq_tiles_kernel` | dense/head | 5.6 | 120.8 | 22.6 | 256x8x1 × 32x4x1 | 128 | 0 |
| 9 | `dense_tc_pair_kernel` | dense/head | 4.7 | 241.7 | 9.4 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 10 | `wait_flag_ge_kernel` | misc/sync | 4.4 | 36.7 | 58.9 | 1x1x1 × 1x1x1 | 16 | 0 |
| 11 | `attn_chunk_v2` | QSA | 2.4 | 10.1 | 116.1 | 33x2x64 × 256x1x1 | 118 | 38400 |
| 12 | `bf16_f32_mmvf_multi_kernel` | HC/router | 2.1 | 62.4 | 16.3 | 1x8x1 × 256x1x1 | 78 | 0 |
| 13 | `dense_tc_tile_kernel` | dense/head | 1.7 | 80.5 | 10.2 | 170x1x1 × 256x1x1 | 64 | 57984 |
| 14 | `resident_plan_kernel` | MoE | 0.8 | 28.3 | 13.4 | 1x1x1 × 1024x1x1 | 57 | 0 |
| 15 | `gdn_commit_layers_seg_kernel` | GDN | 0.7 | 1.0 | 317.1 | 32x64x1 × 32x4x1 | 166 | 0 |

**DF2 8K c=64 (partial residency)** — span 2970 ms, GPU busy 97.38%, kernel-sum 3177 ms, — windows

| # | kernel | bucket | % kernel time | calls/window | avg µs | grid × block | regs | dyn SMEM B |
|---:|---|---|---:|---:|---:|---|---:|---:|
| 1 | `wait_flag_ge_kernel` | misc/sync | 61.8 | 3442 | 570.5 | 1x1x1 × 1x1x1 | 16 | 0 |
| 2 | `hc_fused_kernel` | HC/router | 9.2 | 18592 | 15.7 | 170x1x1 × 256x1x1 | 212 | 100352 |
| 3 | `rec_split_seg_kernel` | GDN | 4.6 | 861 | 171.0 | 128x64x1 × 128x1x1 | 166 | 0 |
| 4 | `native_q80_mma_kernel` | dense/head | 3.4 | 224 | 481.9 | 15520x1x1 × 256x1x1 | 80 | 0 |
| 5 | `native_gu_stream_kernel` | MoE | 2.7 | 2294 | 37.5 | 170x1x1 × 256x1x1 | 244 | 46080 |
| 6 | `dense_tc_one_kernel` | dense/head | 2.5 | 13776 | 5.8 | 128x1x1 × 768x1x1 | 73 | 54144 |
| 7 | `swiglu_q8_1_entries_pdl_kernel` | MoE | 2.4 | 2294 | 32.5 | 1024x1x1 × 256x1x1 | 27 | 0 |
| 8 | `dense_tc_pair_kernel` | dense/head | 2.0 | 6888 | 9.3 | 170x1x1 × 256x1x1 | 117 | 64128 |
| 9 | `native_down_stream_kernel` | MoE | 1.7 | 2294 | 23.9 | 340x1x1 × 256x1x1 | 115 | 23040 |
| 10 | `copy_rows_from_mapped_kernel` | misc/sync | 1.6 | 1147 | 45.2 | 512x1x1 × 128x1x1 | 38 | 0 |
| 11 | `native_mmvq_tiles_kernel` | dense/head | 1.5 | 3444 | 13.8 | 256x8x1 × 32x4x1 | 128 | 0 |
| 12 | `attn_chunk_v2` | QSA | 1.0 | 287 | 115.4 | 33x2x64 × 256x1x1 | 118 | 38400 |
| 13 | `copy_i32_from_mapped_kernel` | misc/sync | 0.8 | 1292 | 20.4 | 1x1x1 × 128x1x1 | 16 | 0 |
| 14 | `dense_tc_tile_kernel` | dense/head | 0.7 | 2296 | 10.1 | 170x1x1 × 256x1x1 | 64 | 57984 |
| 15 | `bf16_f32_mmvf_multi_kernel` | HC/router | 0.7 | 1780 | 12.9 | 1x8x1 × 256x1x1 | 78 | 0 |


## B.5 internal run gating metrics (requested addendum)

1. **`resident_plan_kernel` (Ticket #1 / `000-run`).**
   - DF2 8K: c=16 is 44.9 ms per 3.03 s (3,320 calls × 13.5 µs = **0.54 ms per window, 1.5% of the traced cycle**). c=32 is 43.3 ms (13.65 µs per call, 0.55 ms per window, **1.4%**).
   - c=64 at 2K: DF2 0.38 ms per window (1.0%, only 4.9% exclusive). Plain 43.0 ms per 3 s (13.3 µs, 0.53 ms per window, **1.4%**).
   - c=64 at 8K: **not launched**. The partial-residency doorbell path replaces it.
   - **Ceiling for Ticket #1 on 5090: ≤1.5% of the window.** It is valid as a cleanup, not as a throughput lever.
2. **Exposed DF2 commit/draft (Ticket #2 / `000-run`).**
   - DF2-only kernel time per window: c=16 5.2 ms (wgemm 2.61 + norm_pack 0.68 + gdn_commit 1.73 + FP4 0.21); c=32 8.1 ms; c=64 2K 0.6 ms.
   - **Exposed** (exclusive) DF2 time at c=32 is only **~0.7 ms per window (1.9%)**, mostly `gdn_commit_layers_seg`: wgemm is 1% exclusive and norm_pack 0%.
   - Verify rows / dl / drafts offered / kept per window:
     - c=16: 62.8 / 2.73 / 47.0 / 43.1
     - c=32: 62.8 / 1.78 / 31.7 / 55.3
     - c=64 at 2K: 64.0 / **1.00** / **0.006** / 64.0
     - c=64 at 8K: 63.9 / 1.04 / 3.4 / 63.1
   - Zero spare rows at c=64 is confirmed, yet DF2 vs plain at 2K c=64 is only −0.6% E2E. **On 5090 the DF2 penalty at c=8..32 comes from verifying ~63 target rows, not from exposed drafter work.** Internal run handles that and complements internal run.
3. **`native_{gu,down}_stream_kernel` DRAM/L2/TMA counters: not collectable** (`ERR_NVGPUCTRPERM`, see B.6). What nsys and SASS show:
   - GU stream takes 98–138 µs per launch at 63–64 rows: 170 CTAs × 256 threads, 244 registers, 46,080 B dynamic SMEM, 1 CTA per SM. Down stream takes 62–86 µs: 340 × 256, 115 registers, 23,040 B, 2 CTAs per SM.
   - Uniform top-8 routing at T=64 (~222 unique experts × 1.18 MB GU) would need more than the 1.79 TB/s peak in 138 µs. So real routing is correlated: fewer unique experts, and the kernel is likely near the DRAM roof at c≥16.
   - Both kernels are only 7–53% exclusive. **No group histogram is emitted** by the RC1 engine log, so Ticket #4 still needs the counters (PRO 6000 `ncu` also failed under sudo, see A.4).
4. **Graph instantiation, eviction and sync under memory pressure (c=32/64).**
   - `cudaGraphInstantiate` per 3 s: DF2 c=8 **63** (15.4 ms; 62 `cudaGraphExecDestroy`), c=16 46 (28.7 ms), c=32 15 (2.6 ms), c=64 8K 0, 2K c=64 1. Plain: 0 at every c. This is **drafter graph-cache churn** (8-entry cache).
   - Target batch graphs are captured once per exact row width ("captured the batch window for N rows"), and **no target-graph evictions occurred** in any leg. The internal run cross-mode eviction defect was not triggered at these shapes.
   - Under the 8K c=64 memory pressure the verifier flipped **6 times** between the doorbell and zero-doorbell graphs per leg.
   - `cudaStreamSynchronize` per 3 s: 2,815 (DF2 c=32, max 31.7 ms), 1,914 (DF2 c=64 8K), 5,040 (DF2 2K c=64), 5,282 (plain 2K c=64).
   - GPU idle gaps ≥100 µs: 159 ms (5.3%) at DF2 c=32, 284 ms (9.5%) at DF2 2K c=64, 262 ms (8.7%) at plain 2K c=64.

## B.6 Nsight Compute (`ncu`) on `RTX 5090 box`

`ncu` 2026.2.1 attached to both the Python server and the RC1 engine process, then stopped with `==ERROR== ERR_NVGPUCTRPERM … performance counters`. The driver has `RmProfilingAdminOnly: 1` and `RTX 5090 box` has no sudo. Logs are in `ncu/`. Hardware counters (DRAM bytes, L2 hit rate, tensor-pipe activity, stall reasons) therefore need either an admin-enabled box or a driver parameter change by the owner. Launch geometry, registers, SMEM and stack were collected from nsys (CUPTI) and `cuobjdump --dump-resource-usage` instead (`sass/`). For example, `hc_fused_kernel<7,0>` uses 212 registers + 100,352 B dynamic SMEM → 1 CTA per SM (8 warps) and one 170-CTA wave. `resident_plan_kernel` uses 57 registers and 25,604 B static SMEM. No spills are recorded in the key kernels.

## B.7 Ranked bottleneck levers (RTX 5090) and queue actions

| Rank | Lever | 5090 evidence | Planning gain | Queue |
|---:|---|---|---|---|
| 1 | **`hc_fused` M=16/32/64 native tiling** (one launch per HC read) | #1 kernel at every c. 81→648 launches per window. 10.6–10.9 ms of a 37–40 ms window at 64 rows (~29%), 5.5 of 21.5 ms at 32 rows. 30–37% exclusive | +10–25% decode at c≥16 | existing **`002-hc-fused-wide-m64-tiling-sm120` (P2)**; 5090 evidence appended |
| 2 | **Q8_0 LM head: lift the `ncols≤8` cap to an M=32/64 MMA** (read the 540 MB head once) | ceil(rows/8) × ~0.5 ms launches = 3.9–4.1 ms per window at 64 rows, **100% exclusive** | +9–10% at 64 rows, +7% at 32 | existing **`003-lm-head-q80-mma-wide-m64-sm120` (P3)**; appended |
| 3 | **32 GB elastic-KV expert-residency floor** (queue or admit fewer slots instead of evicting experts) | 8K c=64: experts 10,240→7,131/8,520, `wait_flag_ge` 62% of GPU time, 597/771 tok/s vs 1,316–1,359 at c=16–32 | **+70–120%** for oversubscribed 8K c=64 on 5090/16 GB | **new `005-sm120-32gb-elastic-kv-expert-residency-floor` (P5)** |
| 4 | **GDN `rec_split_seg` wide-c + `dense_tc_pair` M64** | rec 166 µs at 64 rows (5.0 ms per window, 98% exclusive); `dense_tc_pair` 100% exclusive (6% of span) | +10–20% at c≥32 | existing **`004-gdn-rec-split-seg-and-dense-tc-m64-sm120` (P4)**; appended |
| 5 | **DF2 live-slot crossover: plain rounds at ≥8 live slots, verify-row cap** | DF2 −2.6/−4.1/−1.9% E2E at c=8/16/32, 63 verify rows at c≥16, +2.9 GB VRAM | +2–6% at c=8–32, plus VRAM headroom | **new `006-sm120-df2-live-slot-crossover-plain` (P6)** |
| — | Deprioritized | `resident_plan` ≤1.5%. SwiGLU PDL time is an overlap artifact (≤2% exclusive). Drafter wgemm/norm_pack ≤1% exclusive. QSA int8 attention 3–4% at 8K | — | no new card |

The PRO 6000 (internal run) and the 5090 agree on the top-three kernels, so cards 002–004 are cross-card. Cards 005 and 006 are new from the 5090.

## B.8 Receipts

`private recipe repo` → `receipts/rtx5090-rc1-high-conc-profile-20261204/`:
- `speed/sweep_summary.json` plus `speed/<leg>/` (receipts, server and engine logs, `board.csv`, cells)
- `nsys/perwin_summary.json` plus `nsys/<cell>/c*_summary.json` and `*_summary_kernels.csv` (all kernels), plus `nsys_rep.sha256` (raw `.nsys-rep`, 115 MB, kept at `rtx5090:<work>/qwen4-work/profile/nsys/`)
- `ncu/` (permission probe), `sass/` (resource usage), `harness/` (`leg.sh`, `prof.sh`, `load.py`, `nsys_analyze.py`, `perwin.py`, `sweep_agg.py`, `ncu_probe.sh`)
- `binary.sha256`

**Caveats:** `--cuda-graph-trace=node` timing and the engine's own window telemetry differ. For example, at DF2 c=8 the traced cycle is 24.3 ms against an 18.4 ms engine window, and the engine's "between windows" also absorbs interleaved prefill. So the nsys per-window ms are for ranking only, and throughput claims use the uninstrumented sweep. On plain, the nsys agent dropped the connection after the first capture of a session, so plain c=16/32/64 at 8K were captured one server per cell. The earlier run's 8K c=1/4/8 ABBA remains the parity-qualified baseline.
