# Internal run — wide M=16/32/64 Q8_0 MMA LM Head on RTX PRO 4500

Equal collaborators are Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**KEEP (Tier-2 PASS — crosses >=+5% breakthrough).** Candidate `4cec02b51f78600f31088c925dfa4a4ed8fbbda9` on parent `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` batches `native_q80_mma_kernel` into `native_q80_mma_wide_kernel` for 9-64 columns so the ~540 MB Q8_0 LM head is read once per wide decode step instead of `ceil(rows/8)` times.

- **Primary 8K plain c=32:** **896.72 -> 955.57 aggregate decode tok/s (+6.56%, 95% CI +4.13% to +7.90%)** — crosses the >=+5% breakthrough bar.
- **2K KV-ceiling fallback:** **plain c=32 +6.44%** (839.56 -> 893.66 tok/s), **plain c=64 +6.11%** (953.01 -> 1,011.27 tok/s, breaking 1,000 tok/s on 32 GB PRO 4500), **DFlash2 c=32 +4.25%** (873.50 -> 910.65 tok/s, 95% CI +2.95% to +6.09%).
- **Protected c=1..8:** Neutral across all four cells (`df2-c1` -1.45%, `df2-c4` -0.96%, `df2-c8` -1.28%, `plain-c8` -0.83%; every 95% CI crosses 0; `M<=8` executes the unmodified narrow kernel).
- **Exact greedy parity:** **19,712/19,712 token IDs exact (0 diffs)** across plain and DFlash2 c=1, 4, 16, 32 plus active-draft DFlash2 c=16 and c=32, and bitwise-exact FP32 kernel parity across all 13 tested widths `M=9..64`.
- **Promotion:** Promoted to `RTX PRO 6000 box` (RTX PRO 6000 Blackwell 96 GB) for Tier-3 8K c=32/64 qualification.

## Cold 8K ABBA (prompt=8,192, output=192)

Uses the faster-control rule (`max(A1, A2)` vs `mean(B1, B2)`) with 6 matched samples per arm (2 reps x code/prose/structured) and paired bootstrap 95% intervals.

| Mode | c | A1 | B1 | B2 | A2 | Baseline -> candidate tok/s | Delta | Paired 95% interval | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 8 | 665.42 | 660.49 | 659.28 | 634.49 | 665.42 -> 659.88 | -0.83% | -2.30% to +0.67% | 25,711 |
| Plain | 16 | 793.37 | 799.96 | 815.14 | 797.04 | 797.04 -> 807.55 | +1.32% | -1.22% to +6.18% | 27,353 |
| Plain | 32 | 895.19 | 949.56 | 961.58 | 896.72 | 896.72 -> 955.57 | +6.56% | +4.13% to +7.90% | 29,992 |
| DFlash2 | 1 | 317.84 | 314.31 | 312.19 | 315.57 | 317.84 -> 313.25 | -1.45% | -3.29% to +0.43% | 24,581 |
| DFlash2 | 4 | 535.82 | 545.81 | 523.74 | 539.95 | 539.95 -> 534.78 | -0.96% | -4.17% to +0.20% | 25,775 |
| DFlash2 | 8 | 665.22 | 668.18 | 645.29 | 640.23 | 665.22 -> 656.73 | -1.28% | -3.56% to +3.53% | 27,061 |
| DFlash2 | 16 | 806.33 | 833.78 | 821.52 | 788.56 | 806.33 -> 827.65 | +2.64% | -1.46% to +5.90% | 27,931 |

- *8K `df2-c32` note:* Hit the 32 GB VRAM KV/expert-residency ceiling during arm B1 (`ERR qwen4exp: verify: the zero-doorbell plan met an expert that is not in VRAM (the residency table changed during the window)`). Covered by the 2K fallback below and queued for 96 GB PRO 6000 Tier-3 qualification.

## Cold 2K Fallback ABBA (prompt=2,048, output=192)

| Mode | c | A1 | B1 | B2 | A2 | Baseline -> candidate tok/s | Delta | Paired 95% interval | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 32 | 839.34 | 891.06 | 896.26 | 839.56 | 839.56 -> 893.66 | +6.44% | +2.58% to +7.83% | 27,649 |
| Plain | 64 | 953.01 | 1,015.52 | 1,007.02 | 939.24 | 953.01 -> 1,011.27 | +6.11% | +3.01% to +8.90% | 30,452 |
| DFlash2 | 32 | 842.66 | 906.31 | 915.00 | 873.50 | 873.50 -> 910.65 | +4.25% | +2.95% to +6.09% | 29,342 |

- *2K `df2-c64` note:* Hit 32 GB VRAM OOM during batched drafter allocation (`qwen4exp dflash2: out of VRAM for batched drafter` at 31,037 / 32,623 MiB).

## Correctness, Dispatch & Static Resources

| Check | Mode | c | Exact token IDs | Drafts accepted / proposed (base -> cand) |
|---|---|---:|---:|---:|
| Base parity | Plain | 1 | 128 / 128 | 0/0 -> 0/0 |
| Base parity | DFlash2 | 1 | 128 / 128 | 77/350 -> 77/350 |
| Base parity | Plain | 4 | 512 / 512 | 0/0 -> 0/0 |
| Base parity | DFlash2 | 4 | 512 / 512 | 213/336 -> 213/336 |
| Base parity | Plain | 16 | 2,048 / 2,048 | 0/0 -> 0/0 |
| Base parity | DFlash2 | 16 | 2,048 / 2,048 | 0/0 -> 0/0 |
| Base parity | Plain | 32 | 4,096 / 4,096 | 0/0 -> 0/0 |
| Base parity | DFlash2 | 32 | 4,096 / 4,096 | 0/0 -> 0/0 |
| Active DF2 parity | DFlash2 (active) | 16 | 2,048 / 2,048 | 1,230/2,004 -> 1,230/2,004 |
| Active DF2 parity | DFlash2 (active) | 32 | 4,096 / 4,096 | 1,777/2,487 -> 1,777/2,487 |
| **Total** | | | **19,712 / 19,712** | **100% exact** |

- **Kernel-level parity (`kernel-parity.log`):** Bitwise-equal FP32 outputs for all 13 tested widths `M = 9, 10, 11, 12, 15, 16, 17, 24, 31, 32, 33, 63, 64`.
- **Tier-0 static resources (`tier0-delta.json`):** Zero new or increased stack/spill records across all kernels; `native_q80_mma_wide_kernel` uses 208 registers/thread, 16,896 B SMEM, 0 stack bytes, 0 spill stores/loads.
- **Nsight dispatch verification (`dispatch/`):** At c=16 over 10 decode steps, baseline `native_q80_mma_kernel` launched 20x (18.07 ms total, 903.6 us avg = 1.81 ms/step) vs candidate `native_q80_mma_wide_kernel` 10x (10.57 ms total, 1,056.7 us avg = 1.06 ms/step, **-41.5%** LM-head GPU time at c=16).

## Reproduction

- **Hardware:** `RTX PRO 4500 box`, NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`), driver `620.73.04`, CUDA `13.0.88`, GCC `13.3.0`, lease epoch 10.
- **Baseline:** `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` (binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`).
- **Candidate:** `4cec02b51f78600f31088c925dfa4a4ed8fbbda9` on `private lab engine` (binary SHA-256 `73538289a77b04ed2a8d1257eac6fcf8137bae9cfb413b2ff6ce65f32390f84e`).
- **Local pack digest:** `3e69f13e7853647f0cd6b7a2cda55ea4b106762eb58b506a038472568197af11` (`Qwen4-35B-A3B-NVFP4.basalt`, local RTX PRO 4500 box pack; reused without copying the 45 GB pack from RTX PRO 6000 box).
- **DFlash2 drafter digest:** `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`.
- **Flags:** `--kv int8 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --exp df2_max_t=8,a3b_down_stream_min=65`, plain `--spec 0`, DFlash2 `--spec 8 --dflash2 ...`.
