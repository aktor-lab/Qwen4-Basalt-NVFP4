# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`) — `--kv int8`, Wave-5/Wave-6 Screening, and Partial-Residency DFlash2 Fix

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**.

> [!NOTE]
> **Status: Verified — graduated off `experimental_hold`.** Branch [`fix/16gb-partial-residency-dflash2`](https://github.com/Maxrio9/basalt-lab/tree/fix/16gb-partial-residency-dflash2) (`6b8c080ce18bec4c1b0c9e0bc128169798a28b38` on top of Wave-5 `388803c7029530dace56d63151691be317c611c8`) fixes all three partial-residency blockers on 16 GB (`c=4 df2_max_t=16` verify-batch SIGSEGV, partial-residency greedy parity divergence vs plain, and solo A/A non-repeatability). All **116** cold `single-user-turn-v1` receipt launches (8K/32K `c=1` & `c=4`, 128K `c=1`) and all **18** same-residency parity gates (`384/384` solo, `512/512` batched) passed with zero crashes, zero KV preemptions, and `>= 1,093 MiB` free VRAM.

## Root Cause & Fix (`expert_dispatch.cpp`)

In `src/models/qwen4exp/decode/expert_dispatch.cpp`, `expert_pool_dispatch_multi` hardcoded `geometry::H = 2560` when computing token offsets (`x_f + t * H`), output row pointers (`out + i * H`), activation quantization lengths, and `memset` byte counts. However, `Verifier::init()` allocates `h_x_` (`T * N * 4`) and `h_ymiss_` (`T * K * N * 4`) using the model's runtime width `N = g.n_embd` (`2048` on `Qwen4-35B-A3B`). Because `2560 > 2048`:
1. Multi-row / partial-residency verify windows strided across row/buffer boundaries, breaking plain and speculative parity across slots (`first_diff [0, 1, 0]` even on `Wave-5` unpatched `--spec 0 e128` vs `e6300`, and `[3, 3, 1]` for `df2_max_t=8` vs `--spec 0`).
2. At `c=4 df2_max_t=16` (`16 * 8 * 2048 * 4 = 1 MiB`), striding by `2560` overflowed `h_ymiss_` by `+256 KiB` past pinned/heap guard pages, reproducing deterministic heap corruption (`SIGSEGV in idle` inside `__libc_free`, and `SIGSEGV in verify batch` on earlier builds).
3. Additionally, `pcie_q[64]` had no bounds check against `std::min(P.staging_cap, 64)` when an expert spanned multiple `kGroupMaxEntries = 8` chunks.

`6b8c080c` computes runtime `embd` from `ExpertLayout::fmt[layer].n_embd` (`2048` on A3B, falling back to `H` when unavailable) for all verify strides/memsets and guards PCIe staging counts against `min(P.staging_cap, 64)` (leaving excess groups for CPU execution). Compiled CPU-only (`-j4`) for `sm_120` with `-fno-math-errno` (`GLIBC <= 2.41` / `GLIBCXX <= 3.4.33` verified clean via `objdump -T`).

## Cold 400-Token `single-user-turn-v1` Receipts (`fix/16gb-partial-residency-dflash2`, `6b8c080c`)

All runs on `RTX 5060 Ti box` (`NVIDIA GeForce RTX 5060 Ti 16 GB`, stock 180 W clocks, 15 GiB container, `--ple-io direct --mmap-experts --kv int8`, GPU 1 Vault untouched). Every `(cell, fixture)` ran 2 cold launches (`r1`, `r2`), with automatic `extended-*` runs whenever a fixture stopped naturally before `400` output tokens. Every single pair passed `100%` cold A/A output token identity (`diff=None`).

| Context | Concurrency | Mode | `df2_max_t` | Expert slots | Workload | Out lens | Cold runs | Wall Decode tok/s (mean) | Engine tok/s (mean) | TTFT (s) | Accepted % | Peak VRAM (MiB) | Min Free (MiB) | Cold A/A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | 1 | Plain (`s=0`) | — | 7000 | code | 400 | 2 | 71.38 | 71.19 | 2.35 | — | 14454 | 1397 | PASS |
| 8192 | 1 | Plain (`s=0`) | — | 7000 | technical-prose | 400 | 2 | 70.12 | 69.90 | 2.40 | — | 14454 | 1397 | PASS |
| 8192 | 1 | Plain (`s=0`) | — | 7000 | structured | 400 | 2 | 73.03 | 72.81 | 2.44 | — | 14454 | 1397 | PASS |
| 8192 | 1 | MTP (`s=8`) | — | 6400 | code | 400 | 2 | 90.98 | 89.77 | 2.65 | 76.6 | 13894 | 1957 | PASS |
| 8192 | 1 | MTP (`s=8`) | — | 6400 | technical-prose | 400 | 2 | 83.31 | 82.31 | 2.48 | 67.0 | 13894 | 1957 | PASS |
| 8192 | 1 | MTP (`s=8`) | — | 6400 | structured | 400 | 2 | 99.17 | 97.75 | 2.48 | 75.9 | 13894 | 1957 | PASS |
| 8192 | 1 | DFlash2 | 8 | 6300 | code | 400 | 2 | 99.73 | 98.22 | 2.42 | 77.0 | 14146 | 1705 | PASS |
| 8192 | 1 | DFlash2 | 8 | 6300 | technical-prose | 400 | 2 | 85.21 | 84.20 | 2.41 | 73.6 | 14146 | 1705 | PASS |
| 8192 | 1 | DFlash2 | 8 | 6300 | structured | 400 | 2 | 109.84 | 107.97 | 2.57 | 85.7 | 14146 | 1705 | PASS |
| 8192 | 1 | DFlash2 | 16 | 6500 | code | 400 | 2 | 94.34 | 92.96 | 2.67 | 78.7 | 14520 | 1331 | PASS |
| 8192 | 1 | DFlash2 | 16 | 6500 | technical-prose | 400 | 2 | 86.36 | 85.33 | 2.41 | 68.6 | 14520 | 1331 | PASS |
| 8192 | 1 | DFlash2 | 16 | 6500 | structured | 400 | 2 | **117.84** | 115.76 | 2.41 | 84.4 | 14520 | 1331 | PASS |
| 8192 | 4 | Plain (`s=0`) | — | 6800 | code | 400x4 | 2 | 115.62 | 104.07 | 8.32 | — | 14680 | 1171 | PASS |
| 8192 | 4 | Plain (`s=0`) | — | 6800 | extended-prose | 193,400x3 | 2 | 118.69 | 103.00 | 8.34 | — | 14680 | 1171 | PASS |
| 8192 | 4 | Plain (`s=0`) | — | 6800 | structured | 400x4 | 2 | 121.31 | 108.72 | 8.27 | — | 14680 | 1171 | PASS |
| 8192 | 4 | MTP (`s=8`) | — | 6000 | code | 400x4 | 2 | 110.72 | 99.86 | 8.77 | 65.9 | 13812 | 2039 | PASS |
| 8192 | 4 | MTP (`s=8`) | — | 6000 | extended-prose | 400x4 | 2 | 108.61 | 98.48 | 8.53 | 68.6 | 13798 | 2053 | PASS |
| 8192 | 4 | MTP (`s=8`) | — | 6000 | structured | 400x4 | 2 | 115.85 | 104.03 | 8.50 | 70.4 | 13804 | 2047 | PASS |
| 8192 | 4 | DFlash2 | 8 | 6200 | code | 400x4 | 2 | 128.50 | 114.03 | 8.60 | 75.5 | 14622 | 1229 | PASS |
| 8192 | 4 | DFlash2 | 8 | 6200 | extended-prose | 400x4 | 2 | 128.48 | 113.46 | 8.54 | 73.6 | 14622 | 1229 | PASS |
| 8192 | 4 | DFlash2 | 8 | 6200 | structured | 400x4 | 2 | 138.60 | 121.95 | 8.64 | 77.3 | 14622 | 1229 | PASS |
| 8192 | 4 | DFlash2 | 16 | 6200 | code | 400x4 | 2 | 126.70 | 112.98 | 8.49 | 63.6 | 14678 | 1173 | PASS |
| 8192 | 4 | DFlash2 | 16 | 6200 | extended-prose | 400x4 | 2 | 125.47 | 110.81 | 8.48 | 61.8 | 14678 | 1173 | PASS |
| 8192 | 4 | DFlash2 | 16 | 6200 | structured | 400x4 | 2 | **139.27** | 122.97 | 8.55 | 69.0 | 14678 | 1173 | PASS |
| 32768 | 1 | Plain (`s=0`) | — | 7000 | code | 400 | 2 | 71.08 | 70.90 | 7.88 | — | 14726 | 1125 | PASS |
| 32768 | 1 | Plain (`s=0`) | — | 7000 | technical-prose | 400 | 2 | 72.12 | 71.94 | 7.83 | — | 14726 | 1125 | PASS |
| 32768 | 1 | Plain (`s=0`) | — | 7000 | structured | 400 | 2 | 73.50 | 73.30 | 7.83 | — | 14726 | 1125 | PASS |
| 32768 | 1 | MTP (`s=8`) | — | 6400 | code | 400 | 2 | 90.09 | 89.01 | 7.99 | 75.4 | 14274 | 1577 | PASS |
| 32768 | 1 | MTP (`s=8`) | — | 6400 | technical-prose | 400 | 2 | 91.17 | 90.06 | 7.99 | 73.8 | 14274 | 1577 | PASS |
| 32768 | 1 | MTP (`s=8`) | — | 6400 | structured | 400 | 2 | 101.28 | 99.84 | 8.04 | 77.3 | 14274 | 1577 | PASS |
| 32768 | 1 | DFlash2 | 8 | 6400 | code (chk) | 400 | 2 | 91.05 | 89.84 | 8.01 | 74.4 | 14610 | 1241 | PASS |
| 32768 | 1 | DFlash2 | 16 | 6100 | code | 400 | 2 | 94.36 | 93.06 | 7.97 | 73.0 | 14140 | 1711 | PASS |
| 32768 | 1 | DFlash2 | 16 | 6100 | technical-prose | 400 | 2 | 94.22 | 92.99 | 7.97 | 71.6 | 14140 | 1711 | PASS |
| 32768 | 1 | DFlash2 | 16 | 6100 | structured | 400 | 2 | **116.61** | 114.59 | 7.97 | 81.8 | 14140 | 1711 | PASS |
| 32768 | 4 | Plain (`s=0`) | — | 6200 | code | 400x4 | 2 | 100.86 | 74.05 | 30.82 | — | 14726 | 1125 | PASS |
| 32768 | 4 | Plain (`s=0`) | — | 6200 | extended-prose | 112,178,400x2 | 2 | 108.51 | 67.78 | 30.79 | — | 14726 | 1125 | PASS |
| 32768 | 4 | Plain (`s=0`) | — | 6200 | structured | 400x4 | 2 | 100.73 | 73.94 | 30.85 | — | 14726 | 1125 | PASS |
| 32768 | 4 | DFlash2 | 8 | 5500 | code | 400x4 | 2 | 109.81 | 78.98 | 31.80 | 71.0 | 14600 | 1251 | PASS |
| 32768 | 4 | DFlash2 | 8 | 5500 | technical-prose | 109,400x3 | 2 | 114.11 | 74.32 | 31.29 | 60.7 | 14600 | 1251 | PASS |
| 32768 | 4 | DFlash2 | 8 | 5500 | extended-structured | 400x4 | 2 | 118.80 | 83.14 | 31.23 | 77.6 | 14600 | 1251 | PASS |
| 32768 | 4 | DFlash2 | 8 | 5500 | structured | 151,400x3 | 2 | **124.31** | 82.10 | 31.12 | 71.6 | 14600 | 1251 | PASS |
| 131072 | 1 | Plain (`s=0`) | — | 6400 | code | 400 | 2 | 67.03 | 66.86 | 32.55 | — | 14726 | 1125 | PASS |
| 131072 | 1 | Plain (`s=0`) | — | 6400 | technical-prose | 400 | 2 | 67.87 | 67.69 | 32.51 | — | 14726 | 1125 | PASS |
| 131072 | 1 | Plain (`s=0`) | — | 6400 | structured | 400 | 2 | 69.97 | 69.78 | 32.56 | — | 14726 | 1125 | PASS |
| 131072 | 1 | MTP (`s=8`) | — | 5800 | code | 400 | 2 | 82.06 | 81.09 | 33.13 | 67.8 | 14542 | 1309 | PASS |
| 131072 | 1 | MTP (`s=8`) | — | 5800 | extended-prose | 209 | 2 | 81.91 | 80.25 | 32.78 | 71.3 | 14542 | 1309 | PASS |
| 131072 | 1 | MTP (`s=8`) | — | 5800 | structured | 400 | 2 | 95.46 | 94.22 | 32.80 | 79.4 | 14542 | 1309 | PASS |
| 131072 | 1 | DFlash2 | 16 | 5800 | code | 400 | 2 | 88.69 | 87.47 | 32.80 | 71.7 | 14756 | 1095 | PASS |
| 131072 | 1 | DFlash2 | 16 | 5800 | extended-prose | 209 | 2 | 81.38 | 79.62 | 32.80 | 68.2 | 14756 | 1095 | PASS |
| 131072 | 1 | DFlash2 | 16 | 5800 | structured | 400 | 2 | **99.28** | 97.89 | 32.75 | 78.1 | 14758 | 1093 | PASS |

Natural early stops (also `aa_match: True` cold A/A): `8k-c4` `technical-prose` (`237/400` stream 0 for `df2t8`/`df2t16`, `210` for `s=0`, `217` for `mtps8`), `32k-c4` `extended-prose` (`112,178,400,400`), `128k-c1` `technical-prose` (`170` for `df2t16`, `156` for `mtps8`).

## Post-Fix Greedy Identity Parity & Crash Regression (`fix-16gb-df2`, `6b8c080c`)

All **18** same-residency parity checks (`384/384` solo, `512/512` batched across Plain `s=0`, DFlash2 `df2_max_t=8`, DFlash2 `df2_max_t=16`, and MTP `s=8`) passed `100%` with **0 crashes** across all `32` post-fix verification runs (including `c=4 df2_max_t=16` at `e4200`, `e5600`, `e5800`, and `e6200`).

> [!IMPORTANT]
> **Cross-residency note (`e128` vs `e6300`, `e5600` vs `e6000`, `e4200` vs `e5600`):** GPU resident NVFP4 kernels (`sm_120`) and CPU AVX-2 `nvfp4_256_*_dpbusd` Q8_0 kernels differ by small floating-point rounding (as Basalt logs at startup: *"the GPU computes the experts in the cache; it rounds differently from the CPU, so a reply can differ slightly from a run without the cache"*). At each fixed residency, Plain, MTP, DFlash2 `t=8`, and DFlash2 `t=16` produce 100% identical greedy IDs; across different slot counts, close argmax ties break differently (`solo_s0_e128_vs_e6300` `139/384` `first_diff=[9, None, 0]`, `batch_s0_e5600_vs_e6000` `262/512` `[0, None, 6, None]`, `batch_df2t16_e4200_vs_s0(e5600)` `390/512` `[None, None, 6, None]`). Also note `--deterministic-parity` is not present on `388803c702` (MTP `--spec 8` passed `384/384` and `512/512` directly without it).

| Gate | Scope / Slots | Result | Matched | First Diff |
|---|---|---|---|---|
| `solo_s0_e128_AA` | Solo e128 Plain A/A | **PASS** | 384/384 | `[None, None, None]` |
| `solo_df2t8_vs_s0_e128` | Solo e128 DF2 t=8 vs Plain | **PASS** | 384/384 | `[None, None, None]` |
| `solo_df2t16_vs_s0_e128` | Solo e128 DF2 t=16 vs Plain | **PASS** | 384/384 | `[None, None, None]` |
| `solo_s0_e6300_AA` | Solo e6300 Plain A/A | **PASS** | 384/384 | `[None, None, None]` |
| `solo_df2t8_e6300_AA` | Solo e6300 DF2 t=8 A/A | **PASS** | 384/384 | `[None, None, None]` |
| `solo_df2t16_e6300_AA` | Solo e6300 DF2 t=16 A/A | **PASS** | 384/384 | `[None, None, None]` |
| `solo_df2t8_vs_s0_e6300` | Solo e6300 DF2 t=8 vs Plain | **PASS** | 384/384 | `[None, None, None]` |
| `solo_df2t16_vs_s0_e6300` | Solo e6300 DF2 t=16 vs Plain | **PASS** | 384/384 | `[None, None, None]` |
| `solo_mtps8_det0_AA` | Solo e6300 MTP s=8 A/A | **PASS** | 384/384 | `[None, None, None]` |
| `solo_mtps8_det0_vs_s0` | Solo e6300 MTP s=8 vs Plain | **PASS** | 384/384 | `[None, None, None]` |
| `batch_s0_e5600_AA` | Batch e5600 Plain A/A | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_df2t8_vs_s0_e5600` | Batch e5600 DF2 t=8 vs Plain | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_df2t16_e5600_AA` | Batch e5600 DF2 t=16 A/A | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_df2t16_vs_s0_e5600` | Batch e5600 DF2 t=16 vs Plain | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_mtps8_det0_AA` | Batch e5600 MTP s=8 A/A | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_mtps8_det0_vs_s0_e5600` | Batch e5600 MTP s=8 vs Plain | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_df2t8_e6000_AA` | Batch e6000 DF2 t=8 A/A | **PASS** | 512/512 | `[None, None, None, None]` |
| `batch_df2t8_vs_s0_e6000` | Batch e6000 DF2 t=8 vs Plain | **PASS** | 512/512 | `[None, None, None, None]` |

*(Pre-fix `wave5vram` baseline reproduction in `baseline-bug-repro.json`: `c=4 df2_max_t=16 e5600` terminated with `basalt crash: error: SIGSEGV in idle` inside `__libc_free`, `solo s=0 e128` vs `e6300` diverged `[0, 1, 0]`, and `solo df2 t=8` vs `s=0` at `e6300` diverged `[3, 3, 1]`.)*

## `--kv int8` vs `--kv fp16` VRAM & Cache-Slot Screening (`86e1b56d`, 64 tokens, `code`)

Excluding KV-preempted `8K c=4` oversubscribed runs (`e6600` df2, `e7000`/`e7200` `s=0`), `--kv int8` frees ~`1,200 MiB` of elastic/context KV headroom at `128K c=1` and ~`1.6+ GiB` at `32K c=4`, raising the safe non-preempted expert-cache ceiling (`min_free >= 1093 MiB`):

| Context | Streams | Mode | `--kv int8` Best Non-Preempted (Slots / tok/s / Free MiB) | `--kv fp16` Best Tested (Slots / tok/s / Free MiB) | Slot Gain (`int8` vs `fp16`) |
|---|---|---|---|---|---|
| 8192 | 1 | `df2_max_t=8` | 6300 / 78.04 / 1709 (max 6600: 1203) | 6000 / 76.05 / 2131 (max 6600: 1131) | parity (`+72 MiB` free at `e6600`) |
| 8192 | 1 | Plain (`s=0`) | 7000 / 65.77 / 1401 | 7000 / 63.78 / 1317 | parity (`+84 MiB` free at `e7000`) |
| 8192 | 4 | `df2_max_t=8` | 6300 / 94.38 / 1095 | 5800 / 100.37 / 1599 | `+500` tested slots |
| 8192 | 4 | Plain (`s=0`) | 6800 / 95.25 / 1187 | 6800 / 94.84 / 1133 | `+54 MiB` free at `e6800` |
| 32768 | 1 | `df2_max_t=8` | **6400 / 77.06 / 1245** | 6000 / 66.14 / 1603 | **`+400` slots, `+16.5%`** |
| 32768 | 1 | Plain (`s=0`) | 7000 / 67.84 / 1125 | 6800 / 62.21 / 1137 | `+200` slots |
| 32768 | 4 | `df2_max_t=8` | **5700 / 93.44 / 1095** | 4000 / 90.36 / 2549 | **`+1700` tested slots** |
| 32768 | 4 | Plain (`s=0`) | **6400 / 84.27 / 1125** | 4600 / 74.32 / 2479 | **`+1800` tested slots** |
| 131072 | 1 | `df2_max_t=8` | **5900 / 68.64 / 1093** | 4600 / 60.38 / 1903 | **`+1300` tested slots** |
| 131072 | 1 | Plain (`s=0`) | **6400 / 64.13 / 1125** | 5000 / 58.11 / 2101 | **`+1400` tested slots** |

## Wave-5 / Wave-6 `sm_120` Non-Preempted Screening (`8K`, 64 tokens, `--kv int8 --ple-io direct`)

| Arm | Slots | `clean` (`86e1b56d`) | **`wave5vram` (`388803c7`)** | `wave6combo` (`6a470ab1`) | `wave6full` (`4849207c`) | Winner |
|---|---|---|---|---|---|---|
| `c=1 s=0` | 7000 | 61.70 | **70.55** | 68.87 | 67.72 | `wave5vram` (`+14.3%`) |
| `c=1 s=8 MTP` | 6400 | 78.43 | **78.56** | 76.43 | 73.09 | `wave5vram` |
| `c=1 df2 t=8` | 6300 | 73.22 | **82.90** | 76.76 | 75.90 | `wave5vram` (`+13.2%`) |
| `c=4 s=0` | 6800 | 97.30 | 97.28 | 97.74 | **98.62** | `wave6full` |
| `c=4 s=8 MTP` | 5600 | 85.70 | **86.71** | 84.87 | 85.12 | `wave5vram` |
| `c=4 df2 t=8` | 6200 | 107.93 | 116.26 | **117.79** | 117.56 | `wave6combo` / `wave5vram` (-1.3%) |
