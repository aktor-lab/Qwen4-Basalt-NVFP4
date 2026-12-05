# RTX PRO 6000 Blackwell 96 GB (`RTX PRO 6000 box`) — Phase 1 (`--kv int8 + df2_solo_policy=0`) & Phase 2 (`#1263` Rebase `40b560297b` Tier-3 ABBA), 2026-12-04

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Outcomes

1. **Phase 1 — Queue `009-pro6000-kv-int8-solo-policy0-wave6`: KEEP (`basalt-pro6000-kv-int8-solo-policy0-wave6-keep`).** Zero-compile runtime switch on `4849207c8c` (`--kv int8 --exp df2_max_t=8,df2_solo_policy=0` vs `--kv fp16`, `--ple-io direct`, 8192 ctx) improves every concurrency in a cold ABBA:
   - **c=1:** E2E `242.80 → 257.62` (**+6.10%**) | pure decode `327.30 → 355.84` (**+8.72%**)
   - **c=4:** E2E `360.07 → 396.48` (**+10.11%**) | pure decode `576.69 → 660.33` (**+14.50%**)
   - **c=8:** E2E `391.12 → 444.42` (**+13.63%**) | pure decode `674.75 → 804.97` (**+19.30%**)
   - Peak VRAM: `22,112 → 21,630 MiB` (`-482 MiB`).
   - Parity: **1024/1024** exact greedy token IDs (`--kv int8` spec=8 vs `--kv int8` spec=0); `399/1024` prefix IDs vs `--kv fp16` spec=0 due to INT8 KV quantization (`struct` 128/128 solo+batch, `code` 78/128 solo & 65/128 batch, `conv`/`prose` diverge at token 0).

2. **Phase 2 — Queue `010-rebase-1263-dflash2-champions-pro6000-tier3`: KEEP (`basalt-pro6000-rebase-1263-dflash2-champions-tier3-keep`).** Cold nested ABBA (`A1 → B1 → C1(t40) → C2(t40) → B2 → A2`) comparing `Maxrio9/basalt-lab` `rebase/qwen4-1263-dflash2-champions` (`40b560297b`) against `4849207c8c` (both `--ple-io direct --kv int8 --spec 8 --dflash2 --exp df2_max_t=8,df2_solo_policy=0`, 8192 ctx):
   - **c=1:** E2E `256.85 → 301.52` (**+17.39%**) | pure decode `351.44 → 439.16` (**+24.96%**)
   - **c=4:** E2E `397.69 → 461.73` (**+16.10%**) | pure decode `680.71 → 874.67` (**+28.49%**)
   - **c=8:** E2E `452.97 → 534.46` (**+17.99%**) | pure decode `821.03 → 1155.15` (**+40.70%**)
   - Peak VRAM: `21,622 → 21,606 MiB` (`-16 MiB`).
   - **Cumulative vs old `4849207c8c --kv fp16` baseline:** c=1 **+24.18% E2E / +34.18% decode**, c=4 **+28.23% E2E / +51.67% decode**, c=8 **+36.65% E2E / +71.20% decode**.

3. **Extra Arm (`df2_max_t=40` vs `df2_max_t=8` on `40b560297b`): REJECT (`basalt-pro6000-rebase-1263-df2-max-t-40-reject`).** In the bracketed cold ABBA (`C1/C2` vs `B1/B2`), `df2_max_t=40` regresses concurrent throughput (**c=4 −1.92% E2E / −4.22% decode**, **c=8 −3.05% E2E / −3.18% decode**) and adds `+514 MiB` peak VRAM (`21,606 → 22,120 MiB`) while tying `B2` at c=1 (`454.71` vs `455.41` pure decode). Keep `df2_max_t=8` on PRO 6000.

## Parity & Pre-#1263 Pack Caveat

| Comparison (4 solo `GEN` + 4 held `BGEN` × 128 greedy IDs = 1024 IDs, `--ple-io direct --kv int8`) | Result |
|---|---|
| `40b560297b` spec=0 vs upstream `af7153c7` spec=0 | **1024/1024 exact** |
| `40b560297b` spec=8 (`df2_max_t=8,df2_solo_policy=0`) vs `af7153c7` spec=0 | **1024/1024 exact** |
| `40b560297b` spec=8 (`df2_max_t=40,df2_solo_policy=0`) vs `af7153c7` spec=0 | **1024/1024 exact** |
| `af7153c7` spec=0 vs `4849207c8c` spec=0 | **337/1024 prefix IDs** (`struct` 128/128 solo+batch; `conv`/`prose` diverge at token 0; `code` at 15 solo / 66 batch) |
| `40b560297b` spec=0 vs `4849207c8c` spec=0 | **337/1024 prefix IDs** (exact same cells and positions as `af7153c7`) |

**Caveat:** Identical to the RTX 5090 qualification (`324/1024` prefix IDs), upstream `#1263` (`af7153c7`) diverges from the pre-`#1263` champion (`4849207c8c` / `9e738488`) on the existing `Qwen4-35B-A3B-NVFP4.basalt` pack (`conv` and `prose` at token 0), and `40b560297b` inherits `af7153c7` bit-for-bit (`1024/1024`). Settle the engine vs pack-converter root cause before any public release claim.

## Summary Table (8192 ctx, 3 workloads × 3 reps × 400 tok, `--calibrate-prompts --answer-room 0 --prompt-cache 0`)

| Arm | c=1 E2E / decode | c=4 E2E / decode | c=8 E2E / decode | Peak VRAM |
|---|---|---|---|---|
| Phase 1 `A` (`4849207c8c`, `--kv fp16`) | 242.80 / 327.30 | 360.07 / 576.69 | 391.12 / 674.75 | 22,112 MiB |
| Phase 1 `B` (`4849207c8c`, `--kv int8, df2_max_t=8,df2_solo_policy=0`) | 257.62 / 355.84 | 396.48 / 660.33 | 444.42 / 804.97 | 21,630 MiB |
| Phase 2 `A` (`4849207c8c`, `--kv int8, df2_max_t=8,df2_solo_policy=0`) | 256.85 / 351.44 | 397.69 / 680.71 | 452.97 / 821.03 | 21,622 MiB |
| **Phase 2 `B` (`40b560297b`, `--kv int8, df2_max_t=8,df2_solo_policy=0`)** | **301.52 / 439.16** | **461.73 / 874.67** | **534.46 / 1155.15** | **21,606 MiB** |
| Phase 2 `C` (`40b560297b`, `--kv int8, df2_max_t=40,df2_solo_policy=0`) | 309.62 / 454.71 | 452.85 / 837.73 | 518.17 / 1118.41 | 22,120 MiB |

## Artifacts & Provenance

- Hardware: `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`
- Binaries (native `RTX PRO 6000 box` builds, gcc 15.2.0 + CUDA 13.1.115):
  - `4849207c8c87c6ea02cdc9becf9b659561848569`: sha256 `c7b85583a3128128969aeec9b222fa2599f533dcc484db9831c1fd22caa08aae`
  - `40b560297b5a9730c86497d266a8801aacdb2d17`: sha256 `a05e43283d9bbb2b8fade0980a1afd7c3b6733772a627960f0f0f8932061802d`
  - `af7153c7a74427d1bcf4e1987166cdaafa551a76`: sha256 `28390ebf66c49eefb7c48cf793abe362e797c6f1e9b1eeffcea7d6da34924fc1`
- Receipts: `phase1/` and `phase2/` in this directory; full server/wire logs on `rtxpro6000:/scratch/work/item13-pro6000-rebase1263/`.
