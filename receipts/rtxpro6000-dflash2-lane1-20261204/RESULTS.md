# Qwen4-35B-A3B NVFP4 + DFlash2 on RTX PRO 6000 box RTX PRO 6000 (Lane 1 Receipts & Wave-8 Handoff)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Hardware, Model, and Protocol

- **GPU / Host:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, `sm_120`, stock 600 W power cap & clocks), RTX PRO 6000 box.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4` + `RadixArk--Qwen4-35B-A3B-Dflash2`.
- **Pinned Server Config:** `--max-context 131072 --kv fp16 --ple-io ram --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --max-running 8 --prompt-cache 0 --answer-room 0`.
- **8K HTTP Bracket:** Exact `8192` input tokens, `c=1,4,8`, workloads `code`, `prose`, `structured`, `reps=3`, `temperature=0.0` (`--answer-room 0` eliminates silent re-prefill present under default `--answer-room auto`). `c=1` reports median stream tok/s; `c=4` and `c=8` report median aggregate tok/s across workloads.
- **Greedy Parity Reference:** Pinned `9e738488` across `4` short fixtures (`512` tokens), `4` batched `c=4` fixtures (`512` tokens), and `3` depth-8K fixtures (`384` tokens), cross-checked against both `9e738488` (`control-short`, `control-batch`, `reference-depth8k`) and same-binary `--spec 0` (`11/11` prompts / `1,408/1,408` tokens total). Full bit-exact verification results are recorded in [`parity_summary.json`](parity_summary.json).

## Verified Progression on `Maxrio9/basalt-lab`

All brackets below ran cleanly at stock clocks before RTX PRO 6000 box yielded GPU 0 to `lease_epoch=4`.

| Branch / Commit (`Maxrio9/basalt-lab`) | Config | `c=1` mean (code / prose / struct) | `c=4` agg mean | `c=8` agg mean | Peak VRAM (MiB) | Parity vs `9e738488` + self0 | Status |
|---|---|---:|---:|---:|---:|---|---|
| `86e1b56d` plain (`bracket-r3-plain`) | `--spec 0` | **221.15** (221.56 / 221.23 / 220.67) | 374.67 | 469.92 | 20504 | PASS (`11/11`) | Reference |
| `86e1b56d` DFlash2 (`bracket-r3-A1/A2`) | `--spec 8 --exp df2_max_t=8` | **337.25** (A1 336.22 / A2 338.27) | 412.24 | 470.91 | 21664 | PASS (`11/11`) | Baseline |
| `lane1/dflash2-stack1` (`6d3b539a`) | `--spec 8` | **364.93** (316.26 / 405.58 / 372.96) | 419.33 | 475.62 | 21676 | PASS (`11/11`) | Superseded |
| `lane1/dflash2-stack2` (`967451b0`) | `--spec 8` | **375.59** (327.15 / 412.54 / 387.09) | 427.57 | 476.17 | 21680 | PASS (`11/11`) | Superseded |
| `lane1/dflash2-stack3-vram` (`c5ff5c32`) | `--spec 8` (`bracket-s3v-B`) | **387.48** (340.68 / 428.72 / 393.05) | 421.64 | 471.68 | 21668 | PASS (`11/11`) | Superseded |
| `lane1/dflash2-carbon2-pro6000` (`aa57fa50`) | `--spec 8 --exp df2_solo_policy=0` | **403.55** (352.53 / 448.64 / 409.49) | **438.76** | 472.89 | 21494 | PASS (`11/11`) | **KEEP** |
| `lane1/dflash2-carbon2-pro6000` (`aa57fa50`) | `--spec 16 --width 16 --exp df2_solo_policy=0` | **407.49** (359.72 / 444.41 / 418.35) | 411.29 | 477.52 | 21790 | PASS (`11/11`) | **KEEP** |
| `lane1/dflash2-carbon2-pro6000` (`aa57fa50`) | `--ple-io mapped --exp ple_gpu_gather=1 --exp df2_while_rounds=8 --exp df2_solo_policy=0` | **403.03** (357.69 / 438.52 / 412.88) | 435.74 | 473.71 | 21720 | PASS | CONDITIONAL |
| `lane1/dflash2-wave7-midchain` (`63ff9475`) | `--spec 8 --exp df2_solo_policy=0` | **404.34** (359.36 / 443.04 / 410.61) | 436.32 | 472.70 | 21680 | PASS (`11/11`) | CONDITIONAL |
| `lane1/dflash2-wave7-midchain` (`63ff9475`) | `--spec 16 --width 16 --exp df2_solo_policy=0` | **408.59** (361.39 / 447.55 / 416.83) | 403.29 | **481.95** | 21802 | PASS (`11/11`) | CONDITIONAL |

Matched bracket comparisons:
- **`lane1/dflash2-carbon2-pro6000` (`aa57fa50`):** `bracket-c2-A1/A2` (`c5ff5c32`) averaged `384.28` `c=1` (`A1 385.74`, `A2 382.82`), `423.55` `c=4` agg, `474.63` `c=8` agg. `aa57fa50` improved `c=1` mean by **+5.01%** at `spec=8` (`403.55`) and **+6.04%** at `spec=16 width=16` (`407.49`), while keeping `c=4` at `+3.59%` (`438.76`) with `spec=8`. Note: `--ple-io mapped --exp ple_gpu_gather=1 --exp df2_while_rounds=8` exercised the CUDA Graph `WHILE` loop in single-stream CLI mode, whereas HTTP `--max-running 8` executes batched graphs (`BGEN`) where `WHILE` is inactive.
- **`lane1/dflash2-wave7-midchain` (`63ff9475`):** Paired against `aa57fa50` `bracket-w7mc-A1/A2` (`A1 405.53`, `A2 403.76`, mean `404.64` `c=1`; `439.78` `c=4`; `473.36` `c=8`), `spec=8` was flat (`404.34`) and `spec=16` reached **`408.59` `c=1`** and **`481.95` `c=8` agg** while trading `c=4` (`403.29`) without `df2_adaptive`.

### Rejected / Superseded Trials (Parity-Checked, Excluded from Stack)

- `lane1/dflash2-clean-hc` (`a194cd4a`): `194.66 tok/s` `c=1` (`-42.3%`); rank-256 `hc_fused` fallback skipped `mixed_tap`, collapsing DFlash2 draft acceptance (`16–21%`).
- `lane1/dflash2-stack3-tma` (`e353a95b`): `377.54 tok/s` `c=1` (`-1.20%` vs `967451b0` `A1/A2` `382.14`), `c=8` `483.41` (`+1.41%`). Superseded by hybrid threshold dispatch (`c5ff5c32` / `aa57fa50`).
- `lane1/dflash2-stack4-pdl-l2` (`52c6daf8`): `371.34 tok/s` `c=1` (`-3.22%` vs `c5ff5c32` `A1/A2` `383.70`) and `-2.7%` prefill (`cross-layer PDL` + `L2 gdn_state` pin).
- `lane1/dflash2-stack5-vhead` (`eb1280c0`): `383.87 tok/s` `c=1` (`-0.57%` vs `c5ff5c32` `A1/A2` `386.08`; two-stage 4+4 `q80p` head net loss vs Q8_0 `native_mmvq` at `0.38–0.39 ms/win` on PRO 6000).
- `lane1/dflash2-wave7-pkmoe` (`87e52f1a`): `390.82 tok/s` `c=1` (`-3.24%` vs `bracket-w7pk-A1/A2` `403.89`), `c=4` `421.53`, `c=8` `455.93`, `21674 MiB`.
- `lane1/dflash2-wave8-hc8fast` (`275ec64a` / `c47d3cc9`): Coalesced 3-kernel scalar `hc8_gr` microbench (`hc8_parity --bench --a3b` `T=1/4/8`). `v2` (`275ec64a`) regressed to `37.1 / 38.2 / 48.7 us` vs baseline `26.3 / 32.9 / 47.2 us` due to `64/128 B` local stack frames; `v3` (`c47d3cc9`, verified `0` stack / `0` spills) improved to `23.9 / 28.4 / 42.8 us` (`1.10–1.16x`) and `427.9 tok/s` native on `profile-one.py --kind gate` (`6.61 ms/win` verify), still bounded by 3-kernel scalar `I2F`. Superseded by true persistent TMA + `mma.f16` `hc_fused_kernel`.

## Profile Bottleneck & Wave-8 Handoff (`lease_epoch=4`)

In [`profile-carbon2-code/profile_summary.txt`](profile-carbon2-code/profile_summary.txt) (`basalt-carbon2` `aa57fa50`, `8192` prompt, `800` generated in `1917 ms` = `417.4 tok/s`, `551/815` drafts accepted), solo GPU verify takes **`6.49 ms/window`** across `128` windows:
- **GDN layers:** `hc-read0` `0.78 ms` + `hc-read1+router` `0.96 ms`
- **QSA layers:** `hc-read0` `0.24 ms` + `hc-read1+router` `0.32 ms`
- **Combined HC reads + router + activation quant:** **`2.30 ms/window` (`35.4%` of GPU verify)**

To eliminate this bottleneck cleanly, branch **`lane1/dflash2-wave8-hcfused-a3b`** ([`200a872b`](https://github.com/Maxrio9/basalt-lab/commit/200a872b5d77788e0c572282785b3673910e8c68)) is pushed to private `Maxrio9/basalt-lab`:
- Instantiates the true persistent TMA + Tensor-Core `mma.f16` `hc_fused_kernel` (`hc_fused_impl.cuh` + `hc_fused.cu`) for `kA3b` (`N=2048, LR=256, NE=256, KT=8, NRT=81`) using `hc_q8_1_store_native` on `xq_sh`, removing the `LR == 256` fallbacks so `mixed_tap`, `dec_hc`, `read_q8`, and `router_hc` run natively on `kA3b`.
- Parameterizes `tests/models/qwen4exp/kernels/hc_fused_parity.cpp` (`--a3b`) preserving strict invariance and stress checks.
- **Unbuilt & untested due to yield:** RTX PRO 6000 box yielded cleanly before compiling or touching GPU 0 for Fleetbot `lease_epoch=4`. Next steps once RTX PRO 6000 box is free: build `200a872b`, run `hc_fused_parity --a3b` + `profile-one.py --kind gate` + `11/11` greedy parity + clean 8K HTTP bracket, then stack `--ple-io vram` (`PleIo::Vram` + `572935cb`/`5e9b180d`/`b7d1ee79`) toward `>= 500.0 tok/s` `c=1`.
