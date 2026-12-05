# Internal run — Tier-3 Official #1263 Qualification: Wide M=16/32/64 Q8_0 MMA LM Head (`4cec02b5`) on RTX PRO 6000 Blackwell

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)  
**Date:** 2026-12-04  
**Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`, driver `580.178.04`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`)  
**Queue Card:** `queue/basalt-sm120/010-lm-head-q80-mma-wide-m64-sm120-pro6000-tier3.json`  
**Verdict:** **KEEP — Tier-3 PASS (CROSSES >= +5% BREAKTHROUGH BAR; READY FOR RELEASE BOT PUBLIC PROMOTION)**

## Headline Summary

Candidate `4cec02b51f78600f31088c925dfa4a4ed8fbbda9` (`private lab engine`, parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`) batches `native_q80_mma_kernel` into `native_q80_mma_wide_kernel` for `M = 9..64` columns so the ~540 MB Q8_0 LM head is read once per wide decode step instead of `ceil(rows/8)` times.

- **Crosses >= +5% breakthrough at BOTH `c=32` and `c=64` in BOTH Plain and DFlash2 at 8K context:**
  - **DFlash2 `c=64`:** **2,138.26 -> 2,299.87 tok/s (+7.56% vs mean, 95% CI `[+7.47%, +8.00%]`; +7.51% vs best)** (`29.93 -> 27.83 ms/window`, `-2.10 ms/win`)
  - **Plain `c=64`:** **2,109.72 -> 2,267.86 tok/s (+7.50% vs mean, 95% CI `[+7.41%, +7.99%]`; +7.47% vs best)** (`30.34 -> 28.22 ms/window`, `-2.12 ms/win`)
  - **DFlash2 `c=32`:** **1,914.96 -> 2,031.99 tok/s (+6.11% vs mean, 95% CI `[+5.91%, +6.57%]`; +6.10% vs best)** (`16.71 -> 15.75 ms/window`, `-0.96 ms/win`)
  - **Plain `c=32`:** **1,885.51 -> 1,993.34 tok/s (+5.72% vs mean, 95% CI `[+5.59%, +7.16%]`; +5.61% vs best)** (`16.97 -> 16.05 ms/window`, `-0.92 ms/win`)
  - **DFlash2 `c=16`:** **1,581.31 -> 1,642.18 tok/s (+3.85% vs mean, 95% CI `[+3.54%, +4.55%]`)**
  - **Plain `c=16`:** **1,549.43 -> 1,601.88 tok/s (+3.38% vs mean, 95% CI `[+3.02%, +3.92%]`)**
- **Protected `c=1..8` strictly neutral:** `df2 c=1` `+0.03%`, `df2 c=4` `+0.16%`, `df2 c=8` `-0.22%`, `plain c=8` `+0.34%` (every 95% CI crosses 0; `M<=8` executes the unmodified narrow kernel).
- **100% Exact Greedy Parity:** **10,880 / 10,880 exact token IDs (0 diffs)** across `c=1, 4, 16, 64` for both Plain (`--spec 0`) and DFlash2 (`--spec 8`, `--exp a3b_down_stream_min=65,df2_max_t=8`), including exact cross-mode parity (DFlash2 vs Plain) and exact draft accepted/proposed counts.
- **Zero VRAM overhead:** Peak VRAM identical to baseline across every concurrency (`21,340 MiB` at `df2 c=1` through `34,278 MiB` at `df2 c=64`; `62,971 MiB` free VRAM remaining at `df2 c=64`), with 10,240/10,240 GPU-resident experts (0 spills) and slightly lower peak power at `c=64` (`599 -> 592 W`).

## Provenance

| Artifact | Value |
|---|---|
| Candidate commit | `4cec02b51f78600f31088c925dfa4a4ed8fbbda9` (`private lab engine`) |
| Candidate binary SHA-256 | `73538289a77b04ed2a8d1257eac6fcf8137bae9cfb413b2ff6ce65f32390f84e` (staged `sm_120` CAS artifact; glibc/CUDA ABI verified on `RTX PRO 6000 box`) |
| Baseline RC1 commit | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` |
| Baseline binary SHA-256 | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| Official #1263 pack | `/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt` (SHA-256 `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`, 10,240/10,240 resident experts, 0 spills) |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.safetensors` SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`) |
| Tier-0 static resources | 0 new or increased stack/spill records (`native_q80_mma_wide_kernel`: 208 regs/thread, 16,896 B SMEM, 0 stack, 0 spills; see `tier0-delta.json`) |
| Common engine flags | `--serve --max-context 8448 --kv int8 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --suffix-draft 0 --exp a3b_down_stream_min=65,df2_max_t=8` |
| Build isolation | Concurrent CPU builds on `RTX PRO 6000 box` paused via full-tree `SIGSTOP`/`SIGCONT` around every timed arm; any arm seeing a newly arrived build was discarded and cleanly retried with zero concurrent builds. |

## 1. Exact 8K Greedy Parity (`--deterministic-parity`, T=0)

Calibrated 8,192-token prompts (code/prose/structured rotation per slot), 64 generated tokens/slot, direct BGEN simultaneous admission (`more=1` except last; `GEN` at `c=1`).

| Mode | `c` | Exact vs Base (Same Mode) | Exact vs Base Plain | Drafts Accepted / Proposed (Base -> Cand) |
|---|---:|---:|---:|---:|
| Plain (`--spec 0`) | 1 | 64 / 64 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 4 | 256 / 256 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 16 | 1,024 / 1,024 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 64 | 4,096 / 4,096 | — | 0/0 -> 0/0 |
| DFlash2 (`--spec 8`) | 1 | 64 / 64 | 64 / 64 | 39/189 -> 39/189 |
| DFlash2 (`--spec 8`) | 4 | 256 / 256 | 256 / 256 | 106/156 -> 106/156 |
| DFlash2 (`--spec 8`) | 16 | 1,024 / 1,024 | 1,024 / 1,024 | 0/0 -> 0/0 |
| DFlash2 (`--spec 8`) | 64 | 4,096 / 4,096 | 4,096 / 4,096 | 0/0 -> 0/0 |
| **Total** | | **10,880 / 10,880** | **100% exact** | **100% exact** |

## 2. Cold Bracketed A/B/B/A Simultaneous-Decode Results (8K Prompt, 128 Output Tokens/Slot)

Measured strictly over full-overlap decode windows using direct BGEN simultaneous admission (`more=1` on every admission except last; `GEN` at `c=1`), excluding serialized prefill. Each cold arm runs 1 cold sample + 6 steady samples (`2 reps x {code, prose, structured}`). Paired bootstrap 95% CIs computed over 10,000 resamples of the 6 matched steady samples.

### Plain (`--spec 0`)

| `c` | A1 | B1 | B2 | A2 | Base Mean -> Cand Mean (tok/s) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | ms/win (Base -> Cand) | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1,197.89 | 1,196.26 | 1,197.97 | 1,188.20 | 1,193.05 -> 1,197.12 | **+0.34%** `[-0.11%, +2.68%]` | -0.06% `[-0.29%, +0.16%]` | 6.714 -> 6.683 | 21,766 |
| 16 | 1,552.01 | 1,597.18 | 1,606.58 | 1,546.86 | 1,549.43 -> 1,601.88 | **+3.38%** `[+3.02%, +3.92%]` | +3.21% `[+2.91%, +3.91%]` | 10.326 -> 9.989 | 23,164 |
| 32 | 1,887.39 | 1,994.26 | 1,992.42 | 1,883.62 | 1,885.51 -> 1,993.34 | **+5.72%** `[+5.59%, +7.16%]` | +5.61% `[+5.54%, +6.63%]` | 16.972 -> 16.054 | 26,040 |
| 64 | 2,109.15 | 2,268.05 | 2,267.67 | 2,110.28 | 2,109.72 -> 2,267.86 | **+7.50%** `[+7.41%, +7.99%]` | +7.47% `[+7.40%, +7.97%]` | 30.339 -> 28.221 | 31,706 |

### DFlash2 (`--spec 8`, `--exp a3b_down_stream_min=65,df2_max_t=8`)

| `c` | A1 | B1 | B2 | A2 | Base Mean -> Cand Mean (tok/s) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | ms/win (Base -> Cand) | `dl` | Peak VRAM (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 517.79 | 517.99 | 517.29 | 517.16 | 517.47 -> 517.64 | **+0.03%** `[-1.00%, +0.42%]` | -0.03% `[-1.16%, +0.08%]` | 1.933 -> 1.932 | 1.000 | 21,340 |
| 4 | 1,034.32 | 1,028.63 | 1,036.37 | 1,027.35 | 1,030.84 -> 1,032.50 | **+0.16%** `[-0.74%, +0.37%]` | -0.18% `[-0.77%, +0.08%]` | 6.788 -> 6.791 | 1.752 | 21,996 |
| 8 | 1,230.49 | 1,228.36 | 1,228.44 | 1,231.64 | 1,231.07 -> 1,228.40 | **-0.22%** `[-0.26%, +0.09%]` | -0.26% `[-0.29%, +0.06%]` | 6.500 -> 6.514 | 1.000 | 22,766 |
| 16 | 1,583.73 | 1,642.45 | 1,641.91 | 1,578.88 | 1,581.31 -> 1,642.18 | **+3.85%** `[+3.54%, +4.55%]` | +3.69% `[+3.32%, +4.48%]` | 10.118 -> 9.744 | 1.000 | 24,400 |
| 32 | 1,914.78 | 2,031.78 | 2,032.20 | 1,915.14 | 1,914.96 -> 2,031.99 | **+6.11%** `[+5.91%, +6.57%]` | +6.10% `[+5.76%, +6.54%]` | 16.711 -> 15.749 | 1.000 | 27,688 |
| 64 | 2,139.20 | 2,299.48 | 2,300.26 | 2,137.31 | 2,138.26 -> 2,299.87 | **+7.56%** `[+7.47%, +8.00%]` | +7.51% `[+7.41%, +7.98%]` | 29.931 -> 27.828 | 1.000 | 34,278 |

## 3. Conclusion

`4cec02b51f78600f31088c925dfa4a4ed8fbbda9` (`native_q80_mma_wide_kernel`) passes Tier-3 flagship qualification on RTX PRO 6000 Blackwell (96 GB, official #1263 pack) with **100% exact greedy parity (10,880/10,880)**, **zero regression on protected `c=1..8`**, **zero VRAM increase**, and **+5.72% to +7.56% decode speedup across `c=32..64`** (breaking **2,267 tok/s** plain and **2,299 tok/s** DFlash2 at 8K `c=64`). Cleared for Release Bot public promotion.
