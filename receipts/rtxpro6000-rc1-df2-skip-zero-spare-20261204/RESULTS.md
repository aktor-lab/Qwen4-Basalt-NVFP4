# Internal run (`optbot114`): RC1 DFlash2 Zero-Spare Decode ABBA & Re-Entry Parity on RTX PRO 6000 Blackwell

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)  
**Date:** 2026-12-04  
**Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`)  
**Queue Card:** `queue/basalt-sm120/000-optbot114-rc1-df2-skip-zero-spare.json` (P0 internal run / SM120 High-Concurrency Audit Ticket #2)  
**Verdict:** **REJECT** (does **not** cross the `>= +5%` breakthrough threshold; peak steady-state gain at saturated `c=64` is `+0.06%`, CI95 `[+0.06%, +0.12%]`)

## Provenance

| Artifact | Value |
|---|---|
| Candidate commit | `610f2d7ac7502f3d4af810ffb48cbfab1b13a1b5` (`private lab engine` `opt/qwen4-rc1-df2-skip-zero-spare`) |
| Candidate binary SHA-256 | `a3a236670e47c6bfd4991a27a29e6f045b01cd3cf9b98a21b4cc1fc75e98dc85` |
| Baseline RC1 commit | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` |
| Baseline binary SHA-256 | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| Model pack | Official #1263 `Qwen4-35B-A3B-NVFP4.basalt` (10,240/10,240 resident experts, 0 spills) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (`--spec 8`, `df2_max_t=40`) |
| Common flags | `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --resident-experts --expert-cache 10240` |
| Experimental arms | Same candidate binary `610f2d7ac7`; `A = df2_skip_zero_spare=0`, `B = df2_skip_zero_spare=1`, fixed `a3b_down_stream_min=65,df2_max_t=40` |

## 1. Exact 8K Greedy Parity & Decongestion (`--deterministic-parity`, T=0)

**Status: 100% PASS** across all fixed concurrencies (`c=1, 4, 8, 16, 32, 64` at 8,192-token calibrated prompts, 64 generated tokens/slot) and both `c=64 -> c=1` single-process decongestion tests (`--max-running 64`).

| Cell | `cand_off` vs RC1 `spec=0` | `cand_on` vs RC1 `spec=0` | `cand_off` vs RC1 `spec=8` | Drafts accepted/offered (`off` / `on`) |
|---|---:|---:|---:|---:|
| `c=1` | 64 / 64 | 64 / 64 | 64 / 64 | 39/175 / 39/175 |
| `c=4` | 256 / 256 | 256 / 256 | 256 / 256 | 165/258 / 165/258 |
| `c=8` | 512 / 512 | 512 / 512 | 512 / 512 | 297/510 / 297/510 |
| `c=16` | 1024 / 1024 | 1024 / 1024 | 1024 / 1024 | 521/836 / 521/836 |
| `c=32` | 2048 / 2048 | 2048 / 2048 | 2048 / 2048 | 440/649 / 440/649 |
| `c=64` | 4096 / 4096 | 4096 / 4096 | 4096 / 4096 | 0/0 / 0/0 |

### Single-Process `c=64 -> c=1` Decongestion & Slot Reuse (`--max-running 64`)
- **Natural short-limit completion** (slot 0 `max_new=96`, slots 1–63 `max_new=16`):
  - Saturated 64-row plateau captured (`64` in captured widths; peers `0/0` drafts).
  - Survivor slot 0 token IDs: **96/96 exact match** vs RC1 `spec=0` solo reference and **96/96 exact match** vs `cand_off`.
  - Post-decongestion draft re-entry proven: first solo window emitted `1` token (re-establishing DFlash2 ring context), followed by **17 multi-token verified draft windows**.
- **Canceled peers (`BSTOP 1..63`) + live reused slot 1**:
  - After saturated 64-row plateau (`>=16` tokens on slot 0), all 63 peers were canceled via `BSTOP 1..63`.
  - Survivor slot 0 resumed DFlash2 draft verification (`post_cancel_resumed_drafts=True`) and matched RC1 `spec=0` **96/96**.
  - Reused slot 1 (admitted with a fresh 8K prompt while slot 0 was active) resumed DFlash2 draft verification (`reused_resumed_drafts=True`) with zero stale state and matched RC1 `spec=0` **64/64**.

## 2. Cold OFF/ON/ON/OFF ABBA Decode Results (8,192-Token Prompt, 128 Output Tokens/Slot)

Measured strictly over full-overlap decode windows using the internal run direct BGEN simultaneous-decode fixture (`more=1` on every admission except the last; `GEN` at `c=1`). Prefill skipped.

### Steady-State & Cold Aggregate Throughput (`A1/B1/B2/A2`)

| Concurrency | Steady OFF (`A1/A2` mean) | Steady ON (`B1/B2` mean) | Steady Delta (vs mean / best) | Steady 95% CI | Cold OFF -> ON (Delta) |
|---:|---:|---:|---:|---:|---:|
| `c=1` | 530.81 tok/s | 531.03 tok/s | **+0.04%** / -0.10% | `[-0.07%, +0.14%]` | 730.39 -> 731.93 (+0.21%) |
| `c=8` | 1258.86 tok/s | 1226.85 tok/s | **-2.54%** / -2.60% | `[-4.43%, +8.95%]` | 1090.66 -> 1087.10 (-0.33%) |
| `c=16` | 1462.66 tok/s | 1466.07 tok/s | **+0.23%** / +0.01% | `[-0.18%, +1.35%]` | 1491.35 -> 1449.97 (-2.77%) |
| `c=32` | 1785.70 tok/s | 1786.91 tok/s | **+0.07%** / +0.03% | `[-0.00%, +0.07%]` | 1730.96 -> 1731.18 (+0.01%) |
| `c=64` | 2127.26 tok/s | 2128.48 tok/s | **+0.06%** / +0.05% | `[+0.06%, +0.12%]` | 2106.28 -> 2107.56 (+0.06%) |

*(Note on `c=8`: `B1` experienced a single noisy sample at 1198.17 tok/s while `B2=1255.52`, `A1=1259.55`, `A2=1258.17`, and `dl=2.5125` was identical across all four arms.)*

### Per-Window & Resource Telemetry (Steady-State Medians, Prose Workload Sample Counters)

| `c` | `ms/window` (OFF -> ON) | `passes/s` (OFF -> ON) | Live / Eff Cap | `dl` | Kept / Offered / Accepted / Est. Target Rows | Min Free VRAM | Power Limit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.884 -> 1.884 ms | 530.81 -> 531.04 | 1 / 8 | 1.0000 | 128 / 188 / 82 / 314 | 75,767 MiB | 600 W |
| 8 | 15.967 -> 16.513 ms | 62.63 -> 60.62 | 8 / 40 | 2.5125 | 1,024 / 1,016 / 577 / 1,416 | 74,031 MiB | 600 W |
| 16 | 20.869 -> 20.907 ms | 47.92 -> 47.83 | 16 / 40 | 1.9411 | 2,048 / 1,697 / 999 / 2,529 | 72,477 MiB | 600 W |
| 32 | 20.977 -> 20.970 ms | 47.67 -> 47.69 | 32 / 40 | 1.1812 | 4,096 / 1,347 / 874 / 3,587 | 69,365 MiB | 600 W |
| 64 | 30.086 -> 30.068 ms | 33.24 -> 33.26 | 64 / 64 | 1.0000 | 8,192 / 0 / 0 / 8,064 | 62,731 MiB | 600 W |

## 3. Separate `nsys` `c=64` Decode Trace (`--cuda-graph-trace=node`)

Anchored strictly on 44 consecutive saturated `c=64` decode windows (`gdn_commit_layers_seg_kernel` boundaries, skipping warmup/tail windows):

- **DFlash2 FC/norm/KV scatter vanishes 100% from saturated `c=64` windows:**
  - `wgemm_kernel<1,64,1,256,...>` (DFlash2 5-layer KV proj): `5.02 -> 0.00 launches/win` (**-222.44 µs/win**)
  - `norm_pack_kernel<float>` (DFlash2 FC/norm): `1.00 -> 0.00 launches/win` (**-216.64 µs/win**)
  - `kv_commit_batch_kernel` (DFlash2 5-layer KV scatter): `5.02 -> 0.00 launches/win` (**-118.84 µs/win**)
  - `wgemm_kernel<2,64,1,128,...>` (DFlash2 FC proj): `1.00 -> 0.00 launches/win` (**-54.21 µs/win**)
  - `pack_tap_bf16_kernel` (DFlash2 tap pack): `1.00 -> 0.00 launches/win` (**-8.80 µs/win**)
  - **Total eliminated:** `13.04 -> 0.00 launches/win` and **620.93 µs/win** (`0.621 ms/win`) of DFlash2 GPU work.
- **Quantified exposed commit time:**
  - In uninstrumented ABBA at `c=64`, window time dropped from `30.086 ms/win` to `30.068 ms/win` (**-18 µs/win**, **+0.06%**), proving that ~97% of the 621 µs DFlash2 commit was already overlapped/hidden behind the 30.08 ms target decode window on RTX PRO 6000.
  - Under `nsys` instrumentation, wall time dropped `32.144 -> 30.940 ms/win` (`-1.204 ms/win`), driven primarily by removing `nsys` CPU-side launch overhead on the 13 eliminated kernels/window (`gap: 3.728 -> 2.679 ms/win`, while `gpu_busy` dropped `1250.30 -> 1243.46 ms`, or `-155 µs/win`).

## 4. Conclusion

The patch (`610f2d7ac7`) is **mechanistically clean and 100% exact** (passes all 8K parity and `c=64 -> c=1` natural/cancel/reuse decongestion tests and removes 100% of DFlash2 FC/norm/KV scatter kernels at saturated `c=64`). However, because the DFlash2 commit is almost completely hidden on RTX PRO 6000 Blackwell (`~18 µs/win` exposed = `+0.06%`), it delivers **no meaningful decode speedup** and does not cross the `>= +5%` breakthrough bar. **Verdict: REJECT** on `RTX PRO 6000 box` (RTX PRO 6000).
