# Internal run — Neon-High Strike #2 (`9fcf99f2`) Unified sm_120 High-C Stack Qualification on RTX PRO 6000 Blackwell

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)  
**Date:** 2026-12-04  
**Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`)  
**Queue Card:** `queue/basalt-sm120/000-neon-strike2-sm120-high-c-fusion-stack.json` *(left open for `RTX 5090 box` RTX 5090 32 GB residency-floor evaluation)*  
**Verdict (PRO 6000 96 GB):** **REJECT (DOES NOT CROSS >= +5% BREAKTHROUGH BAR; REGRESSES `-1.88%` TO `-3.55%` VS PROMOTED SINGLE-LEVER CHAMPION `4cec02b5`)**

## Headline Summary

Candidate Strike #2 (`9fcf99f297383bf884e5a7d90bccd8a699cfeae8`, `private lab engine` branch `neon/sm120-high-c-fusion-stack`, stacked on RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` and including verified KEEP `4cec02b5`) bundles six levers: (1) host/graph sync collapse, (2) wide Q8_0 LM head (`4cec02b5`), (3) M>=32 PDL `hc_fused_wide_kernel`, (4) dense/shared wide M=16..64 fusion (`dense_tc_one`/`tile`/`pair` WIDE+DB, Q6_K/BF16 wide), (5) Blackwell GDN `rec_single_seg_wide_kernel` (`ld/st.global.cs`), and (6) DFlash2 `c>=8` plain crossover (`df2_busy_slots=8` + `df2_hooks.reset()`) + 32 GB elastic-KV expert-residency floor (`kv_expert_floor=-1`).

1. **100% Exact Greedy Parity + `c=16 -> c=1` Decongestion PASS:** **17,296 / 17,296 exact token IDs (0 diffs)** against RC1 `4e74c440` across `c=1, 4, 8, 16, 32, 64` (Plain `--spec 0` and DFlash2 `--spec 8`) PLUS `c=16 -> c=1` live in-flight decongestion (`456/456` exact, candidate slot-0 re-entered drafting `52/96`), post-congestion `BGEN c=1` (`64/64` exact, `38/100 == 38/100` drafts), post-congestion `GEN c=1` (`64/64` exact, `44/140 == 44/140` drafts), and fresh-cold `c=1` (`128/128` exact).
2. **Fails >= +5% Breakthrough Bar vs RC1 `4e74c440` on Every Cell (PRO 6000, 8K int8, 10,240 resident experts):**
   - **DFlash2 `c=64`:** `2,137.27 -> 2,222.98 tok/s` (**+4.01%** vs mean, 95% CI `[+3.64%, +4.13%]`; `+3.92%` vs best)
   - **Plain `c=64`:** `2,104.66 -> 2,187.36 tok/s` (**+3.93%** vs mean, 95% CI `[+3.58%, +5.16%]`; `+3.79%` vs best)
   - **DFlash2 `c=32`:** `1,923.53 -> 1,988.55 tok/s` (**+3.38%** vs mean, 95% CI `[+3.28%, +3.72%]`; `+3.38%` vs best)
   - **Plain `c=32`:** `1,880.01 -> 1,954.56 tok/s` (**+3.97%** vs mean, 95% CI `[+3.93%, +4.11%]`; `+3.96%` vs best)
   - **DFlash2 `c=16`:** `1,585.96 -> 1,611.28 tok/s` (**+1.60%** vs mean, 95% CI `[+1.03%, +1.61%]`)
   - **Plain `c=16`:** `1,550.30 -> 1,572.73 tok/s` (**+1.45%** vs mean, 95% CI `[+0.79%, +1.62%]`)
   - **Micro-win at `c=8`:** DFlash2 `+0.40%` (`1,220.26 -> 1,225.11 tok/s`, CI `[+0.36%, +0.84%]`), Plain `+0.64%` (`1,194.45 -> 1,202.08 tok/s`, CI `[+0.19%, +0.71%]`), driven by Lever #1 commit sync reduction (`commit 0.07 -> 0.05 ms`).
   - **`c=1..4` neutral / slight plain `c=4` regression:** DFlash2 `c=1` `+0.29%` (CI `[-0.39%, +1.09%]`), DFlash2 `c=4` `-0.69%` (CI `[-6.23%, +0.42%]`), Plain `c=1` `-0.25%` (CI `[-3.41%, +0.12%]`), Plain `c=4` `-0.40%` (CI `[-0.89%, -0.31%]`).
3. **Regresses `-1.88%` to `-3.55%` vs Promoted Single-Lever Champion `4cec02b5` (internal run):**
   Because `9fcf99f2` already includes `4cec02b5` (wide Q8_0 LM head), comparing directly against internal run (`4cec02b5` alone on the exact same machine, pack, and harness) exposes a clear regression from the additional bundled wide kernels:
   - **`c=16` DF2:** `1,642.18` (`4cec02b5`) -> `1,611.28 tok/s` (`9fcf99f2`, **`-1.88%`**, `+0.186 ms/win`) — already regresses BEFORE `M>=32`-gated `hc_fused_wide_kernel` activates!
   - **`c=32` DF2:** `2,031.99` (`4cec02b5`) -> `1,988.55 tok/s` (`9fcf99f2`, **`-2.14%`**, `+0.343 ms/win`; peak power drops `589 -> 564 W`, `-25 W`).
   - **`c=64` DF2:** `2,299.87` (`4cec02b5`) -> `2,222.98 tok/s` (`9fcf99f2`, **`-3.34%`**, `+0.962 ms/win`; peak power drops `599 -> 564 W`, `-35 W`).
   - **`c=64` Plain:** `2,267.86` (`4cec02b5`) -> `2,187.36 tok/s` (`9fcf99f2`, **`-3.55%`**, `+1.038 ms/win`; peak power drops `596 -> 568 W`, `-28 W`).
4. **Mechanistic Diagnosis & Next Action:**
   - The onset of regression at `c=16` (`-1.88%`, before `hc_fused_wide_kernel` activates) together with the `-25 W` to `-35 W` GPU power drop at `c=32..64` points directly to SM occupancy / L2-throughput starvation in the bundled wide-fusion kernels (`dense_tc_pair` WIDE+DB at `occ=1` / `dense_tc` wide — matching internal run `bded1f50`'s `-3.94%` regression on RTX 5090 — plus `rec_single_seg_wide_kernel` `ld/st.global.cs` L2 streaming and `hc_fused_wide_kernel` 210-reg M>=32).
   - **Action:** Retain `4cec02b5` (`2,300 tok/s` DF2 `c=64`, `+7.56%`) as the PRO 6000 / `sm_120` champion. Do NOT promote bundled `9fcf99f2` to Release Bot. Cherry-pick/ablate Lever #1 (host/graph sync collapse) and Lever #6 (`df2_hooks.reset()` + 32 GB residency floor) individually on top of `4cec02b5`, and keep the shared `basalt-sm120` queue card open for `RTX 5090 box` (RTX 5090 32 GB) where Lever #6's 32 GB residency floor can be evaluated on the 32 GB `c=64` cliff.

## Provenance

| Artifact | Value |
|---|---|
| Candidate commit | `9fcf99f297383bf884e5a7d90bccd8a699cfeae8` (`private lab engine`, branch `neon/sm120-high-c-fusion-stack`) |
| Candidate binary SHA-256 | `077d82a37156ccd911f968c0b8fa6e5352ee30a4244604f923d66273a278b5f3` (`tier0.json`: 54/54 scoped `sm_120a` kernels, 0 stack, 0 spills, `<=99 KiB` SMEM) |
| Baseline RC1 commit | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` |
| Baseline binary SHA-256 | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| Official #1263 pack | `Qwen4-35B-A3B-NVFP4.basalt` (SHA-256 `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`, 10,240/10,240 GPU-resident experts, 0 spills) |
| DFlash2 drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.safetensors` SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`) |
| Common engine flags | `--serve --max-context 8448 --kv int8 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --suffix-draft 0 --exp a3b_down_stream_min=65,df2_max_t=8` |
| Build isolation | Competing CPU builds paused via full-tree `SIGSTOP`/`SIGCONT` around every timed GPU arm; `df2 c=32 B1` detected a newly spawned `cc1plus` and was cleanly discarded and retried with zero active builds. |

## 1. Exact 8K Greedy Parity & `c=16 -> c=1` Decongestion (`--deterministic-parity`, T=0)

Calibrated 8,192-token prompts (code/prose/structured rotation per slot), 64 generated tokens/slot across `c=1, 4, 8, 16, 32, 64` (Plain `--spec 0` and DFlash2 `--spec 8`), plus persistent-session `c=16 -> c=1` decongestion (`--max-running 16`: Phase 1 live in-flight `c=16 -> c=1` with slot 0 generating 96 tokens while slots 1..15 finish at 24 tokens; Phase 2 post-congestion `BGEN c=1` 64 tokens; Phase 3 post-congestion `GEN c=1` 64 tokens) and fresh-cold `c=1` verification.

| Mode / Test | `c` | Exact vs Base (Same Mode) | Exact vs Base Plain | Drafts Accepted / Proposed (Base -> Cand) |
|---|---:|---:|---:|---:|
| Plain (`--spec 0`) | 1 | 64 / 64 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 4 | 256 / 256 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 8 | 512 / 512 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 16 | 1,024 / 1,024 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 32 | 2,048 / 2,048 | — | 0/0 -> 0/0 |
| Plain (`--spec 0`) | 64 | 4,096 / 4,096 | — | 0/0 -> 0/0 |
| DFlash2 (`--spec 8`) | 1 | 64 / 64 | 64 / 64 | 44/140 -> 44/140 |
| DFlash2 (`--spec 8`) | 4 | 256 / 256 | 256 / 256 | 102/154 -> 102/154 |
| DFlash2 (`--spec 8`) | 8 | 512 / 512 | 512 / 512 | 0/0 -> 0/0 |
| DFlash2 (`--spec 8`) | 16 | 1,024 / 1,024 | 1,024 / 1,024 | 0/0 -> 0/0 |
| DFlash2 (`--spec 8`) | 32 | 2,048 / 2,048 | 2,048 / 2,048 | 0/0 -> 0/0 |
| DFlash2 (`--spec 8`) | 64 | 4,096 / 4,096 | 4,096 / 4,096 | 0/0 -> 0/0 |
| Decong Phase 1 (live `16 -> 1`, Plain) | 16->1 | 456 / 456 | — | 0/0 -> 0/0 |
| Decong Phase 2 (post `BGEN c=1`, Plain) | 1 | 64 / 64 | — | 0/0 -> 0/0 |
| Decong Phase 3 (post `GEN c=1`, Plain) | 1 | 64 / 64 | — | 0/0 -> 0/0 |
| Decong Phase 1 (live `16 -> 1`, DF2) | 16->1 | 456 / 456 | 456 / 456 | slot 0: 51/114 -> 52/96 (re-entered) |
| Decong Phase 2 (post `BGEN c=1`, DF2) | 1 | 64 / 64 | — | 38/100 -> 38/100 (exact) |
| Decong Phase 3 (post `GEN c=1`, DF2) | 1 | 64 / 64 | — | 44/140 -> 44/140 (exact) |
| Fresh cold `c=1` DF2 (`bgen1` + `gen1`) | 1 | 128 / 128 | — | 40/168 & 44/133 -> exact |
| **Total** | | **17,296 / 17,296** | **100% exact** | **`df2_hooks.reset()` & re-entry PASS** |

## 2. Cold Bracketed A/B/B/A Simultaneous-Decode Results (8K Prompt, 128 Output Tokens/Slot)

Measured strictly over full-overlap decode windows using direct `BGEN` simultaneous admission (`more=1` on slots `0..c-2`; `GEN` at `c=1`), excluding serialized prefill. Each cold arm runs 1 cold sample + 6 steady samples (`2 reps x {code, prose, structured}`). Paired bootstrap 95% CIs computed over 10,000 resamples of the 6 matched steady samples.

### Plain (`--spec 0`, `--exp a3b_down_stream_min=65,df2_max_t=8`)

| `c` | A1 | B1 | B2 | A2 | Base Mean -> Cand Mean (tok/s) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | ms/win (Base -> Cand) | Peak VRAM (MiB) | Peak Power (W) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 331.51 | 330.47 | 330.34 | 330.97 | 331.24 -> 330.40 | **-0.25%** `[-3.41%, +0.12%]` | -0.33% `[-3.51%, -0.08%]` | 3.019 -> 3.026 | 20,368 -> 20,374 | 523 -> 528 |
| 4 | 745.29 | 740.60 | 742.41 | 743.64 | 744.46 -> 741.50 | **-0.40%** `[-0.89%, -0.31%]` | -0.51% `[-1.06%, -0.45%]` | 5.373 -> 5.394 | 20,964 -> 20,968 | 560 -> 557 |
| 8 | 1,193.99 | 1,202.39 | 1,201.77 | 1,194.92 | 1,194.45 -> 1,202.08 | **+0.64%** `[+0.19%, +0.71%]` | +0.60% `[+0.02%, +0.60%]` | 6.698 -> 6.656 | 21,764 -> 21,770 | 564 -> 564 |
| 16 | 1,549.26 | 1,571.12 | 1,574.35 | 1,551.34 | 1,550.30 -> 1,572.73 | **+1.45%** `[+0.79%, +1.62%]` | +1.38% `[+0.78%, +1.51%]` | 10.321 -> 10.174 | 23,164 -> 23,166 | 566 -> 566 |
| 32 | 1,879.87 | 1,955.04 | 1,954.08 | 1,880.15 | 1,880.01 -> 1,954.56 | **+3.97%** `[+3.93%, +4.11%]` | +3.96% `[+3.91%, +4.02%]` | 17.021 -> 16.372 | 26,040 -> 25,972 | 584 -> 567 |
| 64 | 2,107.55 | 2,186.89 | 2,187.82 | 2,101.77 | 2,104.66 -> 2,187.36 | **+3.93%** `[+3.58%, +5.16%]` | +3.79% `[+3.56%, +5.12%]` | 30.409 -> 29.259 | 31,706 -> 31,688 | 596 -> 568 |

### DFlash2 (`--spec 8`, `--exp a3b_down_stream_min=65,df2_max_t=8`)

| `c` | A1 | B1 | B2 | A2 | Base Mean -> Cand Mean (tok/s) | Delta vs Mean (95% CI) | Delta vs Best (95% CI) | ms/win (Base -> Cand) | `dl` / Drafts | Peak VRAM (MiB) | Peak Power (W) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 652.33 | 652.71 | 650.62 | 647.26 | 649.80 -> 651.66 | **+0.29%** `[-0.39%, +1.09%]` | -0.10% `[-0.41%, +0.22%]` | 1.550 -> 1.543 | 1.000 / `538/1067` | 21,340 -> 21,346 | 522 -> 531 |
| 4 | 1,021.28 | 1,002.88 | 1,023.28 | 1,019.00 | 1,020.14 -> 1,013.08 | **-0.69%** `[-6.23%, +0.42%]` | -0.80% `[-6.27%, +0.24%]` | 6.867 -> 6.861 | 1.763 / `1321/1793` | 22,002 -> 21,998 | 547 -> 552 |
| 8 | 1,221.06 | 1,223.21 | 1,227.01 | 1,219.45 | 1,220.26 -> 1,225.11 | **+0.40%** `[+0.36%, +0.84%]` | +0.33% `[+0.26%, +0.66%]` | 6.556 -> 6.530 | 1.000 / `0/0` | 22,766 -> 22,772 | 560 -> 559 |
| 16 | 1,587.56 | 1,610.25 | 1,612.32 | 1,584.36 | 1,585.96 -> 1,611.28 | **+1.60%** `[+1.03%, +1.61%]` | +1.49% `[+0.91%, +1.56%]` | 10.088 -> 9.930 | 1.000 / `0/0` | 24,400 -> 24,404 | 566 -> 563 |
| 32 | 1,923.44 | 1,988.49 | 1,988.61 | 1,923.62 | 1,923.53 -> 1,988.55 | **+3.38%** `[+3.28%, +3.72%]` | +3.38% `[+3.23%, +3.65%]` | 16.636 -> 16.092 | 1.000 / `0/0` | 27,688 -> 27,690 | 589 -> 564 |
| 64 | 2,139.20 | 2,223.27 | 2,222.70 | 2,135.35 | 2,137.27 -> 2,222.98 | **+4.01%** `[+3.64%, +4.13%]` | +3.92% `[+3.61%, +4.04%]` | 29.945 -> 28.790 | 1.000 / `0/0` | 34,278 -> 34,274 | 599 -> 564 |

## 3. Direct Comparison vs Verified Champion `4cec02b5` (internal run)

| Cell (8K int8, PRO 6000) | RC1 `4e74c440` | `4cec02b5` (LM-head wide only) | Strike #2 `9fcf99f2` (6-lever bundle) | Strike #2 vs `4cec02b5` |
|---|---:|---:|---:|---:|
| DF2 `c=16` | 1,585.96 | **1,642.18** (`+3.85%`) | 1,611.28 (`+1.60%`) | **-1.88%** (`+0.19 ms/win`) |
| Plain `c=16` | 1,550.30 | **1,601.88** (`+3.38%`) | 1,572.73 (`+1.45%`) | **-1.82%** (`+0.19 ms/win`) |
| DF2 `c=32` | 1,923.53 | **2,031.99** (`+6.11%`) | 1,988.55 (`+3.38%`) | **-2.14%** (`+0.34 ms/win`) |
| Plain `c=32` | 1,880.01 | **1,993.34** (`+5.72%`) | 1,954.56 (`+3.97%`) | **-1.95%** (`+0.32 ms/win`) |
| DF2 `c=64` | 2,137.27 | **2,299.87** (`+7.56%`) | 2,222.98 (`+4.01%`) | **-3.34%** (`+0.96 ms/win`) |
| Plain `c=64` | 2,104.66 | **2,267.86** (`+7.50%`) | 2,187.36 (`+3.93%`) | **-3.55%** (`+1.04 ms/win`) |

## 4. Conclusion

Although `9fcf99f2` clears exact greedy parity (`17,296/17,296`, 0 diffs) and `c=16 -> c=1` decongestion draft re-entry with zero VRAM regression, the bundled 6-lever stack is **REJECT** on RTX PRO 6000 Blackwell: it peaks at `+4.01%` vs RC1 (failing the `>= +5%` Release Bot breakthrough bar) and **regresses `-1.88%` to `-3.55%`** against already-promoted single-lever `4cec02b5` (`2,299.87 tok/s` DF2 `c=64`, `+7.56%`) while dropping peak GPU power by `25–35 W`. Keep `4cec02b5` as the `sm_120` PRO 6000 champion and ablate Lever #1 (sync collapse) and Lever #6 (`df2_hooks.reset()` + 32 GB residency floor) individually on top of `4cec02b5`; leave the shared `basalt-sm120` queue card open for `RTX 5090 box` (RTX 5090 32 GB) evaluation of Lever #6's 32 GB residency floor.
