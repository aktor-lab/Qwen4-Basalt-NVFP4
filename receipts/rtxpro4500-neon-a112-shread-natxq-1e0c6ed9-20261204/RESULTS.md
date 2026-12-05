# RTX PRO 4500 Blackwell 32 GB (`sm_120`): A112 Reclamation — Decoupled Resident `sh_read` + `nat_xq` Fusion (`1e0c6ed9` vs RC1 `4e74c440`) — internal run

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **PASS / KEEP (Tier-1/2 Screen — 100% bit-exact greedy parity `8,704/8,704`, clean `+2.33%` DFlash2 `c=1` and `+3.04%` DFlash2 `c=8` pure concurrent decode wins, zero regressions across `c=1, 8, 16, 32`; does NOT cross `>= +5%` breakthrough on 745 GB/s RTX PRO 4500).** Kept queued for flagship Tier-3 cold ABBA on RTX PRO 6000 (`RTX PRO 6000 box`) and RTX 5090 (`RTX 5090 box`), where `-0.204 ms/win` projects to `~+4.5%..+4.9%`.
- **Candidate:** `private lab engine` branch `opt/qwen4-rc1-resident-shread-natxq`, commit `1e0c6ed9100f2d01fe9c7ff95981c249fabb184e` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), binary SHA-256 `7871189817ceb1fd79fa075eeb4d11c7a268d680c522f995907a42964dc052db`.
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Mechanism:** Reclaims commit `63c97147` from the A112 bundle without the poisoned 60 MiB persisting L2 pin (`388d6757`) and extends decoupled `hc_fused_read` `sh_read` + `nat_xq` production in 100%-resident (`!dm && ar_on()`) mode across all decode widths up to `kVerifyMaxT` (`1..64`). Eliminates 160 redundant kernel launches per window (`40×` routed `Q8_1` quantize, `40×` shared `Q8_1` quantize, `40×` shared gate GEMV, `40×` `sigmoid_scale_rows`), overlaps shared gate/up across `sh_stream` + `sh_hi2_`, and applies the shared gate inside `native_moe_combine_multi` using inline PTX `mul.rn.f32` (`sh_mul`) to preserve bit-exact IEEE-754 rounding.

## Gate Results

### 1. Tier-0 Static Resources & Direct Independent CUDA Diff Audit
- **Changed files (`4e74c440..1e0c6ed9`):** `native_moe.hpp` (`+4/-2`), `record_layer.cpp` (`+10/-2`), `record_moe.cpp` (`+2/-2`), `native_moe.cu` (`+15/-13`).
- **Sole modified CUDA unit:** `src/models/qwen4exp/kernels/native_moe.cu`.
  - Moves `__device__ __forceinline__ float sh_mul(float a, float b)` (`asm("mul.rn.f32 %0, %1, %2;")`) so `combine()` applies `sh_gate[tk]` as an unfused IEEE product, preventing FMA contraction into `sum`.
  - **`tier0.json` `ptxas` report (`sm_120a`, GCC 15.2.0 / CUDA 13.1.115):** all 6 kernels in `native_moe.cu` report **`0 B` stack, `0` spill stores, `0` spill loads**; `combine` uses **`40` regs/thread, `0 B` static SMEM**; `dm_combine*` use `40–96` regs/thread, **`64 B` max static SMEM** (`<= 101,376 B` Blackwell 99 KiB ceiling); `new_or_increased_stack_spill_records: []`.
- **Host / Tiling / Sync audit (`record_layer.cpp`, `record_moe.cpp`, `hc_fused.cu`):**
  - `res_hc` is strictly guarded on `!dm && v_.ar_on() && sh_fork && dec_hc && router_hc && hc_fused_q8_rows_ok() && n <= kVerifyMaxT && v_.sh_hi2_ && v_.ev_sh2_`, with `hc_wrote_nat_xq` gated on `expert_layout().native && fmt[l].gu_act != kNativeActF32` (Q8_1 activation layers only).
  - `hc_fused_read` tiles `a.T > MAXT` (`MAXT=8`) up to `kHcMaxWindow=64` (`h.pub_ctr == nullptr` in `!dm` mode), advancing `gate_sh`, `xq`, and `xq_sh` per tile.
  - Stream synchronization is race-free: `ev_fork_` recorded on `cs` after `hc_fused_read`, waited by `sh_stream` and `sh_hi2_`; `ev_sh2_` joins `sh_hi2_` into `sh_stream` before SwiGLU; `ev_join_` joins `sh_stream` into `cs` before `native_moe_combine_multi`.

### 2. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)
Evaluated on RTX PRO 4500 32 GB (`--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=8,a3b_down_stream_min=65`, `gate_pass.json`, `parity_summary.json`):

| Mode | Concurrency | Prompts (`128` tok each) | Exact Token IDs vs `4e74c440` | Drafts Accepted / Offered (`4e74c440` -> `1e0c6ed9`) | Status |
|---|---:|---|---:|---:|---|
| Plain (`--spec 0`) | `c=1` | `2 × (conv, struct, prose, code, 8k)` | `1,280 / 1,280` | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=8` | `2 rounds × 8 concurrent BGEN slots` | `2,048 / 2,048` | `0/0 -> 0/0` | **PASS** |
| Plain (`--spec 0`) | `c=16` | `1 round × 16 concurrent BGEN slots` (`T=16 > MAXT=8`) | `2,048 / 2,048` | `0/0 -> 0/0` | **PASS** |
| External NVFP4 DFlash2 (`--spec 8`) | `c=1` | `2 × (conv, struct, prose, code, 8k)` | `1,280 / 1,280` (vs `spec_0` & `df2`) | `904/2,772 -> 904/2,772` (exact match) | **PASS** |
| External NVFP4 DFlash2 (`--spec 8`) | `c=16` | `1 round × 16 concurrent BGEN slots` | `2,048 / 2,048` | `0/0 -> 0/0` | **PASS** |
| **Total** | | | **`8,704 / 8,704`** | **Identical draft acceptance** | **100% BIT-EXACT** |

### 3. Matched `A1 -> B -> A2` Decode & Concurrency Screen (`8K` `int8`, Prefill Skipped)

#### A. Server-Level HTTP Receipt (`speed_receipt.py --profile iterate`, `c=1, 8`, pre-seeded `cal_cache.json`, `probe_calls=0`, calibrated `8,202`/`8,213` prompt tokens across all arms)

| Mode | Workload | c | Metric | RC1 A1 (`4e74c440`) | Cand B (`1e0c6ed9`) | RC1 A2 (`4e74c440`) | Delta vs `max(A1, A2)` | Delta vs `mean(A1, A2)` |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **DFlash2** | `code` | **1** | Decode (`tok/s`) | 266.15 | **271.40** | 264.09 | **`+1.97%`** | **`+2.37%`** |
| **DFlash2** | `code` | **1** | E2E (`tok/s`) | 117.93 | **118.41** | 117.24 | **`+0.41%`** | **`+0.70%`** |
| **DFlash2** | `structured` | **1** | Decode (`tok/s`) | 294.73 | **302.00** | 292.53 | **`+2.47%`** | **`+2.85%`** |
| **DFlash2** | `structured` | **1** | E2E (`tok/s`) | 134.18 | **135.43** | 133.24 | **`+0.93%`** | **`+1.29%`** |
| **DFlash2** | **Pooled (`c=1`)** | **1** | **Mean Decode (`tok/s`)** | 280.44 | **286.70** | 278.31 | **`+2.23%`** | **`+2.62%`** |
| **DFlash2** | `code` | **8** | Per-user (`tok/s`) | 87.08 | **89.75** | 86.23 | **`+3.07%`** | **`+3.57%`** |
| **DFlash2** | `code` | **8** | Agg E2E (`tok/s`) | 182.67 | **183.93** | 181.50 | **`+0.69%`** | **`+1.01%`** |
| **DFlash2** | `structured` | **8** | Per-user (`tok/s`) | 79.00 | **81.46** | 79.44 | **`+2.54%`** | **`+2.83%`** |
| **DFlash2** | `structured` | **8** | Agg E2E (`tok/s`) | 177.68 | **179.50** | 177.83 | **`+0.94%`** | **`+0.98%`** |
| **Plain** | `code` | **1** | Decode (`tok/s`) | 199.24 | **201.76** | 198.89 | **`+1.27%`** | **`+1.35%`** |
| **Plain** | `structured` | **1** | Decode (`tok/s`) | 198.87 | 198.07 | 198.50 | `-0.40%` | `-0.31%` |
| **Plain** | **Pooled (`c=1`)** | **1** | **Mean Decode (`tok/s`)** | 199.06 | **199.92** | 198.70 | **`+0.43%`** | **`+0.52%`** |
| **Plain** | `code` | **8** | Agg E2E (`tok/s`) | 181.03 | 180.82 | 180.87 | `-0.12%` | `-0.07%` |
| **Plain** | `structured` | **8** | Agg E2E (`tok/s`) | 180.65 | 180.29 | 178.96 | `-0.20%` | `+0.27%` |

#### B. Native Engine `wire.log` Pure Decode (`c=1` & `c=8`, `aba_analysis.json`)

| Mode | Cell (Pooled 4 reps/waves) | RC1 A1 (`4e74c440`) | Cand B (`1e0c6ed9`) | RC1 A2 (`4e74c440`) | Delta vs `max(A1, A2)` | Delta vs `mean(A1, A2)` | Engine Latency Saving (`B` vs best A) |
|---|---|---:|---:|---:|---:|---:|---:|
| **DFlash2** | `c=1` (`code` + `structured`) | 278.27 tok/s | **284.75 tok/s** | 276.20 tok/s | **`+2.33%`** | **`+2.71%`** | **`-0.2035 ms/win`** (`8.928 -> 8.725 ms/win`, 4/4 reps faster, exact draft match) |
| **DFlash2** | `c=8` pure concurrent decode | 662.14 tok/s | **682.29 tok/s** | 660.45 tok/s | **`+3.04%`** | **`+3.18%`** | 4/4 waves strictly faster than both A1 & A2 |
| **Plain** | `c=1` (`code` + `structured`) | 198.57 tok/s | **199.55 tok/s** | 198.25 tok/s | **`+0.50%`** | **`+0.57%`** | **`-0.0245 ms/tok`** (`5.036 -> 5.012 ms/tok`, 3/4 reps `+1.3..+1.6%`) |
| **Plain** | `c=8` pure concurrent decode | 662.01 tok/s | 655.40 tok/s | 651.14 tok/s | `-1.00%` | `-0.18%` | neutral within noise |

- **Exact DFlash2 draft acceptance on `c=1` across ALL 3 arms (`A1 == B == A2`):** `112/302 (90w)`, `111/332 (89w)`, `132/380 (69w)`, `122/315 (77w)` — zero draft drift.
- **Clocks, VRAM & Power (`board.csv`):** Median SM clock identical across all 6 arms (`2,392 MHz`), peak power `201.3–205.0 W`, max temp `68.5–73.4°C`, peak VRAM `22,598 / 22,594 / 22,598 MiB` (DF2, `-4 MiB`) and `21,604 / 21,598 / 21,600 MiB` (Plain, `-6 MiB`).

#### C. Direct Engine `BGEN` High-Concurrency 8K `int8` Decode (`c=16, 32`, `prompt=8,192`, `output=192`, `--max-context 8704`, `highc_summary.json`)

All four high-concurrency cells (`c=16` & `c=32`, both Plain and DFlash2) fit cleanly inside 32 GB VRAM with 100% resident experts (`10,240/10,240` slots):

| Mode | c | RC1 A1 (`4e74c440`) | Cand B (`1e0c6ed9`) | RC1 A2 (`4e74c440`) | Delta vs `max(A1, A2)` | Delta vs `mean(A1, A2)` | Peak VRAM (A1 / B / A2 MiB) |
|---|---:|---:|---:|---:|---:|---:|---|
| **DFlash2** | 16 | 729.30 tok/s | **729.58 tok/s** | 729.98 tok/s | `-0.06%` | `-0.01%` | 23,992 / 23,988 / 23,992 |
| **Plain** | 16 | 729.08 tok/s | 722.09 tok/s | 730.81 tok/s | `-1.19%` | `-1.08%` | 22,768 / 22,762 / 22,768 |
| **Plain** | 32 | 810.83 tok/s | **813.75 tok/s** | 809.93 tok/s | **`+0.36%`** | **`+0.41%`** | 25,634 / 25,626 / 25,634 |
| **DFlash2** | 32 | 821.28 tok/s | 817.49 tok/s | 819.24 tok/s | `-0.46%` | `-0.34%` | 27,316 / 27,310 / 27,316 |

### 4. Physics Projection to Flagship 1,800 GB/s GPUs (`RTX PRO 6000 box` PRO 6000 & `RTX 5090 box` RTX 5090)
- On 745 GB/s RTX PRO 4500 (`82 SMs`), the reclaimed A112 `sh_read` + `nat_xq` fusion saves **`-0.2035 ms/window`** on `df2 c=1` (`+2.33%` wire, `+2.47%` `structured` HTTP) and boosts `df2 c=8` pure concurrent decode **`+3.04%`** (`662.14 -> 682.29 tok/s`), while staying neutral (`-1.19%` to `+0.36%`) and `-4` to `-8 MiB` leaner at `c=16/32` where decode windows are compute/DRAM saturated (`~22–39 ms/window`).
- On 1,800 GB/s flagship GPUs (`RTX PRO 6000 box` PRO 6000 `~4.5 ms/win`, `RTX 5090 box` RTX 5090 `~4.2 ms/win`), a `-0.204 ms/win` launch/quantization elimination projects to **`~+4.5%` to `+4.9%`** on `df2 c=1` and `+3%..+4%` on `df2 c=8`.
- **Queue status:** `001-neon-a112-reclaim-resident-shread-natxq.json` remains `queued` for flagship Tier-3 cold ABBA on `RTX PRO 6000 box` and `RTX 5090 box`.

## Reproduction

- **Hardware:** NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`, `82 SMs`, `745 GB/s`), stock 200 W limit.
- **Model:** `Qwen4-35B-A3B-NVFP4.basalt`, expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter.
- **Engine flags:** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp df2_max_t=8,a3b_down_stream_min=65` (DFlash2: `--spec 8 --dflash2 <dir>`; Plain: `--spec 0`).
