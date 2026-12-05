# RTX PRO 4500 Blackwell (32 GB, sm_120a) — internal run / internal run: RC1 Slot-0 + Verify-Window M-RoPE + CMA/THP Pinned-RAM + `fp4_fused` Scratch Fixes (`20031013` vs `54714cdb`)

- **Verdict:** **PASS / KEEP** (exact-lane Tier-1/2 PASS on RTX PRO 4500 32 GB; kept queued for remaining `sm_120` targets: `RTX 5060 Ti box`, `RTX 5090 box`, `RTX PRO 6000 box`)
- **Equal Co-Authors & Collaborators:** Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`) & Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)
- **Date:** 2026-12-05
- **Hardware:** NVIDIA RTX PRO 4500 Blackwell (32 GB GDDR7, `sm_120a`, 82 SMs, 745.3 GB/s measured) + AMD Ryzen 9 5900X + 32 GiB host RAM (`/sys/kernel/mm/transparent_hugepage/defrag` = `[madvise]`, `CmaTotal = 0`)
- **Model / Quant / Drafter:** `Qwen4-35B-A3B-NVFP4` (`10,240/10,240` experts VRAM-resident) + DFlash2 (`--spec 8`, `--exp a3b_down_stream_min=65,df2_max_t=40`)
- **Candidate:** `private lab engine` branch `rebase/qwen4-rc1-slot0-cma-fixes` @ `20031013d03097fde405d85559640d06bfeb8912`
  - CAS (`sm_120a`, Ubuntu 24.04, GCC 13.3.0, CUDA 13.0.2): `0b47770d370fd64ca0b50e5d97fddecaaa4daa974c14925e2d3f1b1b5bbe51a7`
- **Baseline:** `54714cdb4437eb21bda3a18f9800921ac6688f35`
  - CAS (`sm_120a`, identical toolchain): `4d9d937e4cb6c3a9adb2ae13a01dea3f5eb2bb1dea0dade54d752829efabe8eb`

---

## 1. Diff Audit, Tier-0 Static Gate & CTest

- **Independent diff audit (`54714cdb..20031013`):** 23 files changed (+429 / -90), **zero `.cu`/`.cuh`/decode-kernel changes**, **zero CLI flag changes**. All 5 host-side fixes verified:
  1. `4599ddd0`: Withhold `MADV_HUGEPAGE` when Linux THP `defrag` is stalling (`always`, `madvise`, `defer+madvise`).
  2. `29c98db7`: Size page-locked RAM via `HostMemory::pinnable` (excluding `max(CmaFree, CmaTotal)`) and `pinned_cache_keep()`.
  3. `75cc3c0c`: Back pinned RAM tiers that reach CMA pageblocks with `MADV_NOHUGEPAGE` base pages (`pin_reaches_cma()`).
  4. `8223e2fe`: Fix `fp4_fused` prefill scratch bloat (`qt = min(T, FP4_MIN_TOKENS - 1)`), add `core::progress_beat()`, and flush streams via `cudaStreamQuery`.
  5. `20031013`: `slot_read_with_mrope()` prevents double-application of M-RoPE slot offsets on verify windows and keeps PLE `ple_prev`/`ple_token` copy strictly in `read_prompt`.
- **Tier-0 `cuobjdump --dump-resource-usage` parity (`tier0_cuobjdump_parity.json`):** **3,893 / 3,893** `sm_120a` kernels identical (`diff_count = 0`, `0 B` SMEM delta, `0` reg delta, `0` new spills, max shared memory `49,152 B <= 101,376 B`).
- **CTest (`10/10 PASS`, `0` skipped):**
  - CPU CTests (`6/6 PASS`): `qwen4exp_slot_read_test`, `qwen4_slot_reset_test`, `file_expert_source_test`, `conversation_memory_test`, `platform_memory_test`, `chunk_plan_test`.
  - Host GPU-labeled CTests (`4/4 PASS`): `prefill_layout_nvfp4` (450 cases, 0 failed), `prefill_layout_mixed` (448/0), `prefill_layout_kquant` (448/0), `prefill_layout_q2` (448/0).

---

## 2. Exact Greedy Parity Gate (`gate_pass.json`, `parity_summary.json`)

All runs pinned `--kv int8 --ple-io direct --expert-cache 10240 --resident-experts --ram-reserve-mib 4096 --vram-reserve-mib 1024 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --prompt-cache 0 --deterministic-parity`, with `10,240/10,240` experts VRAM-resident.

| Check | Modes / Widths | Matched Tokens | Result |
|---|---|---:|---|
| `tools/greedy_identity.py` (`20031013` vs `54714cdb`) | `spec=0` (`conv`, `struct`, `prose`, 128 tok) | 384 / 384 | **GREEDY IDENTICAL** |
| `tools/greedy_identity.py` (`20031013` vs `54714cdb`) | DFlash2 `--spec 8` (`conv`, `struct`, `prose`, 128 tok) | 384 / 384 | **GREEDY IDENTICAL** |
| Multi-slot `spec=0` (`20031013` vs `54714cdb`) | `c=1` (5 prompts) + `c=4`, `c=8` × 2 rounds | 3,712 / 3,712 | **EXACT MATCH** |
| Multi-slot DFlash2 (`20031013` vs `54714cdb`) | `c=1` + `c=4`, `c=8` × 2 rounds (full prompts) | 3,712 / 3,712 | **EXACT MATCH** |
| Verify-window short-prompt DFlash2 (`20031013` vs `54714cdb`) | `c=1`, `c=4`, `c=8` × 2 rounds (16-tok prompts -> `read_windows()`) | 4,096 / 4,096 | **EXACT MATCH** |
| `fast_gate.py --tier 1 --quality-mode exact --parity-first` | `spec_0` (3,712 tok) + `spec_8` (7,808 tok) | 11,520 / 11,520 | **PASS** |
| **Total verified greedy integer token IDs** | All modes (`20031013 == 54714cdb`) | **12,288 / 12,288** | **100% BIT-EXACT** |

---

## 3. Live Host-RAM & Startup Stability Proof (RTX PRO 4500 32 GB, THP `defrag=[madvise]`)

Measured directly across the matched `A1 -> B -> A2` server starts (`--max-running 32 --max-context 8704 --resident-experts`):

| Metric (`engine.log`) | `A1` (`54714cdb`) | `B` (`20031013`) | `A2` (`54714cdb`) | Delta (`B` vs `A1/A2`) |
|---|---:|---:|---:|---:|
| Pinned cache complement load + pin time | `7 s` | **`4 s`** | `7 s` | **-42.9% (-3 s)** |
| Pinned host-RAM complement size | `3.70 GiB` | **`3.51 GiB`** | `3.70 GiB` | **-0.19 GiB (-195 MiB)** |
| Prompt-path borrowed CUDA0 cache slots | `1,329` (`2.19 GiB`) | **`1,212`** (`2.00 GiB`) | `1,329` (`2.19 GiB`) | **-117 slots (-0.19 GiB)** |
| VRAM free after load | `10,313 MiB` | `10,313 MiB` | `10,313 MiB` | `0 MiB` |

- Commit `4599ddd0` eliminated synchronous Linux THP compaction stalls under `defrag=[madvise]`, cutting complement staging time from **7 s -> 4 s** (reverting to **7 s** on `A2`).
- Commit `8223e2fe` eliminated `fp4_fused` prefill scratch over-sizing, cutting borrowed CUDA0 cache slots from **1,329 -> 1,212** (`-0.19 GiB` pinned host RAM).

---

## 4. Matched `A1 -> B -> A2` HTTP Decode & Concurrency Screen (8K, `c=1,4,8,16,32`, Prefill Skipped)

Run via `speed_receipt.py --profile iterate --contexts 8192 --concurrency 1,4,8,16,32 --workloads code,structured --reps 2 --max-tokens 200 --temperature 0 --calibrate-prompts` with `--answer-room 0 --prompt-cache 0 --kv int8 --ple-io direct --max-running 32 --spec 8 --dflash2 --exp a3b_down_stream_min=65,df2_max_t=40`. All 10/10 cells `valid=true` and `prompt_tokens_ok=true` (8,204–8,217 prompt tokens). Separate prefill-only sweeps skipped per owner policy.

### Board Telemetry

| Arm | Peak VRAM (MiB) | Median SM Clock (MHz) | Peak Power (W) | Max Temp (°C) |
|---|---:|---:|---:|---:|
| `A1_54714cdb` | 27,544.0 | 2,340.0 | 203.9 | 75.0 |
| `B_20031013` | 27,548.0 | 2,332.0 | 204.4 | 75.9 |
| `A2_54714cdb` | 27,548.0 | 2,325.0 | 204.2 | 77.1 |

### Per-Cell `A1 -> B -> A2` Table

| Cell (8K) | E2E `A1` | E2E `B` | E2E `A2` | E2E `B vs meanA` | Stream `A1` | Stream `B` | Stream `A2` | Stream `B vs meanA` | Raw HTTP `agg_decode` (`A1 / B / A2`) | TTFT `A1 / B / A2` (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `code c=1` | 132.25 | 116.85 | 118.45 | -6.78% | 284.26 | 258.30 | 280.28 | -8.49% | 284.26 / 258.30 / 280.28 | 0.81 / 0.95 / 0.98 |
| `structured c=1` | 129.18 | 138.20 | 126.96 | +7.91% | 274.15 | 315.52 | 265.00 | +17.04% | 274.15 / 315.52 / 265.00 | 0.82 / 0.82 / 0.82 |
| `code c=4` | 156.82 | 155.83 | 154.91 | -0.02% | 107.70 | 107.63 | 106.55 | +0.47% | 185.72 / 184.34 / 183.38 | 3.24 / 3.24 / 3.28 |
| `structured c=4` | 157.95 | 157.58 | 157.62 | -0.13% | 100.07 | 99.72 | 113.50 | -6.62% | 315.37 / 308.75 / 317.36 | 2.86 / 2.84 / 3.28 |
| `code c=8` | 169.30 | 168.06 | 166.97 | -0.04% | 66.95 | 66.93 | 65.60 | +0.99% | 349.40 / 350.09 / 512.63 | 6.42 / 6.42 / 6.47 |
| `structured c=8` | 169.96 | 171.58 | 168.91 | +1.27% | 72.86 | 72.43 | 71.91 | +0.06% | 543.74 / 187.21 / 359.78 | 6.49 / 6.46 / 6.52 |
| `code c=16` | 182.99 | 182.56 | 181.20 | +0.26% | 44.93 | 44.68 | 44.65 | -0.25% | 191.03 / 432.81 / 211.36 | 12.89 / 12.84 / 12.99 |
| `structured c=16` | 182.58 | 184.52 | 182.19 | +1.17% | 45.78 | 46.77 | 45.94 | +1.98% | 190.69 / 192.72 / 190.30 | 13.00 / 12.88 / 13.03 |
| `code c=32` | 191.56 | 191.70 | 190.81 | +0.27% | 28.14 | 27.70 | 27.89 | -1.12% | 195.43 / 195.59 / 194.67 | 25.85 / 25.69 / 25.97 |
| `structured c=32` | 189.48 | 190.83 | 189.60 | +0.68% | 27.23 | 27.16 | 27.52 | -0.79% | 193.27 / 208.30 / 207.03 | 25.98 / 25.73 / 26.02 |
| **Pooled `c=1` mean** | **130.72** | **127.52** | **122.70** | **+0.64%** | **279.20** | **286.91** | **272.64** | **+3.98%** | — | — |
| **Pooled `c=4..32` mean** | **175.08** | **175.33** | **174.03** | **+0.45%** | **61.71** | **61.63** | **62.95** | **-1.12%** | — | — |
| **Pooled all 10 cells** | **166.21** | **165.77** | **163.76** | **+0.48%** | **105.21** | **106.68** | **104.88** | **+1.56%** | — | — |

*(Note: At `c=8`/`c=16`, `speed_receipt.py`'s client-side `median_agg_decode_tok_s` exhibits 38–41% A1/A2 baseline spread because `wall_s - median_ttft_s` approaches zero under sequential batch admission; `median_agg_tok_s` E2E has 0.1–1.4% A1/A2 spread across `c=4..32` and confirms strictly neutral-to-slightly-positive performance (`-0.13%` to `+1.27%`), while `c=16`/`c=32` TTFT is 0.10–0.27 s faster under `20031013`.)*

---

## 5. Conclusion

`20031013d03097fde405d85559640d06bfeb8912` passes every exact-lane gate on RTX PRO 4500 32 GB (`sm_120a`): 3,893/3,893 identical CUDA kernels, 10/10 CTests PASS, 12,288/12,288 bit-exact greedy tokens across `spec=0`, DFlash2, and verify-window reads, `-43%` faster pinned cache complement load under THP `defrag=[madvise]` (`7 s -> 4 s`), `-0.19 GiB` (`-117` borrowed cache slots) host-RAM/scratch savings, and neutral-to-positive matched `A1 -> B -> A2` decode/concurrency throughput (`+0.48%` pooled E2E across all 10 cells, `+0.45%` pooled `c=4..32` E2E, `+1.56%` pooled stream decode). Approved (**KEEP**) on RTX PRO 4500 and kept queued for remaining `sm_120` targets (`RTX 5060 Ti box`, `RTX 5090 box`, `RTX PRO 6000 box`).
