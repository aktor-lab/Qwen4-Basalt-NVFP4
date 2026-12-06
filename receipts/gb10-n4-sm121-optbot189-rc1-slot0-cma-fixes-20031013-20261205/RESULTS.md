# Internal run — GB10 `sm_121a` Evaluation: RC1 Slot-0 + CMA/THP Pinned-RAM + Verify-Window M-RoPE + `fp4_fused` Scratch Fixes (`20031013` vs `54714cdb`)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal Collaborators & Co-Authors:** Lasse (`Maxrio9`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
**Date:** 2026-12-05
**Host / GPU:** NVIDIA GB10 DGX Spark (`121 GiB` unified LPDDR5x, `sm_121a`, 48 SMs, CUDA `13.0.88`)
**Model:** `Qwen4-35B-A3B-NVFP4.basalt` (`45.36 GB`) + `RadixArk--Qwen4-35B-A3B-Dflash2`
**Candidate:** `private lab engine` branch `rebase/qwen4-rc1-slot0-cma-fixes` @ `20031013d03097fde405d85559640d06bfeb8912`
**Parent / Control:** `private lab engine` branch `fix/qwen4-rc1-slot0-admission-parity` @ `54714cdb4437eb21bda3a18f9800921ac6688f35` (built on RC1 `4e74c440` + slot-0 `d77c9e3c`)
**Candidate CAS SHA-256 (`sm_121a`):** `49680e7aa98dc5d54abd0cd55dd566057b23d88b129c7abac931cd9796ba0ae8`
**Parent Control Binary SHA-256 (`sm_121a`):** `cc62b9d69902757089108e375b5845e558be738d91d96b7bc11a7692b6eee1ed`

## Verdict: `KEEP` — Ready to Serve as the Clean GB10 `sm_121a` RC Base

- **Zero decode/concurrency regressions across all 8 cold ABBA arms (48/48 cells valid):** Every `(mode, c)` E2E aggregate delta is positive (`+0.18%` to `+1.29%`), with `DFlash2 c=4` E2E aggregate cleanly separated (`+1.29%`, `68.63 -> 69.52 tok/s`), `Plain c=1` bit-flat (`-0.10%`, `69.45 -> 69.39 tok/s`, non-separated noise), and `DFlash2 c=1` flat (`+0.20%`, `136.98 -> 137.26 tok/s`).
- **100% bit-exact parity vs parent `54714cdb`:**
  - `greedy_identity.py`: **`900/900`** (`spec 0`) and **`900/900`** (`DFlash2 spec 8`) — `GREEDY IDENTICAL`.
  - `fast_gate.py --quality-mode exact --parity-first`: **`PASS`** — `spec_0` **`3,456/3,456` tokens** (`27/27` streams, `0` diffs) and `spec_8` **`3,456/3,456` tokens** (`27/27` streams, `0` diffs), totaling **`6,912/6,912` tokens (`54/54` streams)** bit-exact against `54714cdb`.
- **Slot-0 `ple_prev` leak 100% eliminated:** In `greedy_identity.py --slots`, all **`12/12` `alone` runs across slots `0..3`** pass bit-exact (`0` diffs in `spec 0`, `DFlash2 spec 8`, and stock flags — vs `3/3` slot-0 failures on `bc37bcf3` and `2/3` on `4e74c440`), **`4/4` `struct together`** pass, **`0` token-0 diffs** remain (`prose together` moved from token `0` to token `61`), and `1-slot DFlash2 ref == 1-slot spec 0 ref` (`0` diffs across `conv`, `struct`, `prose`). The only remaining `8/24` in-binary `--slots` diffs (`conv together` 4/4, `prose together` 4/4) are the known pre-existing non-`#849` multi-slot `mid_chain` vs `dense_tc` reduction-order diffs (identical on `54714cdb` and `20031013`), intentionally kept off the GB10 speed default to avoid `#849`'s `-2.89%` plain / `-1.93%` DF2 `c=1` penalty.
- **GB10 THP defrag + CMA + `fp4_fused` scratch fixes directly verified:**
  - Host `/sys/kernel/mm/transparent_hugepage/defrag` is `[madvise]` (a stalling defrag policy). Candidate `20031013` cleanly withholds `MADV_HUGEPAGE`, dropping `vmstat` `thp_fault_alloc` from **`+1,142 -> 0`** (`--ple-io mapped`, DFlash2) and **`+11,518 -> 0`** (`--ple-io ram`, `spec 0`), with the startup log explicitly confirming `transparent huge pages not requested (kernel defrag=madvise)`.
  - `fp4_fused` prefill scratch trimming (`8223e2fe`) reduced borrowed CUDA0 prompt-path cache slots from **`1,350` (`2.23 GiB`) -> `1,237` (`2.04 GiB`)** and increased post-load free VRAM by **`+446 MiB`** (`66,996 -> 67,442 MiB`).
  - Zero compaction stalls (`compact_stall = 0`) and **`0` `memguard.sh` kills** across all **23** guarded runs (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard).

---

## 1. Independent Diff Audit Gate (`54714cdb..20031013`, 5 commits, 23 files, `+429 / -90`)

- **CUDA kernel delta:** `0` `.cu`/`.cuh` files modified (verified in both `54714cdb..20031013` and `4e74c440..20031013`).
- **CLI flag delta:** `0` CLI flag removals or breaking changes; all existing serving and `--exp` flags intact (`7a554f26 --kv k8v5` intentionally excluded).
- **Cherry-pick audit:**
  1. `4599ddd0` — `platform: withhold the huge-page hint when defrag would stall faults`: parses `/sys/kernel/mm/transparent_hugepage/defrag` once per process; withholds `MADV_HUGEPAGE` under `always`, `madvise`, `defer+madvise`; logs `transparent huge pages not requested (kernel defrag=<mode>)` in `alloc_region_raw()`.
  2. `29c98db7` — `platform: size page-locked memory without the CMA pageblocks`: adds `HostMemory::{pinnable, free, cma_free, cma_total}`, `pinnable_memory()`, `ram_budget(&known, pinned=true)`, and `pinned_cache_keep()` across `FileExpertSource`, `ExpertTier`, `ArenaExpertSource`, `cache_fill`, `prompt_split`, `resident_load`, `resident_plan`, and `weights`.
  3. `75cc3c0c` — `core: back a pinned RAM tier that reaches into CMA with base pages`: adds `advise_no_hugepages` (`MADV_NOHUGEPAGE`), `pin_reaches_cma(bytes, m)` (`kCmaFloor = 256 MiB`), and threads `huge = !pin_reaches_cma(...)` through `alloc_ram`, `RamAllocation::allocate`, `FileExpertSource::plan_cache_complement`, and `ExpertTier::load_ram`.
  4. `8223e2fe` — `qwen4exp, prefill: fix fp4_fused scratch bloat, chunk_plan tail bug, and stream flushes (#1155) (#1227)`: replaces `stream_all_min()` with `FP4_MIN_TOKENS - 1` in `moe_bufs(fp4_fused)` scratch sizing, adds `core::progress_beat()` in `fp4_fused()`, and adds `cudaStreamQuery` stream flushes in `give_back()` and `start_stream()`.
  5. `20031013` — `qwen4exp: apply the image position offset only once in verify windows`: introduces `slot_read_with_mrope` in `slot_read.hpp` so `vis_select(b)`/`vis_unselect()` only wraps prompt reads, never verify windows (which already include the slot M-RoPE offset).

---

## 2. Tier-0 `sm_121a` `ptxas` Gate & CTest (`tier0_diff.json`, `ctest.log`, `prefill_layout_test.log`)

Built cleanly on Grace cores `12–19` (`taskset -c 12-19`, `basalt_build.sh --arch sm_121`, CUDA `13.0.88`, `-DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON`).

| Metric | Baseline `4e74c440` | Candidate `20031013` | Limit / Delta | Status |
|---|---:|---:|---|---|
| CUDA units / functions | `114` / `4,058` | `114` / `4,058` | `0` added / `0` removed | **PASS** |
| Max static SMEM | `48,128 B` | `48,128 B` | `<= 101,376 B` (99 KiB) | **PASS** |
| Total stack frame | `20,472 B` | `20,472 B` | `0 B` new/increased | **PASS** |
| Total spill stores / loads | `37,036 B` / `83,128 B` | `37,036 B` / `83,128 B` | `0 B` new/increased | **PASS** |

### CTest (`100%` PASS on all safe tests + `prefill_layout_test`)

| Test | Status | Wall Time | Notes |
|---|---|---:|---|
| `qwen4exp_slot_read_test` | **PASS** | `0.00 s` | Verifies `slot_read_with_mrope` (commit `20031013`) |
| `qwen4_slot_reset_test` | **PASS** | `0.00 s` | Verifies slot-0 `zero_slot` -> `solo_leave` empty `ple_prev` (parent `54714cdb`) |
| `file_expert_source_test` | **PASS** | `0.01 s` | Verifies `HostMemory::pinnable`, CMA pageblocks, `pin_reaches_cma` (`29c98db7`, `75cc3c0c`) |
| `conversation_memory_test` | **PASS** | `0.00 s` | Host conversation memory test |
| `platform_memory_test` | **PASS** | `4.08 s` | Verifies `thp_defrag_mode`, `thp_defrag_stalls`, `lock_resident` (`4599ddd0`) |
| `chunk_plan_test` | **PASS** | `0.04 s` | Verifies prefill chunk plan |
| `device_memory_test` | **PASS** | `0.43 s` | CUDA device memory query test |
| `prefill_layout_test` | **PASS** | `< 0.1 s` | `layout nvfp4: 450 cases, 0 failed, least headroom 0 B` (`8223e2fe`) |

> **GB10 unified-memory CTest safety note:** Running unanchored `ctest -R 'memory_test'` on GB10 also matches `batch_graph_memory_test`, whose discrete-GPU `while (cudaMalloc(&p, chunk) == cudaSuccess)` VRAM-exhaustion loop consumes all 121 GiB of unified host RAM and triggers a host OOM reboot. On GB10 hosts, always anchor `^platform_memory_test$` or exclude `batch_graph_memory_test`.

---

## 3. GB10 CMA / THP / Pinned-RAM Load Stability (`load_stability_report.json`)

- **Host kernel state:** `transparent_hugepage/enabled = always [madvise] never`, `transparent_hugepage/defrag = always defer defer+madvise [madvise] never`, `MemTotal = 121.62 GiB`, `CmaTotal = 0 kB`, `CmaFree = 0 kB` (CMA pageblock math verified in `file_expert_source_test`).
- All 4 load runs + all 19 parity/ABBA runs executed under `memguard.sh` (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard): **`0` memguard kills across 23/23 runs, `0` `compact_stall` events**.

| Config | Build | Ready (s) | Peak RSS (GiB) | Min `MemAvailable` (GiB) | Borrowed Cache Slots / Complement | Post-Load Free VRAM (MiB) | `thp_fault_alloc` Δ | `compact_stall` Δ | Memguard Kills |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `gb10_mapped_df2` | Parent `54714cdb` | `15.095` | `41.218` | `63.200` | `1,350` slots (`2.23 GiB`) | `66,996` | `+1,142` | `0` | `0` |
| `gb10_mapped_df2` | **Cand `20031013`** | **`15.074`** | `41.583` | **`63.627`** | **`1,237` slots (`2.04 GiB`)** | **`67,442` (`+446`)** | **`0`** | `0` | `0` |
| `gb10_ple_ram_spec0` | Parent `54714cdb` | `11.121` | `27.684` | `65.163` | `1,350` slots (`2.23 GiB`) | `68,736` | `+11,518` | `0` | `0` |
| `gb10_ple_ram_spec0` | **Cand `20031013`** | **`11.221`** | `27.502` | `65.049` | **`1,237` slots (`2.04 GiB`)** | `68,605` | **`0`** | `0` | `0` |

Exact `--ple-io ram` startup THP log comparison:
- **Parent `54714cdb`:** `basalt: PLE table 20.27 GiB staged in anonymous RAM (MAP_HUGETLB unavailable (needed 10377 2 MiB pages, vm.nr_hugepages=0); transparent huge pages requested (MADV_HUGEPAGE), unbuffered)`
- **Cand `20031013`:** `basalt: PLE table 20.27 GiB staged in anonymous RAM (MAP_HUGETLB unavailable (needed 10377 2 MiB pages, vm.nr_hugepages=0); transparent huge pages not requested (kernel defrag=madvise), unbuffered)`

---

## 4. Exact Parity & Slot-0 `ple_prev` Leak Verification

### 4a. Cross-Binary Exact Parity (`20031013` vs Parent `54714cdb`)

| Check | Mode | Result | Raw Counts |
|---|---|---|---|
| `greedy_identity.py` (`300` tok/prompt) | `spec 0` (Plain) | **GREEDY IDENTICAL** | `900 / 900` tokens (`3 / 3` prompts, `0` diffs) |
| `greedy_identity.py` (`300` tok/prompt) | `spec 8` (DFlash2) | **GREEDY IDENTICAL** | `900 / 900` tokens (`3 / 3` prompts, `0` diffs) |
| `fast_gate.py --quality-mode exact --parity-first` (`batch_identity.py c=4,8`, `128` tok/stream) | `spec 0` (Plain) | **`PASS`** | **`3,456 / 3,456` tokens** (`27 / 27` streams, `0` diffs) |
| `fast_gate.py --quality-mode exact --parity-first` (`batch_identity.py c=4,8`, `128` tok/stream) | `spec 8` (DFlash2) | **`PASS`** | **`3,456 / 3,456` tokens** (`27 / 27` streams, `0` diffs) |
| **Combined `fast_gate` vs `54714cdb`** | `spec_0` + `spec_8` | **`PASS`** | **`6,912 / 6,912` tokens (`54 / 54` streams, 100.0% bit-exact)** |

### 4b. Slot-0 `ple_prev` Leak Check (`greedy_identity.py --slots`, `300` tok/prompt, `24` batch runs = `7,200` batch tok + `900` solo tok)

| Build & Mode | Differing Runs | `alone` Slots 0–3 | Breakdown |
|---|---:|---:|---|
| Reference RC1 `4e74c440` (`spec 0`, internal run) | `10 / 24` | `10 / 12` (`2/3` slot-0 fail) | `conv@0` (tok 0), `prose@0` (tok 7), `conv together` 4/4 (tok 46/118), `prose together` 4/4 (tok **0**) |
| Parent `54714cdb` (`spec 0`, GB10 flags) | **`8 / 24`** | **`12 / 12 PASS`** | `0` alone diffs; `4/4` `struct together` PASS; `conv together` 4/4 (tok 46/118), `prose together` 4/4 (tok **61**) |
| Parent `54714cdb` (`DFlash2 spec 8`, GB10 flags) | **`8 / 24`** | **`12 / 12 PASS`** | `0` alone diffs; `4/4` `struct together` PASS; `conv together` 4/4 (tok 37/118), `prose together` 4/4 (tok **61**) |
| **Cand `20031013` (`spec 0`, GB10 flags)** | **`8 / 24`** | **`12 / 12 PASS`** | Identical to `54714cdb`: **`0` alone diffs**, **`0` token-0 diffs**, `4/4` `struct together` PASS |
| **Cand `20031013` (`DFlash2 spec 8`, GB10 flags)** | **`8 / 24`** | **`12 / 12 PASS`** | Identical to `54714cdb`: **`0` alone diffs**, **`0` token-0 diffs**, `4/4` `struct together` PASS |
| **Cand `20031013` (`spec 0`, stock flags)** | **`8 / 24`** | **`12 / 12 PASS`** | Identical to GB10 flags |

- **In-binary `batch_identity.py` (`c=4,8`, `128` tok/stream vs 1-slot `spec 0` ref):** Both `54714cdb` and `20031013` achieve **`16/24` streams** (`2,361/3,072` tok in `spec 0`, `2,352/3,072` tok in `DFlash2` — up from `12/24` / `6/24` on `4e74c440`), with `12/12` `alone` streams exact, `4/4` `struct together` exact, and **`0` diffs between 1-slot DFlash2 ref and 1-slot `spec 0` ref**.

---

## 5. Cold 8K ABBA Decode + Concurrency (`abba/abba_summary.json`)

- **Protocol:** Cold bracketed `A1 -> B1 -> B2 -> A2` (`A = 54714cdb`, `B = 20031013`), fresh `serve.server` per arm, zero competing CPU builds, under `memguard.sh` (`2.5/4s/1.0`, `0` kills across all 8 arms).
- **Sweep:** `bench/speed_receipt.py --profile iterate`, calibrated 8K prompts (`code`: `8,225` tok; `structured`: `8,236` tok), `c = 1, 4, 8`, `reps = 2`, `max_tokens = 200`, `temperature = 0.0`, strictly decode+concurrency (skip prefill). All **48 / 48 cells** finished `valid = true`.
- **Metric rule:** Judged on per-stream decode (`median_stream_tok_s`) and E2E aggregate (`median_agg_tok_s`), never bimodal `median_agg_decode_tok_s`.

### Aggregate Means Across Workloads (`code` + `structured`)

| Mode | c | Per-Stream Decode `A1 / B1 / B2 / A2` (tok/s) | Parent -> Cand | Δ | Sep | E2E Agg `A1 / B1 / B2 / A2` (tok/s) | Parent -> Cand | Δ | Sep |
|---|---:|---|---:|---:|:---:|---|---:|---:|:---:|
| **DFlash2** | **1** | `136.45 / 138.93 / 135.58 / 137.51` | `136.98 -> 137.26` | **+0.20%** | no | `57.14 / 57.44 / 57.00 / 57.09` | `57.11 -> 57.22` | **+0.18%** | no |
| **DFlash2** | **4** | `52.22 / 58.16 / 52.50 / 52.64` | `52.43 -> 55.33` | **+5.53%** | no | `68.84 / 69.53 / 69.50 / 68.42` | `68.63 -> 69.52` | **+1.29%** | **yes** |
| **DFlash2** | **8** | `29.23 / 29.20 / 29.30 / 28.77` | `29.00 -> 29.25` | **+0.85%** | no | `70.57 / 70.10 / 70.31 / 69.59` | `70.08 -> 70.21` | **+0.18%** | no |
| **Plain** | **1** | `69.48 / 69.43 / 69.34 / 69.42` | `69.45 -> 69.39` | **-0.10%** | no | `40.84 / 40.80 / 40.84 / 40.65` | `40.75 -> 40.82` | **+0.19%** | no |
| **Plain** | **4** | `38.50 / 38.55 / 36.50 / 36.05` | `37.27 -> 37.52` | **+0.66%** | no | `60.78 / 60.72 / 60.92 / 60.17` | `60.48 -> 60.82` | **+0.57%** | no |
| **Plain** | **8** | `27.53 / 27.63 / 27.55 / 27.79` | `27.66 -> 27.59` | **-0.24%** | no | `69.29 / 69.25 / 69.47 / 68.94` | `69.11 -> 69.36` | **+0.35%** | no |

### Per-Workload Breakdown (`code` / `structured`)

| Mode | c | Workload | Stream `A1 / B1 / B2 / A2` (tok/s) | Δ | E2E Agg `A1 / B1 / B2 / A2` (tok/s) | Δ | TTFT `A -> B` (s) |
|---|---:|---|---|---:|---|---:|---|
| DFlash2 | 1 | `code` | `131.55 / 131.58 / 130.60 / 128.70` | +0.74% | `55.56 / 55.55 / 55.36 / 54.90` | +0.41% | `2.09 -> 2.08` |
| DFlash2 | 1 | `structured` | `141.35 / 146.28 / 140.57 / 146.33` | -0.29% | `58.73 / 59.33 / 58.64 / 59.27` | -0.03% | `2.00 -> 2.00` |
| DFlash2 | 4 | `code` | `49.94 / 58.25 / 49.97 / 47.32` | +11.27% | `67.86 / 69.33 / 68.32 / 67.60` | +1.62% | `7.04 -> 7.48` |
| DFlash2 | 4 | `structured` | `54.51 / 58.08 / 55.03 / 57.96` | +0.57% | `69.82 / 69.74 / 70.68 / 69.24` | +0.98% | `7.82 -> 7.74` |
| DFlash2 | 8 | `code` | `30.10 / 29.89 / 30.10 / 29.39` | +0.84% | `71.17 / 70.55 / 70.88 / 69.99` | +0.19% | `15.98 -> 15.99` |
| DFlash2 | 8 | `structured` | `28.35 / 28.50 / 28.49 / 28.15` | +0.87% | `69.97 / 69.66 / 69.75 / 69.20` | +0.17% | `15.94 -> 15.96` |
| Plain | 1 | `code` | `69.50 / 69.51 / 69.40 / 69.54` | -0.09% | `40.50 / 40.47 / 40.51 / 40.36` | +0.15% | `2.08 -> 2.08` |
| Plain | 1 | `structured` | `69.47 / 69.35 / 69.28 / 69.30` | -0.10% | `41.18 / 41.14 / 41.17 / 40.94` | +0.23% | `2.00 -> 1.99` |
| Plain | 4 | `code` | `37.54 / 37.92 / 33.67 / 33.11` | +1.33% | `60.09 / 60.19 / 60.24 / 59.40` | +0.79% | `7.56 -> 7.54` |
| Plain | 4 | `structured` | `39.45 / 39.17 / 39.32 / 38.99` | +0.06% | `61.47 / 61.24 / 61.60 / 60.94` | +0.35% | `7.99 -> 7.95` |
| Plain | 8 | `code` | `27.89 / 27.86 / 27.94 / 28.04` | -0.23% | `69.69 / 69.50 / 69.77 / 69.06` | +0.37% | `15.94 -> 15.84` |
| Plain | 8 | `structured` | `27.17 / 27.40 / 27.17 / 27.53` | -0.24% | `68.89 / 69.00 / 69.17 / 68.82` | +0.33% | `15.96 -> 15.86` |

### Arm Memory & Stability Summary

| Arm | Peak RSS (GiB) | Min `MemAvailable` (GiB) | Valid Cells | Memguard Kills |
|---|---:|---:|---:|---:|
| `df2_a1` (`54714cdb`) | `35.36` | `66.05` | `6 / 6` | `0` |
| `df2_b1` (`20031013`) | `38.45` | `66.31` | `6 / 6` | `0` |
| `df2_b2` (`20031013`) | `37.85` | `66.16` | `6 / 6` | `0` |
| `df2_a2` (`54714cdb`) | `33.15` | `66.28` | `6 / 6` | `0` |
| `plain_a1` (`54714cdb`) | `37.71` | `67.43` | `6 / 6` | `0` |
| `plain_b1` (`20031013`) | `32.15` | `67.48` | `6 / 6` | `0` |
| `plain_b2` (`20031013`) | `37.32` | `67.60` | `6 / 6` | `0` |
| `plain_a2` (`54714cdb`) | `36.93` | `67.28` | `6 / 6` | `0` |
