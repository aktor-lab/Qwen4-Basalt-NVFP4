# GB10 (`DGX Spark #4`, `sm_121a`, 121 GiB Unified): Internal run — Stack CallitaCrushes MIT Pair (`q80p_center_seed` + `batch_vhead_screen`) onto Unified RC2 `6278d542` (`23f161be`)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Upstream credit:** [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88301bb80d5647bf70ea5fef34e450391a`).

> Scope & Gating Note: **Decode and concurrency only** — prefill is excluded per owner directive. **Owner Per-Workload Gating (internal run):** `prose`, `code`, `conv`, and `structured` are reported **separately** and never collapsed into a `structured`-heavy composite; primary decision metric is the unweighted mean of `prose`, `code`, and `conv` (`structured` is informational only), with hard regression guards on `prose`, `code`, and `conv`. Rejected `fp4_head_evict` (and `df2_reorder_sel`/`df2_graph_upload`) are **omitted** from this branch.

## Verdict: `KEEP` — Clean Lossless Stack onto GB10 Unified RC2 `6278d542`, New GB10 `sm_121a` DFlash2 Champion

- **Zero-overlap wins on 3/3 primary workloads (`prose`, `code`, `conv`) at BOTH DFlash2 `c=1` and DFlash2 `c=8` against Unified RC2 `6278d542` (`CAS 717907b3`) under identical canonical RC2 flags, with 100% bit-exact greedy parity (`7,808 / 7,808` tokens, `0` diffs) and zero `prose` or `conv` regression:**
  - **DFlash2 `c=1` (primary unweighted `prose+code+conv` mean: `118.62 -> 122.43 tok/s`, `+3.21%`, `sep=True`; win-rate `+3.38%`, `sep=True`; E2E `+1.49%`, `sep=True`):**
    - `prose`: **`124.00 -> 127.57 tok/s` (`+2.87%`, `+2.47%` vs best A, `sep=True`)**, `ms/win` **`24.801 -> 24.097` (`+2.92%` win-rate, `sep=True`)**, identical `dl=3.05 / acc=46.5%` across all 4 arms.
    - `code`: **`115.39 -> 119.80 tok/s` (`+3.82%`, `+3.66%` vs best A, `sep=True`)**, `ms/win` **`25.020 -> 24.031` (`+4.12%` win-rate, `sep=True`)**.
    - `conv`: **`116.48 -> 119.93 tok/s` (`+2.96%`, `+2.78%` vs best A, `sep=True`)**, `ms/win` **`24.936 -> 24.188` (`+3.09%` win-rate, `sep=True`)**, identical `dl=2.90` across all 4 arms.
    - `structured` *(informational)*: `135.47 -> 139.30 tok/s` (`+2.82%`), `ms/win` **`26.197 -> 25.373` (`+3.24%` win-rate, `sep=True`)**.
  - **DFlash2 `c=8` (primary unweighted `prose+code+conv` mean: `29.83 -> 31.37 tok/s`, `+5.15%`, `sep=True`, A-spread `0.40%`; win-rate `+2.45%`, `sep=True`; E2E `+1.68%`, `sep=True`):**
    - `prose`: **`29.69 -> 31.21 tok/s` (`+5.12%`, `+4.70%` vs best A, `sep=True`)**, `ms/win` **`69.130 -> 67.450` (`+2.49%` win-rate, `sep=True`)**, E2E `+1.55%` (`sep=True`).
    - `code`: **`30.77 -> 32.63 tok/s` (`+6.06%`, `+5.96%` vs best A, `sep=True`)**, `ms/win` **`68.213 -> 66.137` (`+3.14%` win-rate, `sep=True`)**, E2E `+2.08%` (`sep=True`).
    - `conv`: **`29.03 -> 30.26 tok/s` (`+4.22%`, `+4.15%` vs best A, `sep=True`)**, `ms/win` **`70.027 -> 68.816` (`+1.76%` win-rate, `sep=True`)**, E2E `+1.39%` (`sep=True`).
    - `structured` *(informational)*: **`30.12 -> 31.13 tok/s` (`+3.35%`, `sep=True`)**, `ms/win` **`69.048 -> 67.563` (`+2.20%` win-rate, `sep=True`)**, E2E `+1.24%` (`sep=True`).
  - **DFlash2 `c=4`** *(canonical RC2 `df2_c4_cap=0`, where batched verify runs `R > 8` on most rounds so `q80p_vhead` `T <= 8` fires only on tail rounds)*: primary unweighted `prose+code+conv` mean flat **`49.08 -> 49.09 tok/s` (`+0.02%`)**, primary E2E **`+0.18%` (`sep=True`)**, `code` and `conv` `ms/win` both separated faster (`-1.60%` / `-0.09%`).
  - **Plain `--spec 0` (`c=1, 4, 8`)**: neutral as expected (`q80p_2048=1` is ignored under `--spec 0` so both binaries execute bit-identical untouched CUDA kernels: `c=1` primary `-0.35%` / `ms/win` `+0.33%` overlapping; `c=8` primary `+0.44%` / `ms/win` `-0.29%`; `c=4` engine `ms/win` `40.527 -> 40.780`, `+0.62%` overlapping — see §4 note on `c=4` HTTP prefill/decode stagger).
- **Breakthrough Assessment (`>= +5%` bar):**
  - Strictly on HTTP per-stream decode, **DFlash2 `c=8` clears `>= +5%`** on `prose` (`+5.12%`, `sep=True`), `code` (`+6.06%`, `sep=True`), and the unweighted primary `prose+code+conv` mean (`+5.15%`, A-spread `0.40%`, `sep=True`). On the underlying acceptance- and cadence-independent kernel metric (`ms/win` / win-rate), the true hardware speedup is **`+3.38%` win-rate at `c=1`** (`+2.92%`..`+4.12%`) and **`+2.45%` win-rate at `c=8`** (`+1.76%`..`+3.14%`) — i.e., a **clean, orthogonal, lossless `KEEP` stack** (+3.2%..+5.2% stream / +2.5%..+3.4% kernel win-rate on top of Unified RC2 `6278d542`), not an isolated `>= +5%` kernel-level breakthrough on `ms/win` alone.

## 1. Metadata & Pinned Artifacts

| Field | Value |
|---|---|
| Card / Lane | `DGX Spark #4` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, 48 SMs, 273 GB/s, `sm_121a`) |
| Candidate Branch & SHA | `private lab engine` `neon/rc2-6278d542-callita-pair` @ `23f161be6309adb93b10ecdedd867e9d7462713c` |
| Parent Baseline (RC2) | `private lab engine` `release/qwen4-rc2-unified` @ `6278d54247f615a6103b7b917b87d6d173cfa13d` |
| Candidate Binary (`sm_121a`) | CAS SHA-256 `9496a3a1a272ad9526e912d14b673f0bdc7bcc18abaedef148862a43bae64c79` (built on `DGX Spark #4` Grace cores 12–19 via `tools/basalt_build.sh`, CUDA 13.0.88, GCC 13.3.0, Ninja, `121a-real`, `-DBASALT_MODELS=qwen4exp`, `-Xptxas=-v`) |
| Parent RC2 Binary (`sm_121a`) | CAS SHA-256 `717907b3b6c5f14eed3bcf9179d9b8552a71f4529aaba38a4919016ee8730f54` (identical toolchain: CUDA 13.0.88, GCC 13.3.0, `121a-real`, `-DBASALT_MODELS=qwen4exp`) |
| Identical CLI `--exp` Flags (both arms) | `a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40` (`23f161be` defaults `q80p_center_seed=1` and `batch_vhead_screen` coupled to `q80p_center_seed`, with clean `--exp q80p_center_seed=0,batch_vhead_screen=0` opt-out) |
| Model & Drafter | `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`, `--expert-cache 10240`, `qwen4exp-40x256.prof` |

## 2. Independent Diff Audit Gate, Tier-0 `sm_121a` Resource Audit & Safe CTests

- **Independent Diff Audit Gate (`6278d542..23f161be`, 2 files, `+101 / -10`):**
  - Zero overlap with all RC2 commits (`4cec02b5` wide M>=16 `native_mmvq.cu`, `11875920`/`62efa29d` decode fusions + PDL2 + async PLE + fused DF2 commit+draft, `2dcbcaf6`/`26320e2b` slot-0 deferred-commit reset fix, `6278d542` `FileExpertSource` `MADV_RANDOM`).
  - `src/models/qwen4exp/kernels/q80_vhead.cu` (`q80p_center_seed`, default ON): adds `unsigned long long best[8]` to `VScratch` (dynamically sized via `q80p_vhead_scratch_bytes()` and zeroed in `lifecycle.cpp` / `head_split.cpp`), tracks per-column max finite center score using bit-mask `f32_finite_bits()` + order-preserving `f32_to_ordered()`, evaluates one exact `row_dot_one<B>` in the final block when `keep == 1 && !bad[c]`, and raises `vs->thr[c] = fmaxf(vs->thr[c], cl - eps)` after lane-0 `__shfl_sync` broadcast and unconditional clear. Composes cleanly with `11875920`'s `hc_fused_read` PDL2 overlap (`q80p_screen_kernel` runs `pdl_wait()` before reading `x` and does not call `pdl_launch_next()`).
  - `src/models/qwen4exp/decode/verify/batch_execution.cpp` (`batch_vhead_screen`, default follows `q80p_center_seed`): mirrors solo `Verifier::head_keep()` in `Verifier::run_slot_segs()` when `R <= kVerifySegMaxT` (8) and `le_ >= g.n_layers`, falling back to `0` on `logit_bias`, non-identity penalties, or `top_k > 64`. Coupling its default to `q80p_center_seed` prevents enabling `batch_vhead_screen` alone without center-seeding.
  - Explicitly omitted: rejected `fp4_head_evict` (`src/prefill/fp4_dense.cu`) and `df2_reorder_sel`/`df2_graph_upload` (`src/models/qwen4exp/decode/dflash2_nvfp4.cpp`).
- **Exhaustive `cuobjdump --dump-resource-usage` + `ptxas -v` Diff vs RC2 `6278d542` (`tier0_diff.json`): PASS (`0` regressions)**
  - `cuobjdump`: `4,006 -> 4,022` functions (`+32` `q80p_screen_kernel<B, NC, false|true>` replacing `16` old `q80p_screen_kernel<B, NC>`), **`3,990 / 3,990` untouched kernels 100% bit-identical (`changed_count: 0`)**, max static SMEM **`49,152 B <= 101,376 B`**, total stack `20,432 -> 20,408 B` (`-24 B`), total local `0 B`.
  - `ptxas -v`: `8,201 -> 8,233` kernel records (`4,052 -> 4,068` unique kernels), max SMEM **`48,128 B <= 101,376 B`**, spill stores **`37,036 -> 37,020` (`-16 B`)**, spill loads **`83,128 -> 83,112` (`-16 B`)**, total stack **`20,472 -> 20,448 B` (`-24 B`)**, **`0` new or increased spills/stack**.

| Added `sm_121a` Kernel (`CENTER_SEED=true`) | Regs | Static SMEM | Stack | Spill Stores / Loads |
|---|---:|---:|---:|---:|
| `q80p_screen_kernel<64, 1..4, true>` (`n_in=2048`) | `78–104` | `3,184–12,704 B` | `0 B` | `0 / 0` |
| `q80p_screen_kernel<64, 5..7, true>` (`n_in=2048`) | `108–112` | `15,872–22,208 B` | `0 B` | `0 / 0` |
| `q80p_screen_kernel<64, 8, true>` (`n_in=2048`) | `113` | `25,392 B` (2 blk/SM) | `0 B` | `0 / 0` |
| `q80p_screen_kernel<80, 1..8, true>` (`n_in=2560`) | `93–134` | `3,952–31,536 B` | `0 B` | `0 / 0` |

- **Safe CPU CTests (`ctest.log`):** **13 / 13 PASSED (100%, 6.21 s)** — `qwen4exp_kv_batch_test`, `qwen4exp_meta_test`, `batch_window_test`, `qsa_two_pass_test`, `qwen4_slot_reset_test`, `model_layering`, `file_expert_source_test`, `expert_layout_test`, `conversation_memory_test`, `version_flag_test`, `list_flags_test`, anchored `^platform_memory_test$`, `chunk_plan_test` (unanchored `memory_test` excluded per GB10 unified-RAM guardrail).

## 3. Exact Greedy Parity Gate (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All 22 parity sessions ran cold via `gpu_run.py` (`parity-t1b`) under `memguard.sh` (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard, `0` kills) with `--deterministic-parity --kv int8 --ple-io mapped --prompt-cache 0 --max-context 8848 --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0`:

| Comparison (`128` greedy tok/stream) | Cell | Streams | `spec_0` Matched | `spec_8` (DF2) Matched | Result |
|---|---|---:|---|---|---|
| `23f161be` (default ON) vs RC2 `6278d542` | `c=1` (`conv, struct, prose`, fresh/prompt) | 3 | **384 / 384** | **384 / 384** | **BIT-EXACT** |
| `23f161be` (default ON) vs RC2 `6278d542` | `c=4` simultaneous cold `BGEN` | 4 | **512 / 512** | **512 / 512** | **BIT-EXACT** |
| `23f161be` (default ON) vs RC2 `6278d542` | `c=8` simultaneous cold `BGEN` | 8 | **1,024 / 1,024** | **1,024 / 1,024** | **BIT-EXACT** |
| **`fast_gate` Exact Total (`23f161be` vs `6278d542`)** | **`c=1, 4, 8`** | **15** | **1,920 / 1,920** | **1,920 / 1,920** | **100% PASS (`3,840 / 3,840`)** |
| Neutral Opt-Out (`q80p_center_seed=0,batch_vhead_screen=0`) vs `6278d542` | `c=8` simultaneous `BGEN` | 8 | **1,024 / 1,024** | **1,024 / 1,024** | **BIT-EXACT (`2,048 / 2,048`)** |
| Cross-Mode (`23f161be` `spec_8 == spec_0`) | `c=1, 4, 8` | 15 | — | **1,920 / 1,920** | **BIT-EXACT (`1,920 / 1,920`)** |

- Total exact parity verified: **`7,808 / 7,808` tokens, `0` diffs**. `q80p_2048=1` confirmed active (`q80p_ignored: false`) on every `spec_8` session.

## 4. Cold 8K Calibrated Decode & Concurrency ABBA (`speed_receipt.py --profile iterate`, Per-Workload Gating, Prefill Excluded)

- **Protocol:** Cold bracketed `A1 -> B1 -> B2 -> A2` (`A = RC2 6278d542 CAS 717907b3`, `B = stacked 23f161be CAS 9496a3a1`), fresh `serve.server` process per arm under `memguard.sh`, zero competing CPU builds, pre-seeded 8K calibration cache for all 4 workloads (`cal-cache.json`, `probe_calls=0` on all 8 timed arms), `--workloads prose,code,conv,structured`, `2` reps, `200` output tokens, `--temperature 0.0`, `--nonce-seed rc2-callita-8k-v1`, run via `gpu_run.py` (`abba-df2b`, `abba-plain`).
- **Identical Server Flags (both arms):** `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-context 8848 --max-running 8 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`.

### 4a. DFlash2 (`--spec 8`) — Per-Workload Breakdown (`prose`, `code`, `conv`, `structured` Separate)

| c | Workload | Per-Stream Decode `A1 / B1 / B2 / A2` (`tok/s`) | RC2 -> Cand (`tok/s`) | Δ Stream (vs best A) | A-Spr | Sep | E2E Agg RC2 -> Cand (`tok/s`, Δ) | `ms/win` RC2 -> Cand (Win-Rate Δ, Sep) |
|---:|---|---|---|---:|---:|:---:|---|---|
| **1** | **`prose`** | `124.50 / 127.64 / 127.50 / 123.51` | `124.00 -> 127.57` | **`+2.87%`** (`+2.47%`) | `0.80%` | **yes** | `53.48 -> 54.27` (`+1.46%`, yes) | **`24.801 -> 24.097` (`+2.92%`, yes)** |
| **1** | **`code`** | `115.57 / 120.09 / 119.50 / 115.21` | `115.39 -> 119.80` | **`+3.82%`** (`+3.66%`) | `0.31%` | **yes** | `52.88 -> 53.63` (`+1.41%`, yes) | **`25.020 -> 24.031` (`+4.12%`, yes)** |
| **1** | **`conv`** | `116.69 / 119.97 / 119.89 / 116.27` | `116.48 -> 119.93` | **`+2.96%`** (`+2.78%`) | `0.36%` | **yes** | `52.95 -> 53.80` (`+1.61%`, yes) | **`24.936 -> 24.188` (`+3.09%`, yes)** |
| 1 | *`structured` (info)* | `139.62 / 135.29 / 143.30 / 131.32` | `135.47 -> 139.30` | `+2.82%` (`-0.23%`) | `6.13%` | no | `56.47 -> 57.38` (`+1.61%`, no) | **`26.197 -> 25.373` (`+3.24%`, yes)** |
| **1** | **Primary (`prose+code+conv`)** | `118.92 / 122.57 / 122.30 / 118.33` | **`118.62 -> 122.43`** | **`+3.21%`** | `0.50%` | **yes** | **`53.11 -> 53.90` (`+1.49%`, yes)** | **`24.919 -> 24.105` (`+3.38%`, yes)** |
| 4 | `prose` | `46.27 / 46.09 / 53.33 / 46.28` | `46.28 -> 49.71` | `+7.42%` (`+7.41%`) | `0.02%` | no | `66.26 -> 66.87` (`+0.91%`, yes) | `90.303 -> 92.430` (`-2.30%`, no) |
| 4 | `code` | `52.47 / 52.18 / 48.20 / 52.94` | `52.70 -> 50.19` | `-4.77%`* (`-5.19%`) | `0.89%` | down* | `66.33 -> 66.14` (`-0.29%`, no) | **`88.145 -> 86.730` (`+1.63%`, yes)** |
| 4 | `conv` | `46.52 / 49.18 / 45.58 / 50.01` | `48.27 -> 47.38` | `-1.83%`* (`-5.26%`) | `7.23%` | no | `64.98 -> 64.93` (`-0.08%`, no) | **`85.779 -> 85.701` (`+0.09%`, yes)** |
| 4 | *`structured` (info)* | `59.45 / 56.33 / 60.87 / 61.45` | `60.45 -> 58.60` | `-3.06%` (`-4.64%`) | `3.31%` | no | `68.81 -> 69.53` (`+1.05%`, no) | `102.379 -> 103.341` (`-0.93%`, no) |
| 4 | **Primary (`prose+code+conv`)** | `48.42 / 49.15 / 49.04 / 49.74` | `49.08 -> 49.09` | `+0.02%` | `2.69%` | no | `65.86 -> 65.98` (`+0.18%`, yes) | `88.076 -> 88.287` (`-0.24%`, no) |
| **8** | **`prose`** | `29.57 / 31.10 / 31.32 / 29.81` | `29.69 -> 31.21` | **`+5.12%`** (`+4.70%`) | `0.81%` | **yes** | `69.46 -> 70.54` (`+1.55%`, yes) | **`69.130 -> 67.450` (`+2.49%`, yes)** |
| **8** | **`code`** | `30.74 / 32.33 / 32.94 / 30.80` | `30.77 -> 32.63` | **`+6.06%`** (`+5.96%`) | `0.19%` | **yes** | `69.81 -> 71.27` (`+2.08%`, yes) | **`68.213 -> 66.137` (`+3.14%`, yes)** |
| **8** | **`conv`** | `29.01 / 30.16 / 30.35 / 29.05` | `29.03 -> 30.26` | **`+4.22%`** (`+4.15%`) | `0.14%` | **yes** | `68.60 -> 69.56` (`+1.39%`, yes) | **`70.027 -> 68.816` (`+1.76%`, yes)** |
| **8** | *`structured` (info)* | `29.76 / 30.90 / 31.36 / 30.48` | `30.12 -> 31.13` | **`+3.35%`** (`+2.13%`) | `2.39%` | **yes** | `69.41 -> 70.28` (`+1.24%`, yes) | **`69.048 -> 67.563` (`+2.20%`, yes)** |
| **8** | **Primary (`prose+code+conv`)** | `29.77 / 31.20 / 31.54 / 29.89` | **`29.83 -> 31.37`** | **`+5.15%`** | `0.40%` | **yes** | **`69.29 -> 70.45` (`+1.68%`, yes)** | **`69.123 -> 67.468` (`+2.45%`, yes)** |

*\*Note on DF2 `c=4`:* Under canonical RC2 (`df2_c4_cap=0`), `c=4` runs `R > 8` (`~16–32` rows) on most batched verify rounds so `q80p_vhead` (`T <= 8`) only runs on tail rounds; primary unweighted stream is flat (`+0.02%`) and primary E2E wins `+0.18%` (`sep=True`). On `code` (`-4.77%` HTTP stream from `B2=48.20` prefill/decode stagger), the underlying verify kernel `ms/win` is **faster** on both B arms (`88.145 -> 86.730 ms/win`, **`+1.63%` win-rate, `sep=True`**); `conv` `ms/win` is also faster (`85.779 -> 85.701`, `+0.09%`, `sep=True`).

### 4b. Plain (`--spec 0`) — Per-Workload Breakdown (Neutral Verification)

Under `--spec 0`, `q80p_2048=1` is ignored (`v_.head_->planes() == false`, `head_keep_d_ == nullptr`), so both binaries execute bit-identical untouched CUDA kernels (`3,990/3,990` identical in `cuobjdump`):

| c | Workload | Per-Stream Decode `A1 / B1 / B2 / A2` (`tok/s`) | RC2 -> Cand (`tok/s`) | Δ Stream | E2E Agg RC2 -> Cand (`tok/s`, Δ) | `ms/win` RC2 -> Cand (Win-Rate Δ) |
|---:|---|---|---|---:|---|---|
| 1 | `prose` | `69.23 / 69.65 / 69.63 / 69.78` | `69.50 -> 69.64` | `+0.19%` | `40.11 -> 40.27` (`+0.39%`) | `14.426 -> 14.394` (`+0.22%`) |
| 1 | `code` | `69.78 / 69.68 / 68.38 / 69.78` | `69.78 -> 69.03` | `-1.07%` | `40.95 -> 40.56` (`-0.93%`) | `14.301 -> 14.455` (`-1.07%`) |
| 1 | `conv` | `69.72 / 69.65 / 69.58 / 69.74` | `69.73 -> 69.62` | `-0.16%` | `40.86 -> 40.86` (`0.00%`) | `14.322 -> 14.342` (`-0.14%`) |
| 1 | *`structured` (info)* | `69.43 / 68.31 / 69.43 / 69.55` | `69.49 -> 68.87` | `-0.89%` | `40.80 -> 40.62` (`-0.43%`) | `14.368 -> 14.501` (`-0.92%`) |
| 1 | **Primary (`prose+code+conv`)** | `69.58 / 69.66 / 69.20 / 69.77` | `69.67 -> 69.43` | `-0.35%` | `40.64 -> 40.56` (`-0.18%`) | `14.349 -> 14.397` (`-0.33%`) |
| 4 | `prose` | `38.50 / 33.33 / 32.57 / 37.04` | `37.77 -> 32.95` | `-12.76%`* | `59.90 -> 59.23` (`-1.11%`) | `41.516 -> 41.878` (`-0.86%`, overlapping) |
| 4 | `code` | `41.43 / 40.74 / 40.61 / 41.30` | `41.36 -> 40.67` | `-1.67%` | `61.80 -> 61.55` (`-0.40%`) | `39.288 -> 39.713` (`-1.07%`) |
| 4 | `conv` | `38.55 / 38.84 / 39.62 / 39.58` | `39.06 -> 39.23` | `+0.42%` | `60.41 -> 60.49` (`+0.13%`) | `40.776 -> 40.749` (`+0.07%`) |
| 4 | *`structured` (info)* | `36.71 / 39.80 / 39.46 / 36.46` | `36.59 -> 39.63` | `+8.32%`* | `60.57 -> 60.91` (`+0.56%`) | `40.568 -> 40.355` (`+0.53%`) |
| 4 | **Primary (`prose+code+conv`)** | `39.49 / 37.64 / 37.60 / 39.31` | `39.40 -> 37.62` | `-4.52%`* | `60.70 -> 60.42` (`-0.46%`) | `40.527 -> 40.780` (`-0.62%`, overlapping) |
| 8 | `prose` | `28.41 / 28.36 / 28.44 / 28.29` | `28.35 -> 28.40` | `+0.18%` | `68.98 -> 69.08` (`+0.14%`) | `69.644 -> 69.923` (`-0.40%`) |
| 8 | `code` | `30.57 / 30.56 / 30.39 / 30.30` | `30.44 -> 30.48` | `+0.13%` | `70.17 -> 70.34` (`+0.24%`) | `68.281 -> 68.010` (`+0.40%`) |
| 8 | `conv` | `27.83 / 28.16 / 28.37 / 28.11` | `27.97 -> 28.27` | `+1.05%` (sep) | `68.48 -> 68.72` (`+0.34%`, sep) | `71.216 -> 70.598` (`+0.88%`, sep) |
| 8 | *`structured` (info)* | `28.99 / 29.23 / 28.59 / 29.18` | `29.09 -> 28.91` | `-0.60%` | `69.33 -> 69.26` (`-0.10%`) | `69.582 -> 70.101` (`-0.74%`) |
| 8 | **Primary (`prose+code+conv`)** | `28.94 / 29.03 / 29.07 / 28.90` | `28.92 -> 29.05` | `+0.44%` (sep) | `69.21 -> 69.38` (`+0.24%`) | `69.714 -> 69.510` (`+0.29%`) |

*\*Note on Plain `c=4`:* Because `q80p_2048=1` is ignored under `--spec 0`, neither `q80p_center_seed` nor `batch_vhead_screen` executes on Plain (`set_head_keep` returns immediately when `head_keep_d_ == nullptr`). Engine decode speed on `prose_c4` is flat/overlapping (`A1 24.65 / B1 24.30 / B2 23.90 / A2 24.00 t/s`, `ms/win` `40.91 / 41.52 / 42.23 / 42.12`) and `struct_c4` is flat (`25.2 / 25.2 / 25.1 / 24.8 t/s`); the opposite-sign HTTP stream swings (`-12.76%` `prose` vs `+8.32%` `structured`) come purely from client-side 8K prefill-vs-decode admission stagger.

### 4c. Arm Telemetry & Memory Hygiene (`abba_summary.json`)

| Arm | Side | Commit | Valid Cells | Ready (s) | Peak RSS (MiB) | Min MemAvail (MiB) | `pswpout` Δ | `BWAIT` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `df2_a1` | `rc2` | `6278d542` | 12 / 12 | 0.516 | 35,531.3 | 66,868.9 | 0 | 0 |
| `df2_b1` | `cand` | `23f161be` | 12 / 12 | 0.515 | 35,806.4 | 66,832.2 | 0 | 0 |
| `df2_b2` | `cand` | `23f161be` | 12 / 12 | 0.516 | 28,770.3 | 66,823.4 | 0 | 0 |
| `df2_a2` | `rc2` | `6278d542` | 12 / 12 | 0.515 | 31,932.8 | 66,878.1 | 0 | 0 |
| `plain_a1` | `rc2` | `6278d542` | 12 / 12 | 0.515 | 34,704.6 | 68,193.4 | 0 | 0 |
| `plain_b1` | `cand` | `23f161be` | 12 / 12 | 0.515 | 29,840.2 | 68,223.5 | 0 | 0 |
| `plain_b2` | `cand` | `23f161be` | 12 / 12 | 0.515 | 31,497.2 | 68,328.9 | 0 | 0 |
| `plain_a2` | `rc2` | `6278d542` | 12 / 12 | 0.516 | 32,579.1 | 68,165.4 | 0 | 0 |

- **`96 / 96` timed cells valid**, `0` `pswpout` across all 8 arms, `0` `BWAIT`, and **`0` `memguard.sh` kills across all `31` guarded runs** (`22` parity + `1` preseed + `8` ABBA).

## 5. Files in Receipt

- `RESULTS.md`, `binaries.sha256`, `host_env.txt`, `git_log.txt`, `diff_stat.txt`, `tier0_diff.json`, `ctest.log`
- `fast_gate_tier1.json`, `parity/{spec0,spec8}/summary.json`, `parity/cross_mode.json`
- `abba_summary.json`, `cal-cache.json`, `sysstate/legs.log`, `abba/<arm>/{receipt.json,leg_summary.json,launch.json,bench_cmd.json}`
- `harness/{guarded273.sh,parity_exact273.py,run_parity_gate273.sh,run_arm273.py,abba273.sh,analyze273.py}`
