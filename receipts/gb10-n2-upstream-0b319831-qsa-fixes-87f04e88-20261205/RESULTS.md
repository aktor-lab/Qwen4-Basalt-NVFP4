# GB10 (`DGX Spark #2`, `sm_121a`): Upstream `22d2323f..0b319831` Selective QSA & Session-Cache Fixes (`87f04e88` on `20031013`, internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators & co-authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `KEEP` (PASS across independent diff audit, Tier-0 `sm_121a` `ptxas`/`cuobjdump`, CPU CTest 4/4, Python `serve/tests/test_parallel.py` 78/78, GPU QSA rotary-offset bitwise tests 5/5, Tier-1/2 `fast_gate` `5,632/5,632` exact greedy token-ID parity, and cold 8K `c=1,8` ABBA with zero regressions: `c=1` decode `107.52 -> 107.33 tok/s` `-0.172%`, `c=8` E2E `70.32 -> 70.41 tok/s` `+0.128%`, `c=8` stream `30.15 -> 30.20 tok/s` `+0.166%`, identical `719.18 MiB` drafter VRAM, `0` memguard kills, `0` compaction stalls).**

## Summary

- **Branch / commit:** `private lab engine` branch `opt/qwen4-upstream-0b319831-qsa-fixes` @ `87f04e88fb8f2d97805534b532bc513b105317c0`
- **Parent / baseline:** `private lab engine` branch `rebase/qwen4-rc1-slot0-cma-fixes` @ `20031013d03097fde405d85559640d06bfeb8912`
- **Card / lane:** `DGX Spark #2` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, `sm_121a`).
- **Built binaries (CAS `sm_121a`):**
  - Parent `20031013`: `cdc2d3358bc0ef138f86f478f86dca1d090a71f4ad43d78d732915fc9aae9b65`
  - Candidate `87f04e88`: `562175930d41af9a909c2794eb7d9f859bd9c3afffee10aaccdf4fc70c838348`
- **Weights & drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`.
- **Guard:** Every GPU process wrapped in `memguard.sh` (`2.5 GiB` soft / `4s` hold / `1.0 GiB` hard); **0 memguard kills** and **0 `compact_stall` events** across all 21 guarded GPU runs (5 GPU kernel tests + 12 parity sessions + 4 ABBA arms).

## 1. Independent Diff Audit (`20031013..87f04e88`, 8 commits, 25 files, `+224 / -78`)

Cherry-picked 8 fixes from `jesdga95/basalt` `22d2323f..0b319831` (skipping community JSONs `144cdbe7`/`bd262913` and pinned prefill GEMM `ed511041`/`789d6fac` which alters tail-chunk FP32 bits vs RC1 oracle):
1. `124754c5` — `qwen4exp: disable lazy GDN commit under --profile (#1339)` (`commit.cpp`, `record_inputs.cpp`, host-only).
2. `b4af2aab` — `serve: match byte-less turn markers by id in meet_held (#1340)` (`prefix_anchor.hpp`, `prefix_anchor_test.cpp`, host-only).
3. `546ea0cb` — `qwen4exp: override disk_row_cells() with QSA idx_block (#1311)` (`qfn_session.hpp`, host-only).
4. `427d15db` — `qwen4exp: the indexer commit rotates the kept rows by the window's rotary offset` (only CUDA TU touched: `native_qsa_indexer.cu`, `native_qsa_indexer_body.inc`, `native_qsa_indexer.hpp`, `qsa_seg.hpp`, `commit.cpp`, `batch_capture.cpp`, `record_qsa.cpp`, + 3 GPU parity tests).
5. `3df3b5c8` — `core, serve: honor conversation-cache budget in put_slot and support configurable session headers`.
6. `2b44035e` — `serve: also recognize x-opencode-session ahead of x-session-id`.
7. `102e3796` — `serve: support per-request x-session-conversations: 1 slot pin`.
8. `87f04e88` — `serve: drop the pin_session hunk run_raw never defines`.

**`sm_121a` risk check:**
- `native_qsa_indexer_body.inc` adds a single uniform scalar `int rope_off` (one `__ldg` + integer subtraction per verify row in `commit_layers` / `commit_seg` / `append`).
- **0 B static SMEM growth:** `q4_flash`/`kA3b` stays at `640 B`, `q4_moe` stays at `1,152 B` (<< `101,376 B` / `99 KiB` Blackwell ceiling).
- **No 128-member spill trap:** Parameter structs grow by `+16 B` (`QsaCommitLayers` `1,040 -> 1,056 B`; `QsaSegCommit` `416 -> 432 B`); no local arrays or register-resident structs added.
- On text-only prompts (`rope_pos == pos`), `rope_off == 0`, preserving strict bitwise identity against parent `20031013`.

## 2. Tier-0 `sm_121a` `ptxas`/`cuobjdump` & Unit/GPU Parity Tests

Compiled on `DGX Spark #2` (`sm_121a`, `-DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121a-real` via `basalt_build.sh`), plus direct `nvcc -Xptxas=-v --use_fast_math` audit of the sole modified CUDA TU (`src/models/qwen4exp/kernels/native_qsa_indexer.cu`) passed through `compile_stage.py check-ptxas`:

- **`compile_stage.py check-ptxas` (`native_qsa_indexer.cu`, `sm_121a`):** **PASS** (`22/22` kernels / `44` ptxas lines checked, **`0 B` spill stores, `0 B` spill loads, `0 B` stack**, max **`39` regs** vs `40` on parent `20031013`, max **`1,152 B`** static SMEM `<= 101,376 B`).
- **`cuobjdump --dump-resource-usage` (`native_qsa_indexer.cu.o`, parent `20031013` -> cand `87f04e88`):**

| Kernel (`q4_flash` / `kA3b` and `q4_moe`) | Parent Regs | Cand Regs | Static SMEM (`ptxas`) | `cuobjdump` SHARED (+1,024 B) | Stack / Local / Spills |
|---|---:|---:|---:|---:|---|
| `commit_seg<false>` | 39 | **35 (-4)** | 640 B / 1,152 B | 1,664 B / 2,176 B | **0 / 0 / 0** |
| `commit_seg<true>` | 40 | **35 (-5)** | 640 B / 1,152 B | 1,664 B / 2,176 B | **0 / 0 / 0** |
| `commit_layers<false>` | 39 | **38 (-1)** | 640 B / 1,152 B | 1,664 B / 2,176 B | **0 / 0 / 0** |
| `commit_layers<true>` | 35 | **39 (+4)** | 640 B / 1,152 B | 1,664 B / 2,176 B | **0 / 0 / 0** |
| `append<false>` / `append<true>` | 21 | **21 (0)** | 640 B / 1,152 B | 1,664 B / 2,176 B | **0 / 0 / 0** |
| `append_blocks` / `append_first` / `append_tail` | 12–22 | **12–22 (0)** | 0–1,152 B | 0–2,176 B | **0 / 0 / 0** |

### Automated Test Suite (100% PASS)

| Suite | Result | Details |
|---|---|---|
| CPU CTest (`core_header_tests`, `program_header_tests`, `version_flag_test`, `list_flags_test`) | **4 / 4 PASS** (`0.14 s`) | Covers `conversation_cache_test` (`put_slot` budget) and `prefix_anchor_test` (byte-less turn markers) |
| Python serve unit tests (`serve.tests.test_parallel`) | **78 / 78 OK** (`63.47 s`) | Covers `x-opencode-session`, `--session-headers`, and `x-session-conversations: 1` slot pinning |
| GPU `dec_commit_parity` (base, `--finisher`, `--lazy`) | **3 / 3 BITWISE** | `n_keep 0..7` with/without rotary offsets (`+23`, `-1`), 200 finisher epochs, 160 lazy cases (`max rel diff 6.40e-07`) |
| GPU `qsa_dec_fused_parity 20` | **BITWISE** | `720` windows, `2,520` cells (`+37` rotary offset every other pass), `3.92x–5.82x` fused speedup |
| GPU `qsa_seg_parity 20` | **BITWISE** | `S = 1, 2, 5, 8` INT8 & FP16 with per-slot rotary offsets (`0, 19, 38`) |

## 3. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first --arch sm_121`)

All sessions ran under `memguard.sh` (`2.5/4s/1.0`) with `--kv int8 --ple-io mapped --prompt-cache 0 --deterministic-parity --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`:

| Concurrency | Tokens / Mode | `87f04e88` `spec_0` vs `20031013` | `87f04e88` `spec_8` vs `20031013` | `87f04e88` `spec_8` vs `spec_0` | Notes |
|---|---:|---|---|---|---|
| `c=1` (5 prompts incl. zero-slot repeat) | 1,280 | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** (repeat PASS) | **BIT-EXACT** | Identical `923 / 2,541` (`36.32%`) drafts |
| `c=4` (cold 4-slot BGEN batch) | 512 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | Identical `324 / 534` (`60.67%`) drafts |
| `c=8` (cold 8-slot BGEN batch, 8K slot 0) | 1,024 | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `df2_busy_slots=8` plain windows |
| **Combined `fast_gate` Tier 1 & Tier 2** | **2,816 / mode** | **PASS (`2,816 / 2,816`)** | **PASS (`2,816 / 2,816`)** | **BIT-EXACT (`5,632 / 5,632`)** | `fast_gate_tier1.json` & `gate_pass.json`: **PASS** |

## 4. Cold ABBA Decode + Concurrency (`speed_receipt.py --profile iterate`, Skip Prefill)

Cold bracketed ABBA (`A1_parent_20031013 -> B1_cand_87f04e88 -> B2_cand_87f04e88 -> A2_parent_20031013`), fresh `serve.server` launched from each arm's own worktree (`wt-20031013` for A, `wt-87f04e88` for B, exercising both binary and `serve/` Python changes) under `memguard.sh`, calibrated 8K prompts (`8,199` code / `8,210` structured, `--nonce-seed sm121`, `--cal-cache`), `c=1,8`, 2 reps, 200 output tokens, DFlash2 (`--spec 8 --dflash2`), `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --vram-elastic --expert-cache 10240`. Long prefill sweeps skipped per policy. All **16 / 16 cells** finished `valid = true`.

### Headline ABBA Comparison (`mean(A1, A2)` vs `mean(B1, B2)`)

| Metric (8K calibrated, NVFP4 DFlash2) | Parent `20031013` (`A1 / A2`) | Candidate `87f04e88` (`B1 / B2`) | Delta | Separated? |
|---|---:|---:|---:|:---:|
| `c=1` Decode / Per-Stream (tok/s) | **107.52** (`107.48 / 107.56`) | **107.33** (`107.72 / 106.95`) | **-0.172%** | no |
| `c=1` Aggregate E2E (tok/s) | **51.20** (`51.43 / 50.98`) | **50.94** (`51.00 / 50.88`) | **-0.518%** | no |
| `c=8` Aggregate E2E (tok/s) | **70.32** (`70.09 / 70.56`) | **70.41** (`70.39 / 70.43`) | **+0.128%** | no |
| `c=8` Per-Stream Decode (tok/s) | **30.15** (`29.86 / 30.44`) | **30.20** (`30.20 / 30.21`) | **+0.166%** | no |
| Drafter Head + Scratch VRAM (MiB) | **719.18** | **719.18** | **0.00 MiB** | no |
| Server Group Peak RSS (GiB) | **46.290** (`46.313 / 46.266`) | **46.325** (`46.311 / 46.339`) | **+0.036 GiB (+0.08%)** | no |
| System Min `MemAvailable` (GiB) | **69.811** (`69.716 / 69.905`) | **69.842** (`69.819 / 69.864`) | **+0.031 GiB (+0.04%)** | no |

### Per-Workload & Raw Per-Arm Breakdown

| Arm | Binary (`sm_121a`) | Peak RSS (GiB) | Min Avail (GiB) | `code` c=1 Str / E2E / TTFT | `struct` c=1 Str / E2E / TTFT | `code` c=8 E2E / Str | `struct` c=8 E2E / Str | Valid |
|---|---|---:|---:|---|---|---|---|---|
| `A1_parent_20031013` | `cdc2d335` | 46.313 | 69.716 | `102.26 / 50.22 / 2.028s` | `112.69 / 52.64 / 2.029s` | `70.84 / 30.98` | `69.33 / 28.74` | 4/4 |
| `B1_cand_87f04e88` | `56217593` | 46.311 | 69.819 | `101.80 / 49.23 / 2.110s` | `113.63 / 52.77 / 2.033s` | `71.42 / 31.66` | `69.36 / 28.73` | 4/4 |
| `B2_cand_87f04e88` | `56217593` | 46.339 | 69.864 | `101.25 / 49.10 / 2.108s` | `112.65 / 52.65 / 2.026s` | `70.90 / 31.02` | `69.96 / 29.39` | 4/4 |
| `A2_parent_20031013` | `cdc2d335` | 46.266 | 69.905 | `101.53 / 49.20 / 2.105s` | `113.59 / 52.75 / 2.034s` | `71.52 / 31.72` | `69.59 / 29.16` | 4/4 |

- **Sanity-check notes:**
  1. `A1` ran prompt calibration immediately before `code c=1`, giving a slightly lower `code c=1` TTFT (`2.028 s`, E2E `50.22 tok/s`), whereas `B1`, `B2`, and `A2` all reused `cal_cache.json` and matched closely (`2.110 / 2.108 / 2.105 s`, E2E `49.23 / 49.10 / 49.20 tok/s`).
  2. `abba_summary.json` raw `engine_telemetry` parsed Basalt's shared persistent `engine.log` (which retains prior-day entries across restarts), so headline speed and throughput are strictly sourced from per-arm HTTP SSE `receipt.json` (`median_stream_tok_s` and `median_agg_tok_s`, never bimodal `median_agg_decode_tok_s`).
  3. `vmstat` confirmed `0` `compact_stall` and `0` `pswpout` deltas across all 4 ABBA arms (`thp_fault_alloc` deltas `+13 / +5 / +8 / 0`).
- **`fast_gate.py --tier 2 --quality-mode exact --parity-first --arch sm_121`:** **PASS** (`gate_pass.json`: `8k_c1_tok_s` `-0.172% >= -2.0%`, `8k_c8_tok_s` `+0.128% >= -2.0%`, `spec_0` & `spec_8` `2,816/2,816` exact).

## Artifacts

- `tier0_87f04e88_sm121.json`, `check_ptxas_touched_{parent,cand}.json`, `native_qsa_indexer_{parent,cand}_cuobjdump.txt`: `sm_121a` Tier-0 `ptxas`/`cuobjdump` audit receipts.
- `ctest_cpu.log`, `pytest_serve_parallel.log`, `gputest_*.log`: CPU CTest (`4/4`), Python `serve/tests/test_parallel.py` (`78/78`), and GPU QSA rotary-offset bitwise parity (`5/5`) logs.
- `parity/{parity_summary.json,spec0_parity.json,spec8_parity.json}`: Exact greedy token-ID parity receipts (`5,632/5,632`).
- `fast_gate_tier1.json`, `gate_pass.json`: `fast_gate.py` Tier-1 & Tier-2 PASS receipts.
- `abba_summary.json`, `perf_for_gate.json`, `cal_cache.json`, `abba/<arm>/*`: Full 4-arm cold ABBA receipts and memory/vmstat telemetry.
- `harness/`: Exact build, Tier-0/test, parity, arm runner, and ABBA orchestration scripts.
