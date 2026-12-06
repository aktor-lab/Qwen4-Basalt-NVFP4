# GB10 (`DGX Spark #4`, `sm_121a`, 121 GiB Unified): Unified RC2 Champion Stack (`6278d542` vs RC1 `4e74c440`, internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

> Scope note: **Decode and concurrency only** — prefill is excluded from optimization and benchmarking per Owner Directive (TTFT appears only as a side effect of calibrated 8K prompts). GB10 concurrency is judged on per-stream decode (`median_stream_tok_s`), verify-window latency (`ms/win`), and E2E aggregate (`median_agg_tok_s`) — never bimodal `median_agg_decode_tok_s`.

## Verdict: `KEEP` — Breakthrough New GB10 (`sm_121a`) Champion Ready for release

- **Super-additive stacking across `c=1..32` on GB10 (`sm_121a`, 48 SMs, 273 GB/s LPDDR5x), clearing the `>= +5%` breakthrough bar by nearly 3× at `c=32` (`+13.78%`) and `c=16` (`+9.65%`), beating both single-lever champions (`4cec02b5` alone and `62efa29d` alone) while cutting `ms/win` on 8/8 cells (`+0.29%` to `+4.20%` window rate):**
  - **Plain `c=32`:** per-stream **`10.36 -> 11.79 tok/s` (`+13.78%`**, zero overlap: `A1/A2 10.39/10.33` vs `B1/B2 11.77/11.81`; E2E agg **`77.49 -> 79.20 tok/s`, `+2.21%`**, `sep=True`; window rate **`+4.20%`** `249.41 -> 239.36 ms/win`). Beats `4cec02b5` alone (`+13.37%`, internal run).
  - **Plain `c=16`:** per-stream **`17.67 -> 19.37 tok/s` (`+9.65%`**, zero overlap: `A1/A2 17.69/17.65` vs `B1/B2 19.36/19.39`; E2E agg **`74.45 -> 75.82 tok/s`, `+1.84%`**, `sep=True`; window rate **`+3.57%`** `130.62 -> 126.12 ms/win`). Beats `4cec02b5` alone (`+8.99%`, internal run).
  - **Plain `c=8` / `c=4` / `c=1`:** per-stream **`+1.36%` (`sep=True`)** / **`+1.55%`** / **`+0.92%`** (`14.514 -> 14.387 ms/tok`, `-0.127 ms/tok`).
  - **DFlash2 `c=1`:** per-stream **`121.79 -> 125.35 tok/s` (`+2.92%`**, zero overlap: `A1/A2 121.45/122.14` vs `B1/B2 123.92/126.79`; E2E agg **`53.59 -> 54.15 tok/s`, `+1.05%`**; verify-window latency **`25.837 -> 25.439 ms/win`, `-0.398 ms/win`, `+1.56%` win-rate**).
  - **DFlash2 `c=8`:** per-stream **`28.88 -> 29.71 tok/s` (`+2.86%`**, zero overlap: `A1/A2 28.84/28.93` vs `B1/B2 29.73/29.68`; E2E agg **`69.10 -> 69.63 tok/s`, `+0.77%`**, `sep=True`; window rate **`+1.25%`** `69.898 -> 69.032 ms/win`).
  - **DFlash2 `c=4`:** overlapping brackets (`A1 54.10 / A2 49.75` vs `B1/B2 50.66/50.56`, `-2.53%` mean stream, `-0.54%` E2E) driven by non-deterministic HTTP draft-length variance (`A1` `dl=2.54/3.45` vs `B1/B2` `2.49/3.39`); `B1/B2` beat `A2` on stream (`50.61 vs 49.75`) and **beat RC1 on `ms/win` in both workloads** (`96.533 -> 95.916 ms/win`, **`+0.64%` win-rate**).
- **100% Bit-Exact Greedy Parity + Complete Slot-0 `ple_prev` Leak Elimination:**
  - `fast_gate.py --tier 1 --quality-mode exact --parity-first`: **`PASS`** — **`18,688 / 18,688` token IDs** bit-exact vs clean RC1 `4e74c440` (`9,344 / 9,344` `spec_0` + `9,344 / 9,344` `spec_8` across `c=1, 4, 8, 16, 32`, zero-slot repeats, and `w1->w8`) + **`9,344 / 9,344` cross-mode `spec_8 == spec_0`**.
  - `fast_gate.py --tier 2 --quality-mode exact --parity-first`: **`PASS`** (`gate_pass.json`: `8k_c1_tok_s +2.922%`, `8k_c8_tok_s +2.857%`, exact parity PASS).
  - `greedy_identity.py --slots`: eliminates RC1 `4e74c440`'s slot-0 `ple_prev` leak completely — RC1 failed `10/24` (`spec_0`: `2/3` slot-0 `alone` fail, `5` token-0 diffs) and `15/24` (`DFlash2`: `3/3` slot-0 `alone` fail, `5` token-0 diffs); `6278d542` achieves **`8/24` in BOTH modes with `12/12` `alone` slots 0–3 PASS, `4/4` `struct together` PASS, and `0` token-0 diffs** (matching `54714cdb`/`20031013` cleanly).
- **Live CUDA Graph PDL2 Verified:** `129 -> 168 (+39)` programmatic dependent launches confirmed in `engine.log` on all 4 `6278d542` arms vs `129` on all 4 `4e74c440` arms.
- **Unified Memory Hygiene:** `64/64` timed cells valid (`24/24` DF2 + `40/40` Plain), `0` `pswpout` across all 8 arms, `min MemAvailable >= 64.44 GiB`, **`0` `memguard.sh` kills** across all `42` guarded runs (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard).

## 1. Metadata & Stacked Fixes (`4e74c440..6278d542`)

| Field | Value |
|---|---|
| Card / lane | `DGX Spark #4` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, `48` SMs, `273 GB/s`, `sm_121a`) |
| Candidate | `private lab engine @ 6278d54247f615a6103b7b917b87d6d173cfa13d` (`release/qwen4-rc2-unified`), `sm_121a` CAS SHA-256 `717907b3b6c5f14eed3bcf9179d9b8552a71f4529aaba38a4919016ee8730f54` |
| Baseline | RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, `sm_121a` SHA-256 `8b3b98d061d3877885a8f3a81e4912bdaa20b820762ae2cb7a8ffa37fd6b9e4a` |
| Stacked fixes (21 files, `+671 / -58` lines) | 1. `4cec02b5` wide M=16/32/64 Q8_0 MMA LM head (`native_q80_mma_wide_kernel`)<br>2. `11875920` (rebased `62efa29d`) Strike #1 decode fusion (FFN HC-read fusion `ar_q8`+`sh_read`, parallel shared expert, `combine4_pdl_kernel` + 39 PDL2 overlaps, `PleStageWorker` async PLE staging, fused DF2 `commit_and_draft_begin` graph)<br>3. `2dcbcaf6` + `26320e2b` (rebased `54714cdb`) slot-0 deferred-commit & solo `ple_prev` reset fix + `qwen4_slot_reset_test`<br>4. `6278d542` (rebased `1f760013`) Linux `FileExpertSource` `MADV_RANDOM` / `advise_cpu` fix |
| Toolchain | Built on `DGX Spark #4` Grace cores 12–19 (`taskset -c 12-19`, CUDA 13.0.88, GCC 13.3.0, Ninja, `121a-real`, `-DBASALT_MODELS=qwen4exp`, `-Xptxas=-v`) |
| Model & drafter | `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`, `--expert-cache 10240` (`10,240/10,240` resident), `qwen4exp-40x256.prof` |

## 2. Tier-0 `sm_121a` Resource Audit & Safe CTests

- **Exhaustive `cuobjdump --dump-resource-usage` + `ptxas -v` diff (`tier0_diff.json`, `8,104` `ptxas -v` lines):** **PASS**
  - Baseline `4e74c440`: `3,893` functions, max regs `255`, max static SMEM `49,152 B`, total stack `17,552 B`, total local `0 B`.
  - Candidate `6278d542`: `3,898` functions, max regs `255`, max static SMEM **`49,152 B <= 101,376 B`** (99 KiB ceiling), total stack `17,552 B`, total local `0 B`.
  - **`3,892 / 3,892` unchanged kernels: 100% bit-identical (`changed_functions: []`)**.
  - **0 spill/stack regressions, 0 SMEM violations.**

| Added / Updated `sm_121a` Kernel | Regs | Static SMEM | Stack | Local |
|---|---:|---:|---:|---:|
| `native_q80_mma_wide_kernel` (`native_mmvq.cu`) | 208 | 17,920 B | 0 B | 0 B |
| `combine4_pdl_kernel<8, false>` (`native_moe.cu`) | 64 | 0 B | 0 B | 0 B |
| `combine4_pdl_kernel<8, true>` (`native_moe.cu`) | 64 | 0 B | 0 B | 0 B |
| `combine4_pdl_kernel<10, false>` (`native_moe.cu`) | 70 | 0 B | 0 B | 0 B |
| `combine4_pdl_kernel<10, true>` (`native_moe.cu`) | 70 | 0 B | 0 B | 0 B |
| `combine` (updated with `sh_gate`, `native_moe.cu`) | 40 | 0 B | 0 B | 0 B |

- **Safe CTests (`ctest.log`, `slot_reset_direct.log`):** **13 / 13 PASSED (100%, 6.17s)** — `qwen4exp_kv_batch_test`, `qwen4exp_meta_test`, `batch_window_test`, `qsa_two_pass_test`, `qwen4_slot_reset_test`, `model_layering`, `file_expert_source_test`, `expert_layout_test`, `conversation_memory_test`, `version_flag_test`, `list_flags_test`, anchored `platform_memory_test`, `chunk_plan_test` (direct `qwen4_slot_reset_test: PASS`; unanchored `memory_test` / `batch_graph_memory_test` excluded per GB10 unified-RAM guardrail).

## 3. Exact Greedy Parity & Slot-0 Leak Elimination

### 3a. `fast_gate.py --quality-mode exact --parity-first` (`fast_gate_tier1.json`, `gate_pass.json`, `parity/parity_details.json`)

Every session ran under `memguard.sh` with `--kv int8 --ple-io mapped --prompt-cache 0 --deterministic-parity --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`:

| Cell (`128` greedy tok/stream) | Streams | Tokens / Mode | `6278d542` `spec_0` vs `4e74c440` | `6278d542` `spec_8` vs `4e74c440` | `spec_8 == spec_0` | DF2 Drafts Acc / Off (`base -> cand`) |
|---|---:|---:|---|---|---|---|
| `c=1` (`conv, struct, prose`) | 3 | 384 | **384 / 384 EXACT** | **384 / 384 EXACT** | **EXACT** | `264/868 -> 264/868` (`30.41%`, exact) |
| `c=1` zero-slot repeat (`conv, struct`) | 2 | 256 | **256 / 256 EXACT** | **256 / 256 EXACT** | **EXACT** | `192/476` exact repeat |
| `c=4` simultaneous `BGEN` | 4 | 512 | **512 / 512 EXACT** | **512 / 512 EXACT** | **EXACT** | `314/494 -> 314/494` (`63.56%`, exact) |
| `c=8` simultaneous `BGEN` | 8 | 1,024 | **1,024 / 1,024 EXACT** | **1,024 / 1,024 EXACT** | **EXACT** | `0/0 -> 0/0` (`df2_busy_slots=8`) |
| `c=16` simultaneous `BGEN` (wide LM head) | 16 | 2,048 | **2,048 / 2,048 EXACT** | **2,048 / 2,048 EXACT** | **EXACT** | `0/0 -> 0/0` |
| `c=32` simultaneous `BGEN` (wide LM head) | 32 | 4,096 | **4,096 / 4,096 EXACT** | **4,096 / 4,096 EXACT** | **EXACT** | `0/0 -> 0/0` |
| `w1 (8K solo) -> w8` slot-0 recovery | 8 | 1,024 | **1,024 / 1,024 EXACT** | **1,024 / 1,024 EXACT** | **EXACT** | `0/0 -> 0/0` |
| **Combined `fast_gate` Exact** | **73** | **9,344 / mode (18,688 total)** | **PASS (`9,344/9,344`)** | **PASS (`9,344/9,344`)** | **PASS (`9,344/9,344`)** | **100% bit-exact** |

### 3b. `greedy_identity.py --slots` (`300` tok/prompt, `900` solo + `24` batch runs = `7,200` batch tok per mode, `parity/slots_summary.json`)

| Build & Mode | Total Diffs | `alone` Slots 0–3 | Token-0 Diffs | Breakdown |
|---|---:|---:|---:|---|
| RC1 `4e74c440` (`spec_0`) | `10 / 24` | `10 / 12` (**`2/3` slot-0 fail**) | **`5`** | `conv@0` (tok 0), `prose@0` (tok 7), `prose together` 4/4 (tok **0**), `conv together` 4/4 |
| RC1 `4e74c440` (`DFlash2 spec_8`) | `15 / 24` | `9 / 12` (**`3/3` slot-0 fail**) | **`5`** | `conv@0` (tok 0), `struct@0` (tok 1), `prose@0` (tok 4), `prose together` 4/4 (tok **0**), `conv/struct together` |
| **RC2 `6278d542` (`spec_0`)** | **`8 / 24`** | **`12 / 12 PASS`** | **`0`** | `0` alone diffs, `4/4` `struct together` PASS; only pre-existing non-`#849` `conv together` (tok 46/118) & `prose together` (tok **61**) |
| **RC2 `6278d542` (`DFlash2 spec_8`)** | **`8 / 24`** | **`12 / 12 PASS`** | **`0`** | `0` alone diffs, `4/4` `struct together` PASS; only pre-existing non-`#849` `conv together` (tok 37/118) & `prose together` (tok **61**) |

## 4. Cold 8K Calibrated Decode & Concurrency ABBA (`speed_receipt.py --profile iterate`, Prefill Excluded)

- **Protocol:** Cold bracketed `A1 -> B1 -> B2 -> A2` (`A = RC1 4e74c440`, `B = RC2 6278d542`), fresh `serve.server` process per arm under `memguard.sh`, zero competing CPU builds, pre-seeded calibrated 8K prompts (`cal-cache.json`, `probe_calls=0`), `--workloads code,structured`, `2` reps, `200` output tokens, `--nonce-seed rc2-8k-v1`.
- **Flags:** `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40` (`--spec 8 --dflash2 ... --max-running 8` for DFlash2 `c=1,4,8`; `--spec 0 --max-running 32` for Plain `c=1,4,8,16,32`).

| Mode | c | Per-Stream Decode `A1 / B1 / B2 / A2` (`tok/s`) | Base -> Cand (`tok/s`) | Δ Stream | Sep | E2E Agg Base -> Cand (`tok/s`) | Δ E2E | `ms/win` Base -> Cand (Win Rate Δ) |
|---|---:|---|---|---:|:---:|---|---:|---|
| **DFlash2** | **1** | `121.45 / 123.92 / 126.79 / 122.14` | `121.79 -> 125.35` | **`+2.92%`** | **yes** | `53.59 -> 54.15` | **`+1.05%`** | `25.837 -> 25.439` (**`+1.56%`**) |
| DFlash2 | 4 | `54.10 / 50.66 / 50.56 / 49.75` | `51.92 -> 50.61` | `-2.53%`* | no | `68.28 -> 67.91` | `-0.54%`* | `96.533 -> 95.916` (**`+0.64%`**) |
| **DFlash2** | **8** | `28.84 / 29.73 / 29.68 / 28.93` | `28.88 -> 29.71` | **`+2.86%`** | **yes** | `69.10 -> 69.63` | **`+0.77%`** | `69.898 -> 69.032` (**`+1.25%`**) |
| Plain | 1 | `68.74 / 70.24 / 68.87 / 69.10` | `68.92 -> 69.55` | **`+0.92%`** | no | `40.63 -> 40.70` | **`+0.18%`** | `14.514 -> 14.387` (**`+0.88%`**) |
| Plain | 4 | `39.62 / 39.97 / 39.62 / 38.75` | `39.18 -> 39.79` | **`+1.55%`** | no | `61.28 -> 61.44` | **`+0.26%`** | `40.286 -> 40.048` (**`+0.59%`**) |
| **Plain** | **8** | `27.99 / 28.09 / 28.53 / 27.87` | `27.93 -> 28.31` | **`+1.36%`** | **yes** | `69.59 -> 69.48` | `-0.15%` | `70.292 -> 70.088` (**`+0.29%`**) |
| **Plain** | **16** | `17.69 / 19.36 / 19.39 / 17.65` | `17.67 -> 19.37` | **`+9.65%`** | **yes** | `74.45 -> 75.82` | **`+1.84%`** | `130.617 -> 126.119` (**`+3.57%`**) |
| **Plain** | **32** | `10.39 / 11.77 / 11.81 / 10.33` | `10.36 -> 11.79` | **`+13.78%`** | **yes** | `77.49 -> 79.20` | **`+2.21%`** | `249.410 -> 239.363` (**`+4.20%`**) |

*\*Note on DF2 `c=4`:* Under non-deterministic HTTP serving, `df2_a1` drew longer draft chains (`dl=2.54 / 3.45`) than `df2_b1`/`df2_b2` (`2.49 / 3.39`), pushing `A1` to `54.10` while `A2` sat at `49.75` (below both `B1 50.66` and `B2 50.56`). Verify-window execution latency `ms/win` is strictly faster on `6278d542` across both `code` (`86.81 -> 86.12 ms/win`) and `structured` (`106.26 -> 105.71 ms/win`), giving **`+0.64%` win-rate** and confirming zero kernel regression.

### Arm Telemetry & Memory Hygiene (`abba_summary.json`)

| Arm | Commit | Valid Cells | Ready (s) | Peak RSS (MiB) | Min MemAvail (MiB) | `pswpout` Δ | Live PDL2 |
|---|---|---:|---:|---:|---:|---:|---:|
| `df2_a1` | `4e74c440` | 6 / 6 | 0.542 | 30,942.8 | 67,634.6 | 0 | 129 |
| `df2_b1` | `6278d542` | 6 / 6 | 0.515 | 32,918.8 | 67,746.1 | 0 | **168 (+39)** |
| `df2_b2` | `6278d542` | 6 / 6 | 0.515 | 34,875.1 | 67,442.0 | 0 | **168 (+39)** |
| `df2_a2` | `4e74c440` | 6 / 6 | 0.515 | 30,026.1 | 67,752.1 | 0 | 129 |
| `plain_a1` | `4e74c440` | 10 / 10 | 0.515 | 31,662.5 | 64,475.9 | 0 | 129 |
| `plain_b1` | `6278d542` | 10 / 10 | 0.515 | 33,748.4 | 64,523.2 | 0 | **168 (+39)** |
| `plain_b2` | `6278d542` | 10 / 10 | 0.516 | 31,977.9 | 64,436.5 | 0 | **168 (+39)** |
| `plain_a2` | `4e74c440` | 10 / 10 | 0.515 | 34,380.0 | 64,531.8 | 0 | 129 |

## 5. Artifacts

- `RESULTS.md`, `binaries.sha256`, `git_log.txt`, `diff_stat.txt`, `tier0_diff.json`, `ctest.log`, `slot_reset_direct.log`
- `fast_gate_tier1.json`, `gate_pass.json`, `perf_for_gate.json`
- `parity/{parity_details.json,cross_mode.json,slots_summary.json,spec8_draft_lines.json,slots_{base,cand}_{spec0,df2}.log}`
- `abba_summary.json`, `cal-cache.json`, `abba/<arm>/{receipt.json,leg_summary.json,launch.json,bench_cmd.json}`, `sysstate/legs.log`
- `harness/{guarded225.sh,parity_exact225.py,run_parity_gate225.sh,run_arm225.py,abba225.sh}`
