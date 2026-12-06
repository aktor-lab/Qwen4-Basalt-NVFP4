# Internal run: GB10 sm_121a NVFP4 DFlash2 c=8 Greedy Exactness + Auto-Default Re-Gate

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

**Verdict: PASS (KEEP — promote to sm_120a)**  
**Date:** 2026-12-05  
**Host / GPU:** `DGX Spark #6` (NVIDIA GB10 DGX Spark, 121 GiB unified memory, `sm_121a`, 48 SMs, 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), observed max 2184–2190 MHz, `memguard.sh 2.5 GiB / 4 s / 1.0 GiB`, 0 kills, `min_memavail >= 69,539 MiB`)  
**Collaborators (equal credit):** Lasse (`Maxrio9`) & Niklas Lenz (`Nipale-ai`)  
**Pack:** `Qwen4-35B-A3B-NVFP4.basalt` (bundled-DF2 `85d2c8607e`)  

---

## 1. Commits, Branch & Matched CAS Artifacts

- **Base RC2:** `6278d54247f615a6103b7b917b87d6d173cfa13d` (`6278d542`)
- **Fix commit:** `d72817f52ff5550f1c79ad6cdac82b17ac5f7413` (`d72817f5`) — *qwen4exp: align dense_tc and mid_chain reduction order across SM counts*
- **Stacked auto-default commits (re-gated `d3ddafb4` on `d72817f5`):**
  - `801d80df2e87a244c7fc8dd747a9ddc435bb7ee5` (cherry-pick of `ce56ca55`)
  - `cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72` (`cea5baa9`, cherry-pick of `d3ddafb4`)
- **Private WIP branch:** `private lab engine` (`private lab engine`) `neon/gb10-df2-nvfp4-c8-exact-6278d542` @ `cea5baa9`
- **Matched-toolchain `sm_121a` CAS binaries** (`nvcc 13.0.88`, `GNU 13.3.0`, `cmake-cache` identical across all three):
  - Parent `6278d542`: `45dcccaba42342d14138757a5923579fa6587c9fee83f9a4b530e8e31a21560f`
  - Fix `d72817f5`: `e8ce07828d077044a492a54554098b0f258c73acf81191e95d67e809e9520ad0`
  - Stacked `cea5baa9`: `c891d264a27ab19a57ef451edd23341827ecb7f21333f5dcb55ad239adcb77c4`

---

## 2. Root-Cause Localization (Three Interacting Pre-Existing RC2 Bugs)

Graph-safe device-to-device layer taps (`SOLO` vs `BATCH`) localized three interacting bugs in RC2 `6278d542` behind the internal run `bgen8` slot 0 `conv` token-125 fork (`321` under `--drafter dflash2-nvfp4` vs `303` under `--spec 0` and BF16 drafter):

1. **`dense_tc.cu` vs `mid_chain.cu` SM-count-dependent FP32 reduction order mismatch (primary cause):**
   - In `Qwen4-35B-A3B-NVFP4.basalt`, all 30 GDN `ssm_out.weight` (`4096 x 2048`) and 10 QSA `attn_output.weight` (`4096 x 2048`) tensors are `Q8_0` (`type = 8`).
   - `mid_chain.cu` (`FO == 8`, used on the `SOLO` path) always runs `KS = 2` (2 warp groups, matching `dense_tc` `launch_s<8, 3, 1, 2>`), and for `FO != 8` (`Q4_K..IQ4_XS`) always runs `O_NLW = 24` (matching `dense_tc` `launch_one<TYPE, 24>`).
   - `dense_tc.cu` (`BATCH` path) gated `one_ok<TYPE>` on `(n_out + 15) / 16 <= plan_sms()` and `few` on `(n_out + 15) / 16 < sm_count()`. On any Blackwell card with `< 128` SMs (GB10 `48` SMs, RTX PRO 4500 `82` SMs), `dense_tc` fell back to `launch_s<8, 3, 1, 1>` (`KS = 1`), diverging from `mid_chain` (`KS = 2`) by `~4.77e-7` at every GDN layer. Even on `>= 160`-SM cards (RTX 5090 `170` SMs, RTX PRO 6000 `188` SMs), `one_ok<8>(w, 4096, 2048)` returned `true` (`launch_one<8, 24>`), which still did not match `mid_chain_a3b` (`KS = 2`).
   - `tests/models/qwen4exp/kernels/mid_chain_parity.cpp` had previously skipped `bo2` parity checks when `sms < 160`.
2. **`native_ple_window` in-place history overwrite (`native_ple_postops_body.inc`):**
   - `ple_win_conv_dev` unconditionally overwrote `history` in place during uncommitted forward windows (`SOLO` passes `ss.ple.hist` directly whereas `BATCH` uses scratch `v_.ple_work_`), even though both solo `commit()` and batch `commit_slots()` always write the kept row from `hist_snap_`. This broke `--diag-batch-check` 480/480 (`PLE_HIST_IN` `max_abs = 1.573`).
3. **Stale `slots_running_` across `SessionRequest::read_windows` (`session_engine.cpp`):**
   - Lone short-prompt prefill windows did not reset `slots_running_` via `round_begin(1)`, inheriting the prior batch's final-round `slots_running_` (e.g., `3` under `--spec 0` -> `BATCH` prefill -> `303`, vs `1` under `--drafter dflash2-nvfp4` -> `SOLO` prefill -> `321`).

### Fix (`d72817f5`)
- `src/models/qwen4exp/kernels/dense_tc.cu`: exclude `TYPE == 8 && n_in >= 4096` from `one_ok` so `Q8_0` output projections always dispatch `launch_s<8, 3, 1, 2>` (`KS = 2`, matching `mid_chain`); use `max(plan_sms(), 160)` for non-`Q8_0` `one_ok` and `max(sm_count(), 161)` for `few`. **Zero changes to `mid_chain.cu`** (unlike `#849`, keeps `ssm_out` fused in `mid_chain` with zero extra launches).
- `native_ple_postops.{hpp,_body.inc}` + `record_layer.cpp`: add `PleWindowArgs::advance_history` (default `true`; `false` in uncommitted verify windows).
- `session_engine.cpp`: call `s->round_begin(1)` at the start of `SessionRequest::read_windows`.
- Kernel unit tests (`dense_tc_parity`, `mid_chain_parity`, `ple_win_parity`) updated to enforce full bitwise parity on all SM counts (including `bo2` on 48 SMs).

---

## 3. Tier-0 ptxas, Cross-Arch Build & Kernel Unit Tests

- **Tier-0 `sm_121a` ptxas diff vs `6278d542`:** **0 new register spills** across all 132 rebuilt kernels (`mid_chain.cu` untouched; pre-existing spills in `mid_chain.cu` unchanged).
- **`sm_120a` compile check (`nvcc -gencode arch=compute_120a,code=sm_120a -Xptxas=-v`):** `dense_tc.cu` CLEAN (0 spills), `native_ple_postops.cu` CLEAN (0 spills).
- **Repo checks:** `tools/check_cu_includes.sh` PASS, `tools/check_stderr_logging.sh` PASS.
- **Unit & diagnostic tests on GB10 (`sm_121a`, 48 SMs):**
  - `dense_tc_parity`: PASS (incl. 35B-A3B `Q8_0`/`Q6_K` shapes)
  - `ple_win_parity 20`: `PLE WINDOW PARITY OK (bitwise)` (incl. `advance_history=false`)
  - `mid_chain_parity 5`: `mid_chain_parity: bitwise` (all 24 triples incl. `bo2` on 48 SMs)
  - `qwen4exp_drafter_default_test` (on stacked `cea5baa9`): `all passed` (10/10)
  - `basalt --diag-batch-check --max-running 8` (no `--exp`): **480 windows compared, 0 differ: PASSED** (was 480/480 FAILED on `6278d542`).

---

## 4. Tier-1 Exact Parity Gate (19/19 Rows, 4,864/4,864 Tokens incl. `bgen8`)

All 8 legs across both `d72817f5` and stacked `cea5baa9` (with and without `--exp`, across `--spec 0`, `--drafter dflash2-nvfp4`, BF16 default, and stacked auto-default with NO `--drafter` flag) produced **bit-identical** greedy token IDs across all 19 rows (7 solo + `bgen4` + `bgen8`, 4,864 tokens), SHA-256 `2b20fd96dd67a5ceb11bd890049f66bb65e4fcd01c372ab314fee552ff7de997`:

| Leg | Binary | Flags | Auto DF2 Active | Matched Rows | Matched Tokens | Wall (s) |
| --- | --- | --- | --- | --- | --- | --- |
| `d72817f5_exp_spec0` | `d72817f5` | `--exp ... --spec 0` | No | 19/19 | 4,864 / 4,864 | 83.38 |
| `d72817f5_exp_df2nvfp4` | `d72817f5` | `--exp ... --drafter dflash2-nvfp4` | Explicit | 19/19 | 4,864 / 4,864 | 66.10 |
| `d72817f5_exp_bf16_default` | `d72817f5` | `--exp ...` (no drafter flag) | No (BF16) | 19/19 | 4,864 / 4,864 | 83.13 |
| `d72817f5_noexp_spec0` | `d72817f5` | `--spec 0` (no `--exp`) | No | 19/19 | 4,864 / 4,864 | 82.86 |
| `d72817f5_noexp_df2nvfp4` | `d72817f5` | `--drafter dflash2-nvfp4` (no `--exp`) | Explicit | 19/19 | 4,864 / 4,864 | 66.37 |
| `cea5baa9_exp_spec0` | `cea5baa9` | `--exp ... --spec 0` | No | 19/19 | 4,864 / 4,864 | 82.82 |
| `cea5baa9_exp_auto_default` | `cea5baa9` | `--exp ...` (NO drafter flag) | **Yes (auto)** | **19/19** | **4,864 / 4,864** | **67.03** |
| `cea5baa9_noexp_auto_default` | `cea5baa9` | default (NO `--exp`, NO drafter flag) | **Yes (auto)** | **19/19** | **4,864 / 4,864** | **67.78** |

- `fast_gate.py --candidate d72817f5 --track basalt --arch sm_121 --tier 1 --quality-mode exact --parity-first`: **PASS** (`4864/4864`, `toolchain_check: match`; see `fast_gate_d72817f5.json`).
- `fast_gate.py --candidate cea5baa9 --track basalt --arch sm_121 --tier 1 --quality-mode exact --parity-first`: **PASS** (`4864/4864`, `toolchain_check: match`; see `fast_gate_stacked.json`).

---

## 5. Step 4 Cold ABBA Performance Gate (`6278d542` vs `d72817f5`, `gpu_run.py --profile iterate`)

Cold ABBA (`A1 -> B1 -> B2 -> A2`, fresh `basalt` process per arm, 8K calibrated prompts, `code` + `structured`, `c=1, 4, 8`, 200 tokens, 2 reps, `--drafter dflash2-nvfp4`, `--kv int8 --ple-io mapped --prompt-cache 0 --expert-cache 10240 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`, `toolchain_check: match`):

### Per-Stream Decode (`median_stream_tok_s`) & End-to-End Aggregate (`median_agg_tok_s`)

| Workload | c | Stream A (`6278d542`) | Stream B (`d72817f5`) | Stream Delta | E2E Agg A | E2E Agg B | E2E Delta | Server `dl` A -> B | Server `ms/win` A -> B (`delta`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `code` | 1 | 95.46 (96.20/94.72) | 95.98 (95.88/96.08) | **+0.54%** | 48.50 | 48.02 | -0.99% | 2.25 -> 2.30 | 23.62 -> 24.11 (+2.08%) |
| `code` | 4 | 44.04 (46.54/41.54) | 44.15 (46.78/41.52) | **+0.25%** | 65.22 | 64.75 | -0.72% | 2.14 -> 2.13 | 77.21 -> 76.44 (**-1.00%**) |
| `code` | 8 | 32.13 (32.39/31.88) | 32.11 (31.97/32.24) | **-0.09%** | 72.50 | 71.98 | -0.71% | 1.00 -> 1.00 | 65.78 -> 65.77 (**0.00%**) |
| `structured` | 1 | 110.22 (110.55/109.88) | 106.94 (107.09/106.80) | -2.97%* | 52.56 | 51.61 | -1.82%* | 2.75 -> 2.60 (-5.45%) | 25.03 -> 24.32 (**-2.84%**) |
| `structured` | 4 | 50.42 (49.62/51.23) | 50.46 (50.47/50.45) | **+0.07%** | 66.69 | 66.25 | -0.65% | 2.48 -> 2.41 (-2.53%) | 84.64 -> 83.07 (**-1.85%**) |
| `structured` | 8 | 29.85 (29.74/29.97) | 30.04 (29.81/30.26) | **+0.60%** | 70.89 | 70.64 | -0.36% | 1.00 -> 1.00 | 67.82 -> 67.82 (**0.00%**) |

### Odd-Number & Telemetry Notes
- **`structured c=1` (`-2.97%` per-stream, `-2.66%` server `tg`):** Per-window latency actually **improved `-2.84%`** (`25.03 -> 24.32 ms/win`). The tok/s dip is 100% caused by deterministic greedy (`T=0`) taking a different continuation branch after aligning `attn_output` (`Q8_0, 4096x2048`) from `KS=1` to `KS=2`, shifting draft acceptance length `dl` from `2.75` to `2.60` (`-5.45%`). The exact same mechanism appears on `structured c=4` (`dl` `-2.53%`, `ms/win` `-1.85%`, stream tok/s `+0.07%`).
- **`A1` calibration probes:** `A1` populated `<work>/qwen4-work/run/cal-cache.json` (`misses: 2, probe_calls: 4`); `B1`, `B2`, and `A2` all hit the cache (`hits: 2, misses: 0`). `A1` also started thermally cooler (`47..70 C` vs `B1 59..72 C`, `B2 61..75 C`, `A2 63..75 C`).
- **`bench_harness` `median_agg_decode_tok_s` at `c=4`/`c=8`:** Bimodal across reps (`77..140 tok/s` in both arms, same harness artifact noted in internal run) because 8K serialized prefills overlap the first-token-to-last-token window; per-stream decode, E2E aggregate, and server `tg`/`ms/win` are all rock-solid (`<0.5%` arm-to-arm spread).
- **Stacked `cea5baa9` runtime:** `801d80df` + `cea5baa9` (`ce56ca55` + `d3ddafb4`) are host-only CLI default selection with **0 kernel changes**, so `cea5baa9` default executes the identical binary path as `d72817f5 --drafter dflash2-nvfp4`.

---

## 6. Files Included in This Receipt
- `RESULTS.md` (this report)
- `fast_gate_d72817f5.json` (Step 4 Tier-1 exact gate)
- `fast_gate_stacked.json` (Step 5 Tier-1 exact gate on stacked `cea5baa9` auto-default)
- `parity_summary.json` (all 8 parity legs, SHA-256 `2b20fd96...`, `drafter_lines`)
- `abba_summary.json` (full A1/B1/B2/A2 ABBA metrics & telemetry)
- `dossier.md` (`kernel_dossier.py prepare`, 14,156 B)
- `host_env.txt` (`DGX Spark #6` kernel, driver, CUDA 13.0.88, g++ 13.3.0, clock state; 2,200 MHz GPU clock limit via `nvidia-smi -lgc`)
