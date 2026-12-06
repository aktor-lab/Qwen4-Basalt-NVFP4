# Internal run — GB10 `sm_121a` Evaluation: RC1 Main `9c51e137` Cherry-Picks (`bc37bcf3` vs `4e74c440`)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal Collaborators & Co-Authors:** Lasse (`Maxrio9`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
**Date:** 2026-12-04 / 2026-12-05
**Host / GPU:** NVIDIA GB10 DGX Spark (`121 GiB` unified LPDDR5x, `sm_121a`, 48 SMs, CUDA `13.0.88`)
**Model:** `Qwen4-35B-A3B-NVFP4.basalt` (`45.36 GB`) + `RadixArk--Qwen4-35B-A3B-Dflash2`
**Candidate:** `private lab engine` branch `rebase/qwen4-rc1-main-9c51e137-fixes` @ `bc37bcf38ce8a475da4291585d6e05addabc9920`
**Parent / Control:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`
**Candidate CAS SHA-256 (`sm_121a`):** `aa2b3f4757bd98f5b938900cb3fb982568933753cf6c71fe2d9fecf9222fd325`
**Baseline CAS SHA-256 (`sm_121a`):** `8b3b98d061d3877885a8f3a81e4912bdaa20b820762ae2cb7a8ffa37fd6b9e4a`

## Verdict: `CONDITIONAL` (Hold for GB10 default — NOT ready to stack as-is)

- **Not a breakthrough and not ready to stack onto the GB10 speed champion as a single branch.**
- `#849` (`bc37bcf3`) genuinely fixes the GDN `mid_chain` vs `dense_tc` output-projection reduction-order mismatch on 48-SM GB10 (`conv together` 4/4 rotations fixed; `batch_identity.py` `c=4,8` improved from `12/24 -> 15/24` in `spec 0` and `6/24 -> 12/24` in `DFlash2`, with all 7 non-slot-0 `conv`/`struct` `together` streams now bit-exact to 1-slot `spec 0` ref).
- **However, internal run is NOT closed and `fast_gate.py --quality-mode exact --parity-first` FAILS** because two independent divergences remain:
  1. **RC1 `4e74c440` slot-0 `solo_leave()` stale `ple_prev[0..1]` leak** (internal run `54714cdb` / internal run, absent from `bc37bcf3`): fails all `3/3` `alone in slot 0` runs (while `9/9` `alone in slots 1–3` are bit-exact!) and slot-0 `together` streams (`c4:together:0`, `c8:together:0`).
  2. **Remaining multi-slot `prose` token-0 divergence:** `prose together` still diverges at token 0 (`[2, 561, ...]` vs `[332, 760, ...]`) across all 4 rotations in `--slots` and at `c=4, 8` (`c4:together:2`, `c8:together:2,5`) in `spec 0`, `DFlash2`, and stock flags (no `--exp`), proving a second solo (`n=1`) vs multi-slot (`n>=2`) 1-ULP difference on GB10 beyond `mid_chain` out-proj.
- **Measured GB10 speed cost of `#849`:** Splitting `ma.out = false` out of persistent `mid_chain` into a separate non-PDL `dense_tc` launch across all 30 GDN layers on 48-SM GB10 regresses **Plain `c=1` decode by `-2.89%`** (`68.50 -> 66.52 tok/s`, `+0.434 ms/tok`, `+14.5 us/GDN layer`, brackets cleanly separated) and **DFlash2 `c=1` decode by `-1.93%`** (`138.58 -> 135.90 tok/s`, E2E `-1.33%`), while `c=4` and `c=8` E2E remain neutral (`-0.47%..+0.21%`).
- **Actionable split:** Cherry-pick `#1333` (`a7652f32`, 2D strided `QsaKvGroup` copy — `prompt_split_state_test` PASS) and `#1328` (`862f7bb8`, steady low-RAM admission fix) cleanly with zero decode cost. Hold `#849` until combined with the slot-0 `ple_prev` fix (`54714cdb` / internal run), a fix for the remaining `prose@0` multi-slot 1-ULP diff, and `mid_chain_out_exact` parameterized by `(ZV, N)` (or opt-in behind `--deterministic-parity` on 48-SM GB10).

---

## 1. Independent Diff Audit Gate (`4e74c440..bc37bcf3`, 4 commits, 23 files)

1. **`bc37bcf3` (`#849` — GDN solo/batch output-projection parity):**
   - Exposes `DenseTcLayout dense_tc_layout(...)` in `dense_tc.cu`, `mid_chain_out_exact(type_o, wo)` in `mid_chain.cu`, and `int out` (`4 B`) in `__grid_constant__ struct MP`.
   - In `record_layer.cpp`, sets `ma.out = mid_chain_out_exact(ma.type_o, ma.wo)`; when `false`, `mid_chain` exits after `rec.yq` and runs `dense_proj(4, ...)` (`dense_tc`) under `PdlScope po(false)`.
   - **Audit finding #1 (shape hardcoding):** `mid_chain_out_exact` is defined only under `#ifndef MID_VARIANT` using `O_NIN=6144, O_NOUT=2560` rather than A3B's `(4096, 2048)`. On 48-SM GB10 (`plan_sms()=48 < 128 < 160`), both shapes resolve identically to `false` (correct on GB10), but on `128..159 SM` cards or `>=160 SM` cards with `Q8_0` A3B `ssm_out`, passing `(ZV, N)` explicitly would avoid layout mismatch.
   - **Audit finding #2 (`tools/greedy_identity.py --slots`):** Hardcodes `BASE_SLOTS = ["--batch", "4", ...]`, which RC1 `qwen4exp` rejects (exit 2: requires `--max-running 4`, unlike `tools/batch_identity.py`'s `slot_flag()`).
2. **`a7652f32` (`#1333` — 2D strided `QsaKvGroup` copy):** Adds `StagedCopy::copy_2d` and `DeviceCopy2D` across `staged_copy.cpp`, `layer.cpp`, `session.cpp`, `prompt_split.cpp`. Properly guards `rows==0 || width==0`, `per==0`, and `page_mul > 1 && kv_group != nullptr`.
3. **`28fe5118` (GPU test updates):** Updates `dec_gdn_parity.cpp` (`kVerifySegMaxT`), `native_grouped_parity.cpp` (`kVerifyDmMaxT` in `--glue`), and `prefill_fp4_test.cpp` (`g.n_embd`, `g.ff`).
4. **`862f7bb8` (`#1328` — steady low-RAM admission):** Adds host-only `Runtime::ram_low_steady` in `request_restore.cpp`/`state.hpp`; zero CUDA changes.

---

## 2. Tier-0 `sm_121a` `ptxas` Gate & CTest (`tier0_diff.json`, `ctest.log`)

Built on Grace cores 12–19 (`taskset -c 12-19`, `basalt_build.sh --arch sm_121`, CUDA `13.0.88`, `-DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON`).

| Metric | Baseline `4e74c440` | Candidate `bc37bcf3` | Limit / Delta | Status |
|---|---:|---:|---|---|
| CUDA units / functions | `114` / `4,058` | `114` / `4,058` | `0` added / `0` removed | **PASS** |
| Max static SMEM | `48,128 B` | `48,128 B` | `<= 101,376 B` (99 KiB) | **PASS** |
| Total stack frame | `20,472 B` | `20,472 B` | `0 B` new/increased | **PASS** |
| Total spill stores / loads | `37,036 B` / `83,128 B` | `37,036 B` / `83,128 B` | `0 B` new/increased | **PASS** |
| `mid_chain` & `dense_tc` kernels | `102` kernels | `102` kernels | `0/102` regs/SMEM changed | **PASS** |

### CTest (`-R 'mid_chain_parity|prompt_split_state_test|dec_gdn_parity|native_grouped_parity'`)

| Test | Status | Wall Time | Notes |
|---|---|---:|---|
| `prompt_split_state_test` | **PASS** | `12.24 s` | Validates `#1333` 2D strided `QsaKvGroup` (fp16, int8, q4, K8V4, K8V5, 1D fallback) |
| `dec_gdn_parity` | **PASS** | `3.92 s` | Validates `28fe5118` `kVerifySegMaxT` update |
| `native_grouped_parity_glue` | **PASS** | `137.05 s` | Validates `28fe5118` `kVerifyDmMaxT` update |
| `mid_chain_parity` | **PASS** | `50.00 s` | Validates `#849` `mid_chain_out_exact` + `ma.out=false` fallback on 48-SM GB10 |
| `native_grouped_parity` (non-glue) | Pre-existing RC1 fail | `5.17 s` | Pre-existing `4e74c440` test harness bug (`t=1` -> `cap=4` vs `base=7`, `plan: 7 entries > cap 4`) after 144 bitwise-equal format checks; untouched by `bc37bcf3` |

---

## 3. Parity Gate (`greedy_identity.py --slots` + `fast_gate.py --quality-mode exact --parity-first`)

All runs executed under `memguard.sh` (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard, `0` kills) via `the internal benchmark runner`.

### 3a. `greedy_identity.py --slots` (300 tokens/prompt, 900 solo tokens, 24 batch runs = 7,200 batch tokens; wrapper swapped `--batch` -> `--max-running` for RC1 `qwen4exp`)

| Build & Mode | Differing Batch Runs | Breakdown |
|---|---|---|
| Base `4e74c440` (`spec 0`, GB10 flags) | **10 / 24 FAIL** | `conv@0` (tok 0), `prose@0` (tok 7), `conv together` 4/4 (tok 46/118), `prose together` 4/4 (tok 0) |
| Cand `bc37bcf3` (`spec 0`, GB10 flags) | **11 / 24 FAIL** | `conv together` **0/4 FIXED**; `alone slots 1–3` **9/9 PASS**; `alone slot 0` 3/3 (`conv` tok 14, `struct` tok 1, `prose` tok 9); `struct together` 4/4 (tok 1); `prose together` 4/4 (tok 0) |
| Cand `bc37bcf3` (`DFlash2 spec 8`, GB10 flags) | **11 / 24 FAIL** | `conv together` **0/4 FIXED**; `alone slots 1–3` **9/9 PASS**; `alone slot 0` 3/3 (`conv` tok 0, `struct` tok 1, `prose` tok 0); `struct together` 4/4 (tok 1); `prose together` 4/4 (tok 0) |
| Cand `bc37bcf3` (`spec 0`, stock flags, no `--exp`) | **11 / 24 FAIL** | Identical diffs to GB10 flags (proves `--exp` flags are not the cause) |

### 3b. `fast_gate.py --quality-mode exact --parity-first` (`batch_identity.py --slots 4,8 --tokens 128 --short-read 0`)

- **Overall `fast_gate.py` status:** **`FAIL`** (`failed_stage: stage2_parity`).
- **`spec 0` (Plain):**
  - Base `4e74c440` in-binary vs 1-slot ref: `12 / 24` streams (`1,620 / 3,072` tokens).
  - Cand `bc37bcf3` in-binary vs 1-slot ref: **`15 / 24` streams (`1,981 / 3,072` tokens)** — fixed `c4:together:3(conv)`, `c8:together:3(conv)`, `c8:together:6(conv)`; remaining diffs are slot-0 (`c4:alone:3`, `c4:together:0`, `c8:alone:3,5,6`, `c8:together:0`) and `prose together` at token 0 (`c4:together:2`, `c8:together:2,5`).
  - Cross-binary (`bc37bcf3` vs `4e74c440`) non-slot-0 `together` streams: **10 / 10 bit-exact** (`c4` slots 1–3, `c8` slots 1–7); only slot 0 (`c4:together:0`, `c8:together:0`) differs.
- **`spec 8` (DFlash2):**
  - Base `4e74c440` in-binary vs base 1-slot ref: `6 / 24` streams (`931 / 3,072` tokens).
  - Cand `bc37bcf3` in-binary vs cand `spec 0` 1-slot ref: **`12 / 24` streams (`1,581 / 2,958` tokens)** — fixed all 7 non-slot-0 `conv`/`struct` `together` streams (`c4:1,3`, `c8:1,3,4,6,7`), while `cand_df2_ref_vs_spec0_ref` differs on `prose` at token 9 and slot-0 + `prose together@0` diffs remain.
  - Cross-binary (`bc37bcf3` vs `4e74c440`) non-slot-0 `together` streams: **10 / 10 bit-exact**.

---

## 4. Cold 8K ABBA Decode + Concurrency (`abba/`, `abba_summary.json`)

- **Protocol:** Cold bracketed `A1 -> B1 -> B2 -> A2` (`A = 4e74c440`, `B = bc37bcf3`), fresh `serve.server` per arm, zero competing CPU builds, under `memguard.sh` (`2.5/4s/1.0`, `0` kills across all 8 arms).
- **Sweep:** `bench/speed_receipt.py --profile iterate`, calibrated 8K prompts (`code`: `8,225` tok; `structured`: `8,236` tok), `c = 1, 4, 8`, `reps = 2`, `max_tokens = 200`, `temperature = 0.0`, skip prefill.
- **Flags:** `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-running 8 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`, plus `--spec 8 --dflash2 ...` (DFlash2) or `--spec 0` (Plain).
- **Metric rule:** Judged on per-stream decode (`median_stream_tok_s`) and E2E aggregate (`median_agg_tok_s`), never bimodal `median_agg_decode_tok_s`. All 48 cells across all 8 arms finished `rc = 0`, `valid = true`.

### Aggregate Means Across Workloads (`code` + `structured`)

| Mode | c | Per-Stream Decode `A1 / B1 / B2 / A2` (tok/s) | Base -> Cand | Δ | Sep | E2E Agg `A1 / B1 / B2 / A2` (tok/s) | Base -> Cand | Δ |
|---|---:|---|---:|---:|:---:|---|---:|---:|
| **DFlash2** | **1** | `138.72 / 136.01 / 135.80 / 138.44` | `138.58 -> 135.90` | **-1.93%** | **yes** | `57.46 / 55.98 / 56.49 / 56.53` | `56.99 -> 56.23` | **-1.33%** |
| DFlash2 | 4 | `58.53 / 54.30 / 52.06 / 59.03` | `58.78 -> 53.18` | -9.53%* | yes | `68.78 / 67.71 / 68.35 / 67.92` | `68.35 -> 68.03` | **-0.47%** |
| DFlash2 | 8 | `29.08 / 29.08 / 29.21 / 28.88` | `28.98 -> 29.14` | +0.57% | yes | `69.37 / 68.76 / 69.65 / 68.75` | `69.06 -> 69.20` | +0.21% |
| **Plain** | **1** | `68.48 / 66.52 / 66.53 / 68.52` | `68.50 -> 66.52` | **-2.89%** | **yes** | `40.30 / 39.54 / 39.57 / 40.19` | `40.25 -> 39.56` | **-1.71%** |
| Plain | 4 | `35.63 / 36.03 / 35.59 / 36.08` | `35.85 -> 35.81` | -0.13% | no | `60.02 / 60.11 / 59.84 / 60.04` | `60.03 -> 59.97` | -0.10% |
| Plain | 8 | `27.75 / 27.87 / 27.88 / 27.70` | `27.72 -> 27.87` | +0.53% | yes | `69.03 / 68.74 / 68.89 / 68.49` | `68.76 -> 68.82` | +0.08% |

*\*DFlash2 `c=4` note:* Per-stream decode dropped on `code` (`58.01 -> 50.09 tok/s`) because `median_ttft_s` shifted from `8.17 s` (all 4 prefills finishing before decode overlap) to `7.15 s` (earlier decode overlapping remaining prefills); total E2E aggregate was essentially flat (`-0.47%`) and total 8K draft acceptance was unchanged (`62.5%` on B1/B2 vs `62.3%–64.6%` on A1/A2).

### Per-Workload Breakdown (`code` / `structured`)

| Mode | c | Workload | Stream `A1 / B1 / B2 / A2` (tok/s) | E2E Agg `A1 / B1 / B2 / A2` (tok/s) | TTFT `A / B` (s) |
|---|---:|---|---|---|---|
| DFlash2 | 1 | `code` | `131.20 / 132.36 / 132.42 / 130.90` | `56.09 / 54.62 / 55.14 / 54.65` | `2.09 / 2.13` |
| DFlash2 | 1 | `structured` | `146.24 / 139.65 / 139.17 / 145.98` | `58.83 / 57.34 / 57.83 / 58.40` | `2.05 / 2.05` |
| DFlash2 | 4 | `code` | `57.80 / 49.85 / 50.33 / 58.22` | `68.39 / 66.90 / 67.64 / 67.06` | `8.17 / 7.15` |
| DFlash2 | 4 | `structured` | `59.25 / 58.74 / 53.78 / 59.83` | `69.16 / 68.51 / 69.05 / 68.77` | `8.18 / 7.91` |
| DFlash2 | 8 | `code` | `30.10 / 29.92 / 30.00 / 29.50` | `70.19 / 69.44 / 70.23 / 69.20` | `16.27 / 16.25` |
| DFlash2 | 8 | `structured` | `28.05 / 28.24 / 28.41 / 28.26` | `68.54 / 68.08 / 69.06 / 68.30` | `16.30 / 16.30` |
| Plain | 1 | `code` | `68.55 / 66.52 / 66.63 / 68.57` | `40.01 / 39.24 / 39.26 / 39.88` | `2.11 / 2.11` |
| Plain | 1 | `structured` | `68.41 / 66.51 / 66.42 / 68.47` | `40.59 / 39.84 / 39.88 / 40.50` | `2.03 / 2.03` |
| Plain | 4 | `code` | `32.58 / 33.19 / 32.76 / 33.51` | `59.32 / 59.54 / 59.33 / 59.73` | `7.07 / 7.08` |
| Plain | 4 | `structured` | `38.67 / 38.86 / 38.41 / 38.65` | `60.72 / 60.67 / 60.34 / 60.35` | `8.07 / 8.07` |
| Plain | 8 | `code` | `28.13 / 27.85 / 28.03 / 27.96` | `69.32 / 68.70 / 69.03 / 68.77` | `16.07 / 16.11` |
| Plain | 8 | `structured` | `27.37 / 27.88 / 27.72 / 27.43` | `68.74 / 68.78 / 68.75 / 68.21` | `16.10 / 16.11` |

### Memory & Guardrails
- **DFlash2 arms:** Peak RSS `36.68–39.74 GiB` (`base`) vs `37.37–38.02 GiB` (`cand`); Min `MemAvailable` `67.60–67.68 GiB`; `0` memguard kills.
- **Plain arms:** Peak RSS `34.49–35.55 GiB` (`base`) vs `36.10–39.24 GiB` (`cand`); Min `MemAvailable` `69.01–69.03 GiB`; `0` memguard kills.
