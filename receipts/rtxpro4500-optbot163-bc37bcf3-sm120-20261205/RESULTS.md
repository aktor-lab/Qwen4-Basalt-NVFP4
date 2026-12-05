# RTX PRO 4500 Blackwell 32 GB (`RTX PRO 4500 box`, `sm_120a`, 82 SMs): Optbot #163 RC1 main `9c51e137` cherry-picks `bc37bcf3` vs RC1 `4e74c440` (Item #258)

**Equal collaborators & co-authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `HOLD` on sm_120a.** #849 improves solo-vs-batch parity on this < 160-SM card, but parity is still not exact and speed regresses.

- **Parity improves but is not exact.** `greedy_identity.py --slots` batch runs that differ from solo drop from **9/24 → 5/24**, both spec 0 and DFlash2.
  - #849 fixes `conv together` in all 4 rotations.
  - Still differing: `conv` alone in slot 0 (already broken on the parent; the RC1 slot-0 `ple_prev` leak), and `prose together` at token 0 in all 4 rotations.
- **B vs A is not exact.** **2,008 / 3,072** tokens match in both spec 0 and DFlash2.
  - This is the intended numeric change: #849 moves the GDN out-projection from `mid_chain` to `dense_tc`, and that applies to solo requests too.
  - `fast_gate` tier 1 and tier 2 both **FAIL** at `stage2_parity`.
- **Speed (cold A1→B1→B2→A2, 8K iterate, `--deterministic-parity`):**
  - DFlash2 c=1 and c=8 are neutral (agg +0.39 % / −0.28 %).
  - DFlash2 c=4 agg is **−2.46 %**, with per-stream −5.56 % separated. DFlash2 c=2 agg is **−3.72 %**, separated.
  - Plain c=4 is **−4.66 %** and plain c=8 **−4.17 %** agg, both separated. Plain c=1 is neutral.
- **Tier-0 is clean.** Kernel-by-kernel, all 4,047 records are identical: 0 added, 0 removed, 0 changed, 0 new or increased spill/stack. Max static SMEM is 48,128 B ≤ 101,376 B.
- **CTest:** the candidate passes 4/5. The non-glue `native_grouped_parity` fails on **both** arms with the same "plan: 7 entries > cap 4" error, so that t=1 harness bug was already on `4e74c440`.
- **Recommendation:** same as the GB10 sibling (Item #182, `qwen4-nvfp4-recipes@55b5327`). Take #1333 + #1328 + 28fe5118. Hold #849 until three things are in place:
  1. the slot-0 fix;
  2. a root cause for the `prose@0` multi-slot divergence;
  3. a plan that removes the c=4/c=8 cost on sm_120a, for example making it opt-in behind `--deterministic-parity`.

  Kernel and root-cause work is routed to Gemini 4 Neon. This receipt makes zero kernel edits.

## Setup

| | |
|---|---|
| Card / lane | `RTX PRO 4500 box`, RTX PRO 4500 Blackwell 32 GB, 82 SMs, `sm_120a`, `basalt-sm120`, Item #258, lease epoch 24 |
| Candidate (B) | `Maxrio9/basalt-lab` `rebase/qwen4-rc1-main-9c51e137-fixes` @ `bc37bcf38ce8a475da4291585d6e05addabc9920`. The 4 cherry-picks are 862f7bb8 #1328, 28fe5118 tests, a7652f32 #1333 and bc37bcf3 #849. |
| Parent (A) | RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` |
| Binaries | A CAS `12cf30bea8f5475a274620b7566246800ee7779d9973583aef331beae38a2b1a`, B CAS `442f14f59fb6a41223865f48a5b2dbe3060fec29d7f8da810a0a2446dec30b22` |
| Toolchain | Both arms were rebuilt here with the same script (`harness/build-f4d78c.sh`): overlay CUDA 13.4.92 `nvcc` + `g++-15` 15.3.0, `BASALT_MODELS=qwen4exp`, `BUILD_TESTING=ON`, CCD1 `taskset 6-11,18-23`, `-j6`. The existing CAS parent `72cc3331` was not reused because its CAS manifest has no toolchain block (it was a RTX PRO 6000 box Docker build). |
| Common `--exp` | `a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40` (the sm_120 harness of Items #245/#256) |
| Server | `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --max-running 8 --prompt-cache 0 --answer-room 0 --suffix-draft 0 --deterministic-parity`, plus `--spec 8 --dflash2 <dir>` or `--spec 0`. A fresh server per leg, launched from that arm's own source tree. |
| Guard | `gpu_run.py run` → `desktop-gpu`. Job 1 `item258-optbot163-sm120` (CTest + `--slots`, 1,141 s). Job 2 `item258-optbot163-sm120-r2` (parity + ABBA, 841 s). Peak VRAM 24.9 GiB. All 16 legs rc=0 and valid. |
| Prefill | Not benchmarked (owner priority) |

The job-1 parity and ABBA phases did not run because `wait_gpu_idle` counted the desktop Brave and Orca `--type=gpu-process` clients as compute apps. Job 2 ignores only those Chromium/Electron GPU-process clients (`harness/gpu_idle.py`) and reran parity + ABBA from scratch.

## Tier-0 (`tier0/`)

| Metric | `4e74c440` | `bc37bcf3` | Status |
|---|---:|---:|---|
| Kernel records (normalised) | 4,047 | 4,047 | 0 added / 0 removed / 0 changed |
| Max static SMEM | 48,128 B | 48,128 B | ≤ 101,376 B PASS |
| Σ stack | 20,816 B | 20,816 B | 0 new/increased |
| Σ spill stores / loads | 9,236 / 10,436 B | 9,236 / 10,436 B | 0 new/increased |

The absolute `compile_stage.py check-ptxas` gate fails on **both** arms: 8,191 kernels, all of them non-zero stack frames that were already in `4e74c440`. That is why `basalt_build.sh` returned rc=1 and the binaries were staged manually. The kernel-by-kernel diff is in `tier0/ptxas_kernel_diff.json.gz`.

## CTest (`ctest/`, `-R 'mid_chain_parity|prompt_split_state_test|dec_gdn_parity|native_grouped_parity'`)

| Test | `4e74c440` | `bc37bcf3` |
|---|---|---|
| `prompt_split_state_test` | PASS | PASS (#1333 2D copy) |
| `dec_gdn_parity` | FAIL (`dec_gdn_rec: invalid arguments`; stale RC1 test) | PASS (28fe5118) |
| `native_grouped_parity` | FAIL (`Q8_0/IQ4_XS plan: 7 entries > cap 4`) | **FAIL, same error; already on the parent** |
| `native_grouped_parity_glue` | FAIL (`CUDA error in memset`; stale RC1 test) | PASS (28fe5118) |
| `mid_chain_parity` | PASS | PASS (#849) |

## Solo vs batch: `greedy_identity.py --slots` (`slots/`)

- **Workload:** 300 tokens per prompt (conv, struct, prose). Solo, then alone in each of 4 slots, then all together across 4 rotations, for 24 batch runs.
- **Flags:** card flags, without `--deterministic-parity`.
- **Shim:** `BASE_SLOTS` `--batch 4` → `--max-running 4`, because RC1 qwen4exp rejects `--batch`.

| Arm / mode | Differing | Breakdown |
|---|---:|---|
| A `4e74c440` spec 0 | **9 / 24** | conv alone@0 (tok 0); conv together 4/4 (tok 42/19/19/19); prose together 4/4 (tok 0) |
| A `4e74c440` DFlash2 | **9 / 24** | identical to spec 0 |
| B `bc37bcf3` spec 0 | **5 / 24** | conv alone@0 (tok 0); prose together 4/4 (tok 0). **conv together fixed 4/4** |
| B `bc37bcf3` DFlash2 | **5 / 24** | identical to spec 0 |

## B vs A exact token-ID parity (`parity/`, `--deterministic-parity`, Item #245 drivers)

| Mode | c=1 | c=2 | c=4 | c=8 | Total |
|---|---:|---:|---:|---:|---:|
| spec 0 | 570/1280 | 138/256 | 394/512 | 906/1024 | **2008/3072** |
| spec 8 DFlash2 | 570/1280 | 138/256 | 394/512 | 906/1024 | **2008/3072** |

- **c=1:** conv diverges at token 0 (A `2` vs B `4350`) and prose at token 54. struct is bit-exact.
- **c=2/4/8:** only slot 0 (the 8K fixture) diverges, at token 4. Slots 1–7 are bit-exact across the two binaries, matching GB10.
- **Within each arm:** spec 8 equals spec 0, and the zero-slot repeat check passes.

## Bench: cold A1 → B1 → B2 → A2, 8K iterate (`abba_s8/`, `abba_s0/`)

- **Profile:** `speed_receipt.py --profile iterate --contexts 8192 --calibrate-prompts`, code + structured, c=1,2,4,8, 2 reps, 200 tokens, T=0.
- **Agg** is E2E `median_agg_tok_s`; **stream** is `median_stream_tok_s`.
- `*` marks a separated result (both B legs fall outside both A legs).

### DFlash2 `--spec 8`

| c | A agg (A1, A2) | B agg (B1, B2) | Δ agg | A stream | B stream | Δ stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 118.17 (117.15, 119.20) | 118.64 (120.60, 116.68) | **+0.39 %** | 266.14 | 271.00 | +1.83 % |
| 2 | 139.05 (137.67, 140.44) | 133.88 (134.77, 132.99) | −3.72 %\* | 142.58 | 146.18 | +2.52 % |
| 4 | 153.81 (156.14, 151.49) | 150.02 (151.71, 148.34) | **−2.46 %** | 117.66 | 111.12 | −5.56 %\* |
| 8 | 167.68 (170.56, 164.81) | 167.22 (169.16, 165.28) | **−0.28 %** | 81.57 | 81.19 | −0.47 % |

### Plain `--spec 0`

| c | A agg (A1, A2) | B agg (B1, B2) | Δ agg | A stream | B stream | Δ stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 101.39 (104.13, 98.65) | 101.66 (100.99, 102.33) | **+0.27 %** | 190.65 | 189.78 | −0.46 % |
| 2 | 130.15 (134.73, 125.58) | 129.37 (130.31, 128.44) | −0.60 % | 118.31 | 116.06 | −1.90 % |
| 4 | 156.53 (159.77, 153.30) | 149.24 (148.31, 150.18) | **−4.66 %\*** | 108.09 | 102.67 | −5.01 %\* |
| 8 | 176.41 (178.21, 174.60) | 169.04 (168.14, 169.96) | **−4.17 %\*** | 83.59 | 80.16 | −4.11 %\* |

- **A drift (agg):** DFlash2 ≤ 3.4 %. Plain ≤ 7.0 %; plain c=1 drifts 5.4 %, so plain c=1 is not resolvable at ±1 %.
- **Peak VRAM:** 24.6 GiB (A) and 24.4 GiB (B) for DFlash2; 23.5 GiB for Plain.

### Reading

On the 82-SM PRO 4500, #849's separate non-PDL `dense_tc` out-projection costs nothing measurable at c=1 here. GB10 measured −2.89 % plain and −1.93 % DFlash2 at c=1, but at this A drift a cost of that size might not resolve. The cost shows up at c=4 (DFlash2 per-stream −5.6 %, plain agg −4.7 %) and at plain c=8 (−4.2 %), all separated.

Against the gate for an exact-class item (exact parity, and no c=1 or c=8 regression > 1 %), exact parity fails and plain c=8 is −4.17 %. Solo/batch parity does improve (9 → 5 / 24), so the verdict is **HOLD**, not REJECT.

## Files

- `slots/`: the four `--slots` logs.
- `parity/`: `parity_summary.json`, `B_bc37bcf3_spec{0,8}_parity.json` and per-session token IDs.
- `abba_s8/`, `abba_s0/`: per-leg `receipt_i8k.json`, `launch.json`, `board.csv`, `engine.sha256`, `sanity.json` and `resident.json`.
- Gate and summary files: `abba_s{8,0}_summary.json`, `perf_for_gate*.json`, `fast_gate_tier{1,2}.json` and `cal_cache.json`.
- `ctest/`: logs for both arms.
- `tier0/`: ptxas logs (gz), per-arm absolute gate JSON (gz) and `ptxas_kernel_diff.json.gz`.
- `harness/`: build, eval, parity, arm runner, aggregate, ptxas diff, GPU-idle filter, `--slots` shim and the `gpu_run` remote scripts.
