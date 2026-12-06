# GB10 (DGX Spark, `sm_121a`): RC1 Slot-0 Deferred-Commit Drain Fix (`d77c9e3c4a` vs `4e74c440`)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: KEEP (P0 correctness fix verified live on GB10 `sm_121a`; perf-neutral / zero serving regression).**

## Summary

- **Branch / commit:** `private lab engine` `fix/qwen4-rc1-slot0-admission-parity` (`d77c9e3c4ada6f3f6efa464d5132da921ee582e6`) vs RC1 baseline `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`.
- **Diff audit (host-only C++):** 7 files changed (+89 / -10 lines), **0 `.cu` files touched** (`CMakeLists.txt`, `src/models/qwen4exp/serve/qfn_engine.hpp`, `qfn_session.cpp`, `qfn_slot_reset.hpp`, `qfn_slots.cpp`, `qfn_solo.cpp`, `tests/models/qwen4exp/slot_reset_test.cpp`). `QfnEngine::zero_slot` now unconditionally drains `commit_settle + ver.wait_commit + mtp.idle` before `clear_slot` and refreshes `solo_bound_`'s PLE token window.
- **Tier-0 ptxas & CAS (`sm_121a`):**
  - Baseline `4e74c440` binary SHA-256: `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d` (pre-staged `sm_121a` CAS reused without rebuild).
  - Candidate `d77c9e3c` binary SHA-256: `1933990bf2597246ef5b17daf10ea19c520d20850950e6ba147ac1d56ee231ac` (built via `basalt_build.sh` on GB10 `sm_121a`).
  - `ptxas` resource delta vs `4e74c440`: **0 B** max static SMEM delta (`48,128 B` vs `101,376 B` ceiling), **0 B** new stack (`20,472 B`), **0 B** new spill stores (`37,036 B`), **0 B** new spill loads (`83,128 B`).
- **CTest:** **5/5 PASS (100%)** — `qwen4_slot_reset_test`, `qwen4exp_kv_batch_test`, `qwen4exp_meta_test`, `batch_window_test`, `model_layering` (plus direct execution `qwen4_slot_reset_test=PASS`).

## 1. Exact Greedy Parity & Live Slot-0 Bug Reproduction (`sm_121a`)

All GPU processes ran under `memguard.sh` (`2.5 GiB` soft / `4s` hold / `1.0 GiB` hard, 0 kills) with `--kv int8 --ple-io mapped --prompt-cache 0 --deterministic-parity --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`.

### Live Slot-0 Deferred-Commit Corruption on RC1 `4e74c440` vs Fix `d77c9e3c4a`

On one `--max-running 8 --max-context 8848` server process, submitting a lone solo `BGEN 0` on an 8,192-token prompt (`prefill.ids[:8192]`) leaves a deferred solo commit bound to slot 0. Immediately submitting a `c=8` batch (`BGEN 0..7`, fixture 0 in slot 0) reproduces the exact slot-0 state corruption on `4e74c440` when compared against a clean cold `c=8` run (no prior solo):

| Mode | `4e74c440` after-solo slot 0 vs clean cold `c=8` slot 0 | `d77c9e3c4a` after-solo slot 0 vs clean cold `c=8` slot 0 | `d77c9e3c4a` cold `c=8` vs `4e74c440` cold `c=8` (all 8 slots) |
|---|---|---|---|
| `--spec 0` | **CORRUPTED** (first diff token 4: `21` vs `15`) | **BIT-EXACT (128/128; 1,024/1,024 all 8 slots)** | **BIT-EXACT (1,024/1,024)** |
| `--spec 8 --dflash2` | **CORRUPTED** (first diff token 18: `197` vs `18`, stray token `248044`) | **BIT-EXACT (128/128; 1,024/1,024 all 8 slots)** | **BIT-EXACT (1,024/1,024)** |

### Combined `fast_gate.py --quality-mode exact --parity-first` Verification

Combined exact token stream per mode = `c=1` 5-prompt sequence with zero-slot repeats (`conv, struct, prose, conv, struct`; 1,280 tok) + `solo_8k` (128 tok) + `c=8` after-solo all 8 slots (1,024 tok) + `c=8` reversed all 8 slots (1,024 tok) = **3,456 tokens per mode (6,912 tokens total)**:

- `spec_0` (`d77c9e3c4a` vs clean `4e74c440` reference): **3,456 / 3,456 BIT-EXACT** (zero-slot repeat PASS).
- `spec_8` DFlash2 (`d77c9e3c4a` vs clean `4e74c440` reference): **3,456 / 3,456 BIT-EXACT** (zero-slot repeat PASS).
- Cross-mode `d77c9e3c4a` `spec_8` vs `d77c9e3c4a` `spec_0`: **3,456 / 3,456 BIT-EXACT**.
- `the internal quality gate --quality-mode exact --parity-first`: **Tier 1 PASS**, **Tier 2 PASS** (`gate_pass.json`).

*(Note: A pre-existing GB10 `row 0` vs `row 7` / admission-order batched non-invariance between `c8_forward` slot 0 and `c8_reversed` slot 7 at token 9 is identical across clean cold `4e74c440` and `d77c9e3c4a` and unrelated to the slot-0 deferred-commit bug.)*

## 2. Decode + Concurrency ABBA (`speed_receipt.py --profile iterate`, Skip Prefill)

Cold bracketed ABBA (`A1 = 4e74c440`, `B1 = d77c9e3c`, `B2 = d77c9e3c`, `A2 = 4e74c440`), fresh server process per arm under `memguard.sh`, calibrated 8K prompts (`8,199` code / `8,210` structured, deterministic `--nonce-seed sm121`, `--cal-cache`), `c=1,8`, 2 reps, 200 output tokens, DFlash2 (`--spec 8 --dflash2`, `df2_max_t=40`), `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --vram-elastic --expert-cache 10240`. Long prefill sweeps skipped per task directive.

### Headline ABBA Comparison (`base = mean(A1, A2)`, `cand = mean(B1, B2)`)

| Metric (8K calibrated, DFlash2) | RC1 `4e74c440` (A1 / A2) | Cand `d77c9e3c4a` (B1 / B2) | Delta |
|---|---|---|---|
| `c=1` Aggregate E2E (tok/s) | **51.05** (51.11 / 50.99) | **51.13** (51.12 / 51.15) | **+0.17%** |
| `c=1` Decode / Per-Stream (tok/s) | **107.27** (106.64 / 107.91) | **108.20** (108.13 / 108.26) | **+0.86%** |
| `c=8` Aggregate E2E (tok/s) | **70.50** (70.58 / 70.42) | **70.84** (70.78 / 70.91) | **+0.49%** |
| `c=8` Per-Stream Decode (tok/s) | **30.30** (30.29 / 30.30) | **30.51** (30.47 / 30.56) | **+0.71%** |
| `c=8` Aggregate Decode Span (tok/s)* | 84.50 (79.18 / 89.83) | 100.15 (96.19 / 104.11) | +18.51%* |

*\*At `c=8`, `median_agg_decode_tok_s` is sensitive to staggered 8K prefill overlap in `speed_receipt.py` (as documented in GB10 internal run). Wall-clock `c=8` Aggregate E2E (`+0.49%`) and Per-Stream Decode (`+0.71%`) are the stable concurrency metrics and confirm strict performance neutrality with zero steady-state decode overhead.*

### Per-Arm Cell Breakdown & Memory Telemetry

| Arm | Peak RSS (GiB) | Min MemAvailable (GiB) | `pswpout` Δ | `code` c=1 E2E / Dec | `struct` c=1 E2E / Dec | `code` c=8 E2E / Str | `struct` c=8 E2E / Str | Valid |
|---|---|---|---|---|---|---|---|---|
| `A1_4e74c440` | 46.51 | 69.45 | 0 | 48.98 / 97.56 | 53.23 / 115.71 | 71.24 / 31.23 | 69.91 / 29.35 | 4/4 |
| `B1_d77c9e3c` | 46.46 | 69.50 | 0 | 48.15 / 97.01 | 54.08 / 119.25 | 71.63 / 31.63 | 69.92 / 29.30 | 4/4 |
| `B2_d77c9e3c` | 46.45 | 69.51 | 0 | 48.06 / 97.30 | 54.23 / 119.22 | 71.79 / 31.69 | 70.02 / 29.42 | 4/4 |
| `A2_4e74c440` | 46.48 | 69.48 | 0 | 47.95 / 96.57 | 54.02 / 119.25 | 71.35 / 31.55 | 69.48 / 29.05 | 4/4 |

- 0 memguard kills, 0 swap-out pages (`pswpout` Δ = 0 on all 4 arms), 16/16 cells valid with prompt lengths within 0.085%–0.22% of 8,192 tokens.

## Artifacts

- `tier0_d77c9e3c_sm121.json`: Tier-0 ptxas resource comparison vs `4e74c440`.
- `ctest.log`: CTest output (`5/5` passed including `qwen4_slot_reset_test`).
- `parity/parity_summary.json`, `parity/spec0_parity.json`, `parity/spec8_parity.json`: Exact greedy token-ID parity & live slot-0 bug/fix receipts.
- `fast_gate_tier1.json`, `gate_pass.json`: `the internal quality gate --quality-mode exact --parity-first` Tier-1 & Tier-2 PASS receipts.
- `abba_summary.json`, `abba/<arm>/{receipt.json,mem_stats.json,engine.sha256,launch.json,memguard.log,before/after.meminfo,before/after.vmstat}`: Cold ABBA `speed_receipt.py --profile iterate` receipts.
- `harness/`: Exact scripts used for parity and ABBA runs.
