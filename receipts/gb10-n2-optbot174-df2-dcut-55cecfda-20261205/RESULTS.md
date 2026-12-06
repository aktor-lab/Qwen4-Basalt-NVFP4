# GB10 (DGX Spark #2, sm_121a): D-cut Uniform Adaptive Verify Width (`55cecfda`) vs RC1 `4e74c440` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

## Verdict

- **Commit `55cecfda` with GB10 default `df2_busy_slots=8` + `--exp df2_dcut=1`: KEEP (Tier-2 PASS, `+8.93%` clean win at `c=4`, zero regressions at `c=1/8/16/32`).**
- **Tested card flag combo `--exp df2_max_t=40,df2_busy_slots=0,df2_dcut=1`: CONDITIONAL / DO NOT SET `df2_busy_slots=0` ON GB10** — wins **`+8.47%`** per-stream (`+3.88%` E2E agg) at `c=4`, but disabling `df2_busy_slots=8` removes GB10's `skip_df2_commit` bypass at `c >= 8`, causing **`-3.84%`** at `c=8` (`fast_gate --tier 2` FAIL) and **`-4.31%`** at `c=16`.

Keeping GB10's built-in default `df2_busy_slots=8` alongside `df2_dcut=1` gives the best of both worlds on the exact same commit `55cecfda`:
- **`c=4`:** per-stream decode **`44.33 → 48.28 tok/s` (`+8.93%`; code `+11.44%`, structured `+6.53%`)**, E2E aggregate **`62.77 → 65.02 tok/s` (`+3.58%`)**, brackets cleanly separated (`C1 48.45 / C2 48.12 > A2 43.90 / A3 44.76`).
- **`c=8`:** per-stream decode **`30.38 → 30.63 tok/s` (`+0.82%`)**, brackets cleanly separated (D-cut trims ragged drafts during batch drain when active slots drop below 8); E2E aggregate `70.38 → 70.38 tok/s` (`+0.01%`).
- **`c=16`:** per-stream decode **`19.29 → 19.29 tok/s` (`0.00%`)**, E2E aggregate `75.17 → 74.93 tok/s` (`-0.32%`).
- **`c=32`:** per-stream decode **`11.32 → 11.35 tok/s` (`+0.31%`)**, brackets cleanly separated; E2E aggregate `77.96 → 77.80 tok/s` (`-0.21%`).
- **`c=1`:** per-stream decode **`91.86 → 93.05 tok/s` (`+1.30%`, neutral; code `+0.14%`)**, identical engine `24.9 ms/win`.

## Setup & Audit

| | |
|---|---|
| Card / lane | `DGX Spark #2` (NVIDIA GB10 DGX Spark, `sm_121a`, 121 GiB unified, 273 GB/s) |
| Candidate | `private lab engine` branch `opt/qwen4-rc1-dcut-adaptive-verify` @ `55cecfda43f8a0f0d974c9a42e3cac5db20a7827` (sm_121a CAS sha256 `0deb1fc4db68ebb9b5f4f738522058dda5dd6134b8b045e64464c7bd12f5e18e`) |
| Baseline | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` (sm_121a CAS sha256 `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d`) |
| Diff audit | Host-only C++ across 5 files (`src/program/serve/{batch_plan.hpp,batch_round.cpp,session_engine.cpp,state.hpp}`, `tests/program/batch_plan_test.cpp`; +212/-4 lines). **0 `.cu` files touched.** Default off (`--exp df2_dcut=0`). |
| Tier-0 ptxas | **PASS** (`tier0_55cecfda_sm121.json`): **0 B** SMEM delta (`48,128 B <= 101,376 B`), **0 B** new stack, **0 B** new spill stores/loads vs `4e74c440`. |
| CPU CTests | **PASS** (`ctest.log`, `batch_plan_direct.log`): `program_header_tests` (all `batch_plan` D-cut cost-model, `c=4/8/16/32`, `dcut_draft_want`, and hysteresis checks) + `batch_window_test` 2/2 PASS. |
| Model & Drafter | `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (100% VRAM resident zero-doorbell graph, mapped PLE, 719.18 MiB drafter). |
| Memory Guard | `memguard.sh` (2.5 GiB soft / 4 s hold / 1.0 GiB hard) wrapped every parity and ABBA server process; 0 kills, zero competing CPU builds, lowest `MemAvailable` 64.88 GiB, peak RSS 51.12–51.33 GiB. |
| Prefill | Skipped per owner policy (TTFT recorded only as a side effect of 8K prompts). |

## 1. Exact Greedy Token-ID Parity (`parity/`, `fast_gate_tier1.json`)

Every check ran under `--deterministic-parity` + `memguard.sh` against the external RC1 `4e74c440` binary:

- **Primary (`df2_busy_slots=0,df2_dcut=1`, `parity_summary.json`):** **9,728 / 9,728 exact token IDs** (`spec=0`: 4,864/4,864 + `spec=8 --dflash2`: 4,864/4,864 across `c=1` 1,280 tok incl. zero-slot repeat, `c=4` 512 tok, `c=8` 1,024 tok, `c=16` 2,048 tok; `fast_gate.py --tier 1 --quality-mode exact --parity-first` **PASS**). D-cut actively drafted at `c=4` (235/314, 74.8%), `c=8` (104/142, 73.2% vs 0/0 on baseline), and `c=16` (15/19, 78.9% vs 0/0 on baseline), with 0 differing tokens vs both `4e74c440 spec=0` and `4e74c440 spec=8`.
- **Follow-up (`df2_busy_slots=8,df2_dcut=1`, `parity_busy8_summary.json`):** **3,584 / 3,584 exact token IDs** (`c=4` 512 tok with 235/314 drafts active, `c=8` 1,024 tok with 0/0 drafts, `c=16` 2,048 tok with 0/0 drafts; 0 diffs vs `4e74c440 spec=0` and `spec=8`).

## 2. Primary Matched Cold ABBA (`df2_busy_slots=0,df2_dcut=1` vs `4e74c440` `df2_busy_slots=8`)

Settings: `speed_receipt.py --profile iterate --concurrency 1,4,8,16,32 --calibrate-prompts` (pre-seeded `cal_cache.json`, `probe_calls=0`, 8K calibrated prompts, `code` + `structured`, 2 reps, 200 max tokens, `temperature=0`, `nonce-seed=sm121`). Server flags: `--max-running 32 --max-context 8848 --expert-cache 10240 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --spec 8 --dflash2`. All arms exited `rc=0` with 100% valid cells.

| c | per-stream decode A1 / B1 / B2 / A2 (tok/s) | base → cand | Δ | brackets | E2E agg base → cand (tok/s) | Δ | engine ms/win (base → cand) | engine drafts acc/off (base → cand) |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 1 | 94.43 / 96.06 / 95.76 / 91.91 | 93.17 → 95.91 | +2.94% (code -0.65%) | yes* | 47.41 → 48.21 | +1.68% | 24.94 → 24.87 | 454/1320 → 462/1280 |
| **4** | **45.07 / 48.14 / 48.36 / 43.90** | **44.48 → 48.25** | **+8.47%** (code +11.64%, struct +5.43%) | **yes (win)** | **62.69 → 65.12** | **+3.88%** | **87.43 → 60.96 (-30.3%)** | **1838/4426 (41.5%) → 1328/2028 (65.5%)** |
| **8** | **30.43 / 29.38 / 29.01 / 30.30** | **30.36 → 29.20** | **−3.84%** (code -3.88%, struct -3.79%) | **yes (loss)** | **70.06 → 69.31** | **−1.07%** | **68.94 → 81.28 (+17.9%)** | **73/217 → 928/1092 (84.9%)** |
| **16** | **19.27 / 18.42 / 18.47 / 19.28** | **19.27 → 18.44** | **−4.31%** (code -3.53%, struct -5.15%) | **yes (loss)** | **74.87 → 74.12** | **−1.01%** | **127.66 → 141.22 (+10.6%)** | **3/7 → 1036/1150 (90.1%)** |
| 32 | 11.33 / 11.30 / 11.30 / 11.29 | 11.31 → 11.30 | −0.09% | no | 77.62 → 77.89 | +0.35% | 245.20 → 244.49 | 7/14 → 4/9 |

*\*Note: `c=1` is code-neutral (`91.36 → 90.77`, `-0.65%`) and identical in engine window time (`24.94 vs 24.87 ms/win`); the `+2.94%` median spread reflects one non-deterministic structured rep branch in A2 (`2.273 vs 2.367 tok/win`).*

`fast_gate.py --tier 2 --quality-mode exact --parity-first` (`gate_pass.json`): **FAIL** on `8k_c8_tok_s` (`-3.837%` exceeds `-2.0%` max regression).

## 3. Follow-Up Matched Cold ABBA (`df2_busy_slots=8,df2_dcut=1` vs `4e74c440` `df2_busy_slots=8`)

Keeping GB10's built-in default `df2_busy_slots=8` alongside `df2_dcut=1` (`A2 → C1 → C2 → A3`, `abba_busy8_summary.json`, `gate_pass_busy8.json`):

| c | per-stream decode A2 / C1 / C2 / A3 (tok/s) | base → cand | Δ | brackets | E2E agg base → cand (tok/s) | Δ | engine ms/win (base → cand) | engine drafts acc/off (base → cand) |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 1 | 91.91 / 91.81 / 94.28 / 91.80 | 91.86 → 93.05 | +1.30% (code +0.14%) | no | 47.19 → 47.40 | +0.43% | 24.89 → 24.97 | 448/1345 → 454/1320 |
| **4** | **43.90 / 48.45 / 48.12 / 44.76** | **44.33 → 48.28** | **+8.93%** (code **+11.44%**, struct **+6.53%**) | **yes (win)** | **62.77 → 65.02** | **+3.58%** (sep) | **87.43 → 61.31 (-29.9%)** | **1837/4440 (41.4%) → 1340/2033 (65.9%)** |
| **8** | **30.30 / 30.56 / 30.70 / 30.46** | **30.38 → 30.63** | **+0.82%** (code +0.79%, struct +0.86%) | **yes (win)** | **70.38 → 70.38** | **+0.01%** | **68.59 → 68.20** | **56/179 → 26/38 (67.4%)** |
| 16 | 19.28 / 19.33 / 19.24 / 19.30 | 19.29 → 19.29 | 0.00% | no | 75.17 → 74.93 | −0.32% | 127.25 → 127.58 | 5/10 → 6/13 |
| 32 | 11.29 / 11.35 / 11.36 / 11.35 | 11.32 → 11.35 | +0.31% | yes (win) | 77.96 → 77.80 | −0.21% | 244.30 → 244.50 | 5/12 → 7/14 |

`fast_gate.py --tier 2 --quality-mode exact --parity-first` (`gate_pass_busy8.json`): **PASS** (`8k_c1_tok_s` `+1.30%`, `8k_c8_tok_s` `+0.82%`, exact parity 9,728/9,728).

## 4. Mechanistic Diagnosis

1. **Why `c=4` wins `+8.5% to +8.9%`:** On 273 GB/s GB10, baseline `batch_confident_shares` packs up to `T=40` ragged rows across 4 slots (`4,426–4,440` drafts offered, `41.4%` accept rate, `87.4 ms/win`). D-cut trims low-survival tail drafts (`2,028–2,033` drafts offered, `-54%`, raising acceptance to `65.5–65.9%`) and keeps verify windows rectangular, cutting window latency by **-30%** (`87.4 → 61.0–61.3 ms/win`) and lifting per-stream decode **`+8.47%` to `+8.93%`** (`+3.58%` to `+3.88%` E2E agg).
2. **Why `df2_busy_slots=0` regresses at `c=8` (`-3.84%`) and `c=16` (`-4.31%`):** Setting `df2_busy_slots=0` disables GB10's `skip_df2_commit` bypass (`qfn_session.cpp:138`). Even though D-cut accepts 85–90% of offered drafts at `c=8` (`+15.6%` `tok/win`) and `c=16` (`+8.8%` `tok/win`), paying the DFlash2 drafter forward + `df2_commit` + extra verify rows past `T=8` on 273 GB/s LPDDR5x increases `ms/win` by `+17.9%` (`c=8`) and `+10.6%` (`c=16`), yielding a net loss.
3. **Why `df2_busy_slots=8` + `df2_dcut=1` is strictly superior on GB10:** At `c >= 8`, `QfnSession::max_window()` returns `1`, so `dcut_draft_want` suppresses drafting and `skip_df2_commit` stays enabled (0% regression at `c=16/32`, and `+0.82%` win at `c=8` during batch-drain tail below 8 active slots). At `2 <= c < 8` (`c=4`), `df2_dcut=1` captures the full `+8.93%` per-stream / `+3.58%` E2E win.
4. **Metric caveat:** `median_agg_decode_tok_s` is bimodal on GB10 at `c >= 4` with 8K prompts (e.g., same-binary A2/A3 `c=16` swings `154.38` vs `85.40`), so GB10 concurrency is judged strictly on per-stream decode (`median_stream_tok_s`) and E2E aggregate (`median_agg_tok_s`).
