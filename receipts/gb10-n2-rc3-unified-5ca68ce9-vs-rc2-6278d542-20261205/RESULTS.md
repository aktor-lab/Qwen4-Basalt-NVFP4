# GB10 (`DGX Spark #2`, `sm_121a`): RC3 Unified Stack `5ca68ce9` vs Unified RC2 `6278d542` — 8K Decode c=1..64 (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

## Summary

- **Verdict: REJECT (perf-neutral; exact parity PASS).** No KEEP threshold met: c=1 did not reach +2%, c=4/c=8 did not reach +2%, and c=4 shows a small separated regression (E2E agg -0.64%, per-stream -2.22%).
- **Exact greedy parity: PASS — 8,448 / 8,448 tokens bit-exact** (spec0 2,560, spec8+screen 2,560, spec8 screen-off 2,560, c=1 DF2-vs-spec0 768). `fast_gate` Tier-1 and Tier-2 (exact, parity-first) both **PASS**, `toolchain_check: match`.
- **Not a breakthrough** (no cell >= +5%).
- RC3 = RC2 `6278d542` + NVFP4 DF2 2-bit head screen with tail_lse fix (`02399f7b`+`4c32380d`, gated `--exp df2_nvfp4_head_screen=1`) + 8 upstream QSA rotary / session-cache commits (`20031013..87f04e88`). Branch `lab/optbot/rc3-gb10-unified` @ `5ca68ce9e1684cd159c28747287f95adb00d4ac7`.
- RC3 does **not** contain the earlier run's `736b4dec` sm_121 DF2 c=4 window-cap default (+5.46% c=4 short / +2.62% 8K c=4 vs RC2). The current GB10 champion line is therefore ahead of RC3 at c=4 without further rebase work.

## Arms & Toolchain

| Arm | Commit | CAS SHA-256 | Toolchain | Extra `--exp` |
|---|---|---|---|---|
| A (A1, A2) | `6278d54247f6` (Unified RC2) | `f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368` | CUDA `13.0.88` / GNU `13.3.0` / `sm_121` | — |
| B (B1) | `5ca68ce9e168` (RC3 unified) | `4cb5553f5e448d67bdc214e92fed6e5d2d6bc9096959cd7051645010126bc955` | CUDA `13.0.88` / GNU `13.3.0` / `sm_121` | `df2_nvfp4_head_screen=1` |

- Both pre-built CAS binaries were used as-is (no rebuild, zero kernel edits). `cas_toolchain.check_ab_toolchains`: `status: "match"`, `diffs: []`.
- **CAS repair note:** the B CAS directory on DGX Spark #2 held only `manifest.json` (the `basalt` blob was never copied in). The binary at `<work>/qwen4-work/wt-rc3-5ca68ce9/bin/basalt` hashes to exactly `4cb5553f…bc955` and was copied into the CAS entry after `sha256sum -c` verification (`out/cas_sha256.txt`).
- Each arm ran its own tree's Python serve layer (`wt-6278d542` for A, `wt-rc3-5ca68ce9` for B) since RC3 touches `serve/*.py`; expert profile and bench `.ids` fixtures are byte-identical across trees (md5 verified).
- Screen activation verified in the shared engine log: B1 loaded "DFlash 2 2-bit head screen + scratch ready (total 594.88 MiB)"; A1/A2 loaded "DFlash 2 head + scratch ready (total 719.18 MiB)" (-124.30 MiB drafter VRAM, matching internal run).

## Environment & Launch Contract

- **Host / GPU:** `DGX Spark #2` (`NVIDIA GB10`, 121 GiB unified, `sm_121a`).
- **Model / Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (`--spec 8`).
- **Server flags (RC2 GB10 champion set, internal run / #217; identical across arms except B's extra exp key):**
  `serve.server --max-running 32 --max-context 8848 --expert-cache 10240 --expert-profile data/profiles/qwen4exp-40x256.prof --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 --kv int8 --ple-io mapped --suffix-draft 0 --spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2 --exp a3b_down_stream_min=65,q80p_2048=1[,df2_nvfp4_head_screen=1]`
- `--max-running 32` is the champion setting, so the c=64 cell queues half its requests server-side (same for both arms).
- **Memory guard & swap:** `memguard.sh 2.5 GiB soft / 4s hold / 1.0 GiB hard` on all 3 ABA servers and all 5 parity engines; **0 kills**, **0 swap-out pages** (`pswpout` delta 0 for every arm). Peak RSS A1 51.32 / B1 51.06 / A2 51.30 GiB; min `MemAvailable` A1 64.93 / B1 65.21 / A2 64.81 GiB.
- **Prefill:** skipped.

## Step 1: Exact Greedy Parity (`out/parity/`, `out/fast_gate_tier1.json`)

`gpu_run.py run --job-id parity-t1b`. c=1 solo (`conv`/`struct`/`prose`, 256 tok each) + real overlapping `BGEN … more=1` rounds at c=2,4,8 (128 tok/slot; slot 0 = 8K prompt), `temperature=0 seed=42`, `--max-running 8`:

| Comparison | Tokens | Result |
|---|---:|---|
| B spec0 (+screen exp) vs A spec0 | 2,560 | **bit-exact** |
| B spec8 + `df2_nvfp4_head_screen=1` vs A spec8 default | 2,560 | **bit-exact** |
| B spec8 screen off vs A spec8 default | 2,560 | **bit-exact** |
| B spec8 + screen c=1 vs B spec0 c=1 | 768 | **bit-exact** |

Draft accounting over the parity spec8 suites is identical in all three engines (1,008 accepted / 1,944 offered, 51.85%).

## Step 2: Cold Matched `A1 -> B1 -> A2`, Calibrated 8K Iterate (`out/aba_summary.json`, `out/fast_gate_tier2.json`)

`gpu_run.py run --job-id aba-t2 --profile iterate` (4,023 s; arms 1,339 / 1,329 / 1,330 s). Each arm = fresh cold server, `speed_receipt.py --profile iterate --calibrate-prompts` (8,192-tok `code`/`structured` prompts, 200 tok, 2 reps, T=0), c=1,4,8,16,32,64, shared calibration cache.

### E2E aggregate tok/s (median over workloads)

| c | A1 | **B1** | A2 | A mean | Δ | A spread | Separated |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 51.275 | 50.365 | 49.595 | 50.435 | -0.14% | 3.33% | no |
| 4 | 63.880 | 63.570 | 64.075 | 63.978 | -0.64% | 0.30% | **below** |
| 8 | 70.510 | 70.840 | 71.100 | 70.805 | +0.05% | 0.83% | no |
| 16 | 74.855 | 75.010 | 74.910 | 74.883 | +0.17% | 0.07% | above (tiny) |
| 32 | 77.475 | 77.760 | 77.735 | 77.605 | +0.20% | 0.34% | above (tiny) |
| 64 | 77.715 | 77.785 | 77.610 | 77.663 | +0.16% | 0.14% | no |

### Per-stream decode tok/s

| c | A1 | **B1** | A2 | A mean | Δ | A spread |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 107.005 | 105.830 | 102.650 | 104.828 | +0.96% | 4.15% |
| 4 | 46.435 | 45.575 | 46.790 | 46.612 | **-2.22%** (below both A) | 0.76% |
| 8 | 30.780 | 31.050 | 31.385 | 31.083 | -0.11% | 1.95% |
| 16 | 19.040 | 19.105 | 19.070 | 19.055 | +0.26% | 0.16% |
| 32 | 11.155 | 11.175 | 11.170 | 11.162 | +0.12% | 0.13% |
| 64 | 11.170 | 11.160 | 10.865 | 11.018 | +1.29% | 2.77% |

c=1 per-workload stream: `code` A 106.91 / 106.78 → B 110.49 (+3.4%, separated); `structured` A 107.10 / 98.52 → B 101.17 (inside the A bracket). The A1/A2 drift on `structured` c=1 (8%) makes the c=1 cell unresolvable at the +2% level in this run.

### Metric note (pre-declared primary metric unusable)

The harness pre-declared `median_agg_decode_tok_s` as the primary metric. It turned out to be bimodal at c=4..16 on this workload (e.g. A1 c=4 `code` 183.4 vs B1 75.3 vs A2 132.2; A-spread 17.7% / 72.8% / 52.3% at c=4/8/16), because its decode window depends on how staggered 8K prefills overlap. It is reported in `out/aba_summary.json` (`*_dec` keys) but not used for the verdict; E2E aggregate and per-stream (the internal run metrics) are used instead. Neither metric meets a KEEP threshold, so the verdict is the same either way.

- `fast_gate.py --tier 2 --quality-mode exact --parity-first --max-regression-pct 2.0`: **PASS** (no-regression gate on the decode metric; it is a pass/fail floor, not the KEEP criterion).

### Per-workload `code` medians (internal run gating: decide on free-form workloads, `structured` informational)

The `iterate` profile's workloads are `code` + `structured`; `code` is the only primary (prose/code/conv) workload covered.

| c | `code` E2E agg A1 / **B1** / A2 | Δ | `code` stream A1 / **B1** / A2 | Δ |
|---:|---|---:|---|---:|
| 1 | 51.27 / **50.89** / 50.04 | +0.46% | 106.91 / **110.49** / 106.78 | **+3.41% (above both A)** |
| 4 | 64.33 / **63.40** / 64.27 | **-1.40% (below both A)** | 47.26 / **45.23** / 46.94 | **-3.97% (below both A)** |
| 8 | 70.93 / **71.45** / 71.65 | +0.22% | 31.63 / **32.15** / 32.37 | +0.47% |
| 16 | 75.71 / **75.69** / 75.56 | +0.07% | 20.00 / **19.93** / 19.85 | +0.03% |
| 32 | 77.75 / **78.20** / 78.14 | +0.33% | 11.53 / **11.56** / 11.54 | +0.22% |
| 64 | 78.20 / **78.24** / 78.11 | +0.11% | 11.55 / **11.54** / 10.98 | +2.44% (A2 outlier) |

`code` c=1 decode clears +2% (+3.41%, separated), consistent with the earlier run's c=1 screen gain, but `code` c=4 regresses beyond both the 1% `code` guard and the -2% card guard (-3.97% stream, separated). This does not change the verdict.

## Verdict Logic

KEEP requires exact parity AND (c=1 >= +2% OR c=4/c=8 >= +2%) with no other concurrency < -2%. Parity is exact, but c=1 is +0.96% stream / -0.14% E2E, c=4 is -0.64% E2E / -2.22% stream (separated below), and c=8 is +0.05% / -0.11%. Under internal run per-workload gating, `code` c=1 is +3.41% but `code` c=4 is -3.97% stream / -1.40% E2E (both separated below), violating the regression guards. **→ REJECT** for promotion of RC3 as-is. An independent diff audit precedes any future promotion claim.

## Files

- `out/cas_sha256.txt`: on-host SHA-256 of both arm binaries.
- `out/parity/{parity_summary,spec0_parity,spec8_parity}.json`, `out/fast_gate_tier1.json`: exact parity & Tier-1 gate.
- `out/aba/{A1_parent,B1_cand,A2_parent}/`: raw `receipt_8k.json`, `launch.json`, `exp.txt`, `engine.sha256`, `telemetry.csv`, `memguard.log`, `before/after.{meminfo,vmstat}`, `peak_rss_kib`, `min_memavail_kib`.
- `out/aba_summary.json`, `out/perf_for_gate.json`, `out/fast_gate_tier2.json`: aggregate & Tier-2 gate.
- `harness/`: `parity-5161b1.py`, `run_arm-299261.py`, `aggregate-d366cb.py`, `parity_t1-f15e73.sh`, `aba_t2-39029a.sh`.
