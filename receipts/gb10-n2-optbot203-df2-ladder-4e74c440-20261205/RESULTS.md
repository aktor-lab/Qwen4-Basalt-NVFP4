# Internal run — internal run (T1) GB10 zero-code graduated DFlash2 ladder (4e74c440, DGX Spark #2 sm_121a)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Verdict: REJECT (no breakthrough).** The predicted +25..38% c=8 decode gain does not reproduce on GB10 LPDDR5x.
The best parity-clean arm is B3 (`df2_busy_slots=16,df2_c8_cap=24`). It gains +1.92% per-stream at 8K c=8 (brackets separated) but loses −0.59% E2E aggregate.
B1 (`df2_busy_window=3`) and B2 (`df2_busy_window=4`) **fail exact greedy parity at c=16**.

Equal collaborators: Lasse (Maxrio9 / @lasse_ai) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

## Setup
- Hardware: NVIDIA GB10 DGX Spark (DGX Spark #2, sm_121a, 121 GiB unified LPDDR5x).
- Binary: pre-built verified 4e74c440 CAS binary `qwen4-cas/481a9b54…082d/basalt`. This is the same binary as the internal run control. Zero builds, zero code changes.
- Model: Qwen4-35B-A3B-NVFP4 (Basalt) + RadixArk DFlash2 drafter.
- Serve flags: `--spec 8 --dflash2 <drafter> --kv int8 --prompt-cache 0 --answer-room 0 --ple-io mapped --suffix-draft 0 --max-running 16 --max-context 8848`.
- Common `--exp`: `a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40` (identical to internal run).
- Arms (the only difference between arms is `--exp`):

| Arm | --exp delta |
|---|---|
| A (control) | `df2_busy_slots=8,df2_busy_window=1` (GB10 default) |
| B1 | `df2_busy_slots=8,df2_busy_window=3` |
| B2 | `df2_busy_slots=8,df2_busy_window=4` |
| B3 | `df2_busy_slots=16,df2_busy_window=1,df2_c8_cap=24` |

- Bench: `bench/speed_receipt.py --profile iterate --concurrency 4,8 --calibrate-prompts` with code and structured workloads, 2 reps, 200 output tokens. Prefill was skipped per policy.
- ABBA order: A1 → B1a → B2a → B3a → B3b → B2b → B1b → A2.
- Each arm's value is the median over workloads, averaged over its two bracketed reps.
- Every engine process ran under `memguard.sh` (2.5 GiB soft / 4 s / 1.0 GiB hard). There were 0 kills, peak RSS was 48.3 GiB and min MemAvailable was 67.9 GiB.

## Exact greedy parity
BGEN cold batches ran at c=4, c=8 and c=16 with 128 tok/slot and the 8K fixture in slot 0. That is 3,584 tokens per mode per arm. The reference is control arm A at spec=0.

| Arm | spec0 | spec8 c=4 | spec8 c=8 | spec8 c=16 | fast_gate tier1 exact |
|---|---|---|---|---|---|
| A | 3584/3584 | exact | exact (0 drafts offered: busy cliff) | exact (0 drafts) | (reference) |
| B1 | 3584/3584 | exact | exact (549/1017 accepted) | **DIVERGES** at slot-flat idx 1397 (830 → 4736) | **FAIL** |
| B2 | 3584/3584 | exact | exact (571/1047 accepted) | **DIVERGES** at idx 1397 (830 → 4736) | **FAIL** |
| B3 | 3584/3584 | exact | exact (551/1015 accepted) | exact (0 drafts: busy_slots=16) | **PASS** 3584+3584 |

B1 and B2 leave DFlash2 drafting on at 16 busy slots, with 3–4 rows/slot (48–64 verify rows). Their output diverges from spec-0 greedy, which is a lossless-speculation violation. Do not ship `df2_busy_window>1` with `df2_busy_slots<=16` without a fix.

## Throughput — 8K calibrated (valid receipts)

| Cell | A | B1 | B2 | B3 |
|---|---|---|---|---|
| c=4 per-stream tok/s | 46.61 | 44.66 (−4.18%, overlap) | 47.05 (+0.95%) | 44.98 (−3.50%, overlap) |
| c=4 E2E agg tok/s | 63.11 | 62.97 (−0.22%) | 63.62 (+0.82%) | 63.06 (−0.08%) |
| c=8 per-stream tok/s | 30.17 | **30.79 (+2.05%, win)** | 29.75 (−1.40%, loss) | **30.75 (+1.92%, win)** |
| c=8 E2E agg tok/s | 70.29 | 70.23 (−0.08%) | 69.24 (−1.48%, loss) | 69.87 (−0.59%, loss) |
| c=8 TTFT s | 16.15 | 16.11 | 16.12 | 16.21 |

At c=4, all four arms run the same code path, because the flags only act at ≥8 (B1/B2) or ≥16 (B3) running slots. The c=4 spread of up to ±4% is therefore the measurement noise floor of this harness.

## Short context (informational only — receipts flagged INVALID)
The run used `--contexts 256 --max-tokens 256`. The calibrated prompt floor of speed_receipt's templates is about 102 tokens, a −60% drift from 256, so the strict prompt-token guard marks these cells invalid.

| Cell | A | B1 | B2 | B3 |
|---|---|---|---|---|
| c=4 per-stream | 48.54 | 48.88 (+0.70%) | 49.53 (+2.04%) | 49.09 (+1.13%) |
| c=8 per-stream | 31.76 | 33.45 (+5.31%) | 31.97 (+0.67%) | 33.46 (+5.34%) |
| c=8 E2E agg | 208.65 | 213.35 (+2.25%) | 205.52 (−1.50%) | 212.62 (+1.91%) |

## Interpretation
- Re-enabling drafting at c=8 does work: B3 offers and accepts drafts where A offers 0. On 8K c=8, though, it only buys about +2% per-stream.
- The extra verify rows grow the per-round MoE expert union on bandwidth-bound LPDDR5x (273 GB/s), and that eats most of the accepted-token gain. TTFT, at about 16 s of every request at c=8, dominates E2E.
- The "257 → 354 tok/s" headroom premise does not reproduce in these E2E receipts.
- B3's +5.3% at short context, c=8, is a hint worth a proper short-ctx harness (needs <=256-token templates). It is not a decision basis.

## Files
- `parity/` — per-arm parity JSON payloads, `parity_summary.json`, and per-session cmd + memguard logs.
- `fast_gate_tier1_{B1,B2,B3}.json` — the fast_gate results.
- `abba/<arm>/receipt_{8k,short}.json` — the speed receipts.
- `abba_summary.json` — the aggregation, produced by `harness/summarize-b6318f.py`.
- `mem_stats.json` `engine_telemetry` is NOT valid: the serve engine log path is a shared appended file. Use the receipts.
- `harness/` — `main-297d59.sh`, `parity-0cd706.py`, `run_arm-1596e6.py` and `summarize-b6318f.py`. These reuse internal run `parity-a9028f.py`.
