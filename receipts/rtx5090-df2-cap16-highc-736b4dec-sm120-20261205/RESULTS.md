# RTX 5090 32 GB (`sm_120`, 170 SMs, 96 MB L2): Internal run — High-Concurrency Pre-Gate for `--exp df2_c4_cap=16` on `736b4dec` vs Unified RC2 `6278d542` (c=4..64, per workload)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: PASS. GO for the `>=160-SM` sm_120 default-guard edit, on the card's gate (prose and conv: no regression >1% at any c).** Prose and conv improve at every concurrency on both per-stream decode and E2E aggregate. Both B legs land above max A in every prose/conv cell.
- **Caveat: structured c=16 regresses.** Per-stream decode is −6.97% (A-spread 0.45%, both B legs below min A) and E2E is −0.77%. Structured c=8 is flat (−0.29% stream / +0.48% E2E). This workload is not gated by the card. It is the one cell where DF2 drafting at 16 slots still pays (high-acceptance JSON), and the cap switches drafting off there.
- **Parity (`fast_gate.py --quality-mode exact --parity-first`): Tier 1 and Tier 2 PASS.** 12,672 / 12,672 greedy token IDs in `--spec 0` and 12,672 / 12,672 in DFlash2 `--spec 8`. Coverage: cap16 vs parent `fbc8f92d`, solo ×3 plus batch widths 16/32/16/32 with slot reuse, all rounds fully overlapped, 0 BWAIT. Under the flag, DF2 drafting stops at c=16 and c=32 (`BDONE` draft fields 0 on every slot) while output tokens stay identical. This confirms the earlier run's observation: at c≥16 the flag turns DF2 into plain decode.
- **Why B wins at c≥16:** on this card at 8K, DF2 verify at 16+ slots costs more than its accepted drafts return for prose, code and conv. With the cap, those slots decode plainly and come out +0.3% to +4.3% per stream and +0.4% to +2.7% E2E.

## Per-workload ABBA (`--profile iterate`, cold A1→B1→B2→A2, 8K int8, DF2 `--spec 8`, `--max-running 64`)

Means of A1/A2 vs B1/B2. "B>maxA" counts B legs above the best A leg. † = see the drift note.

| Workload | c | A stream | B stream | Δ stream | A-spread | B>maxA | A E2E agg | B E2E agg | Δ E2E | A-spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 4 | 230.93 | 262.45 | +13.65% | 2.64% | 2/2 | 290.70 | 300.83 | +3.48% | 1.34% |
| prose | 8 | 145.25 | 162.82 | +12.10% | 0.94% | 2/2 | 311.50 | 324.69 | +4.24% | 0.39% |
| prose | 16 | 90.58 | 93.68 | +3.42% | 0.33% | 2/2 | 331.77 | 338.20 | +1.94% | 0.05% |
| prose | 32 | 54.60 | 55.78 | +2.15% | 0.35% | 2/2 | 347.23 | 350.67 | +0.99% | 0.21% |
| prose | 64 | 14.28 | 14.57 | +2.10% | 0.35% | 2/2 | 292.51 | 294.12 | +0.55% | 0.09% |
| conv | 4 | 215.69 | 232.41 | +7.75% | 1.17% | 2/2 | 284.20 | 293.62 | +3.31% | 0.64% |
| conv | 8 | 138.92 | 156.77 | +12.85% | 1.30% | 2/2 | 306.67 | 319.64 | +4.23% | 0.07% |
| conv † | 16 | 93.69 | 93.95 | +0.27% | 0.33% | 2/2 | 329.25 | 337.33 | +2.46% | 0.30% |
| conv † | 32 | 53.55 | 55.07 | +2.83% | 0.50% | 2/2 | 344.75 | 349.17 | +1.28% | 0.09% |
| conv † | 64 | 14.38 | 14.55 | +1.18% | 0.21% | 2/2 | 291.12 | 292.27 | +0.39% | 0.00% |
| code | 4 | 217.21 | 248.63 | +14.47% | 0.56% | 2/2 | 284.81 | 298.00 | +4.63% | 0.33% |
| code | 8 | 145.63 | 162.71 | +11.72% | 0.22% | 2/2 | 312.01 | 324.88 | +4.12% | 0.39% |
| code | 16 | 90.55 | 94.47 | +4.33% | 0.86% | 2/2 | 329.47 | 338.44 | +2.72% | 0.07% |
| code | 32 | 54.30 | 56.16 | +3.42% | 0.20% | 2/2 | 347.17 | 351.23 | +1.17% | 0.06% |
| code | 64 | 14.25 | 14.56 | +2.21% | 0.28% | 2/2 | 291.10 | 293.44 | +0.80% | 0.04% |
| structured | 4 | 257.90 | 287.92 | +11.64% | 0.76% | 2/2 | 304.27 | 313.86 | +3.15% | 0.23% |
| structured | 8 | 164.52 | 164.05 | −0.29% | 0.11% | 1/2 | 325.00 | 326.56 | +0.48% | 0.25% |
| **structured** | **16** | 101.61 | 94.53 | **−6.97%** | 0.45% | 0/2 | 342.01 | 339.38 | **−0.77%** | 0.11% |
| structured | 32 | 56.03 | 56.22 | +0.33% | 0.21% | 2/2 | 350.65 | 352.06 | +0.40% | 0.03% |
| structured | 64 | 14.35 | 14.52 | +1.15% | 0.42% | 2/2 | 293.13 | 293.89 | +0.26% | 0.20% |

Per-leg values (A1/B1/B2/A2), TTFT and `median_agg_decode_tok_s` are in `abba/analysis.json`. TTFT is unchanged within ±0.3% in every cell except prose c=4 (+0.92%, A-spread 2.27%).

† **Drift note:** `conv` was not in the calibration cache, so `speed_receipt.py` probed it. At c=16/32/64 the median prompt landed +1.001% / +1.013% / +1.013% over 8,192 tokens, just past the 1.00% tolerance, and the receipt marked those cells `valid: false`. The drift is identical on all four legs (same calibrated prompt and nonce seed on A and B), so the A/B comparison is like-for-like. `analyze-9b52ac.py` accepts such a cell only when the drift is identical on every leg, and records it under `drift_flag`.

## Gates

- `parity/gate_pass.json`: fast_gate Tier 1, exact, `--parity-first`. PASS.
- `parity/gate_tier2.json`: fast_gate Tier 2, exact, `--parity-first`. PASS. Parity rows were reused from Tier 1. Perf came from this ABBA (`abba/perf_for_gate.json`), with fast_gate's fixed slot names mapped to high-c cells: `8k_c1_tok_s` = DF2 c=16 E2E agg, `8k_c8_tok_s` = DF2 c=32 E2E agg, each from the worse of prose/conv (prose in both cases). c=16: 331.77 → 338.21 (+1.94%). c=32: 347.23 → 350.67 (+0.99%). Max regression allowed: 1.0%.
- Card gate (`abba/analysis.json` → `gate`): reject if prose or conv stream or E2E agg Δ < −1.0% at any c. **0 violations, PASS.**

## Setup

- **Candidate (B):** `736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1`, sm_120a CAS `5f16aa02d7f8a9334c37998a970e7ad9fee2fe9b3af6fe3e504efb6d44e6b2c2`, plus `--exp ...,df2_c4_cap=16`. **Parent (A):** Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d`, CAS `fbc8f92d0cf46e0af668d907bd7b0c99eba7a0d5e081ae82ac818ecc109032a7`. Both are the exact internal run container builds (`nvidia/cuda:13.0.2-devel-ubuntu24.04`, CUDA 13.0.88, GCC 13.3), re-verified by sha256 (`binaries.sha256`). `gpu_run.py` toolchain check: `match`. Zero builds and zero source or kernel edits.
- **Host:** RTX 5090 box, RTX 5090 32 GB, driver 610.43.02. Power limit read 450 W (default 600 W), not modified. Active-leg medians 447 W and 2,707–2,715 MHz on every leg, max 67 °C.
- **Serving:** same as internal run except `--max-running 64`, so that c=64 is not queued: `--max-context 8704 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0`. Base exp on both sides: `a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1`. Exact commands are in `abba/cap16-df2-c4-c64/<leg>/command.txt`.
- **Residency:** with 64 slots, elastic KV gives back expert-cache slots under load. The minimum was 8,420 / 10,240 slots and up to ~18.9 CPU experts per layer, identical on all four legs (A and B equally affected). Peak VRAM was 31,056 MiB on every leg, with 0 BWAIT. On the same code+structured mix, the c=4/8 A anchors sit about 2–3% below the earlier run's absolute numbers (c=4 stream 237.6 vs 242.4, c=8 155.1 vs 159.1), which used `--max-running 32` with full residency. The deltas agree in direction: c=4 stream +7.8% to +14.5% here vs +10.32% in #263.
- **Bench:** `harness/speed_receipt.py` (private control repo `bench/speed_receipt.py`, sha256 `f841ae55…`, which adds the `conv` workload), `--profile iterate`, 8K `--calibrate-prompts`, 200 greedy tokens, workloads prose, code, conv, structured, c=4,8,16,32,64, 2 reps, fresh server per leg. Driver script: `harness/job-28e71e.sh`, launched by `gpu_run.py run --profile iterate`. Harness paths write to `speed/`; the receipt stores it as `abba/`.

## Recommendation for the guard edit (review)

Extend the `736b4dec` default cap from `BASALT_CUDA_CC == 121` to sm_120 when the SM count is at least 160. Keep it off on the 82-SM PRO 4500 (internal run REJECT). On the 5090 the cap is safe for prose, conv and code from c=4 to c=64. If structured-heavy serving at about 16 concurrent streams matters, consider limiting the sm_120 default to `4 <= slots < 16`. That keeps all of the c=4/8 gain and gives up the small c≥16 prose/code/conv gains (+0.3% to +2.7% E2E). It is a reviewer's call and not required by this card's gate.
