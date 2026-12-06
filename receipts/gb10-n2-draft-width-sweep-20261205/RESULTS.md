# Internal run: GB10 draft-width sweep, prose/code/conv (DGX Spark #2 DGX Spark 121 GiB, sm_121a)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

- Host DGX Spark #2. No code changes and no build: one binary for every arm, the Unified RC2 `6278d542` sm_121
  CAS `f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368`. Serve tree `wt-6278d542` (HEAD `6278d54247f6`).
- Server config is the GB10 release contract: `--max-running 8 --max-context 8848 --kv int8 --ple-io mapped --prompt-cache 0
  --answer-room 0 --vram-elastic --expert-cache 10240 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`.
  The pack is the legacy pack. DF2 arms use the external `RadixArk--Qwen4-35B-A3B-Dflash2` (`--dflash2`), and the MTP arm uses `--drafter mtp --spec 8`.
  Every engine ran under `memguard.sh` 2.5 GiB / 4 s / 1.0 GiB with no kills. Lowest MemAvailable was 69.6 GiB.
- Bench: `bench/speed_receipt.py` at qwen4@30a188b with `--profile iterate` (8K calibrated, cal-cache, 2 reps, 200 tok, T=0).
  There is one call per workload (prose, code, conv) and per concurrency (1, 4). Prefill was skipped (Owner Directive).
  Arm order: A1(s8) D(s0) B4 B3 B2 C(MTP) A2(s8), with one fresh cold server per arm. Every job ran via `the internal benchmark runner`.
- dl = generated / verify passes (passes = generated - accepted). Verify step ms = median over requests of decode ms / passes.
  Both come from the engine's per-request log lines in each call's byte slice (prompt >= 7000 tok).

## Parity: RC2 6278d542 fails at c=4 (known internal run divergence); exact on cea5baa9. Draft width itself is parity-neutral.

Per mode there is one engine session: c=1 solo conv/struct/prose/conv/struct at 256 tok (repeat OK), plus one overlapping
BGEN c=4 round (4 slots x 128 tok, 4/4 overlap). That is 1,792 tokens per mode. Reference is `--spec 0` on the same binary.

| check | result |
|---|---|
| RC2 `6278d542`, c=1 (1,280 tok), every arm vs spec0 | **exact** (DF2 s8/s4/s3/s2, MTP s8) |
| RC2, c=4: DF2 s2 == s3 == s4 == s8 | **exact**: all 4 slots bit-identical across widths |
| RC2, c=4: every drafted arm vs spec0 | **FAIL**: slot 0 only (`f0_8k`, raw 8K prefill slice). First diff is at slot token 18: spec0 picks 220, DF2 picks 18, MTP diverges too. DF2 1,691/1,792 match, MTP 1,685/1,792 |
| RC2 determinism repeat (spec0 + df2_s8 re-run) | every slot identical to run 1: the split is **deterministic**, not noise |
| **cea5baa9** (CAS `c891d264`, includes `d72817f5`), same fixtures, every arm vs spec0 | **exact 8,960/8,960** (5 x 1,792; c=1 and c=4). At slot-0 token 18 every mode picks 197 |

`fast_gate.py --tier 1 --quality-mode exact --parity-first` gives FAIL (stage2_parity) on RC2 for all 5 drafted arms. It
gives PASS on cea5baa9 for all 5 (`parity_cea5baa9/fast_gate_tier1_*.json`).

On RC2, f0_8k token 18 is a three-way near-tie (220 / 18 / 197), and the plain and verify batch paths resolve it differently.
This is the pre-existing RC2 divergence from internal run. It is already present in the shipped DF2 `--spec 8` default, so the width sweep
did not introduce it. `d72817f5` (*align dense_tc and mid_chain reduction order across SM counts*, stacked in `cea5baa9`)
fixes it for every width and for MTP. That fix changes greedy outputs relative to RC2 (cea5baa9 spec0 != RC2 spec0 from c=1
onward), as a reduction-order change should. cea5baa9 was used for parity only (CAS copied from DGX Spark #1 to DGX Spark #2, file only).
The perf numbers below are RC2 `6278d542`.

## Results

The c=1 columns are the per-stream median. The c=4 columns are aggregate decode tok/s, then the c=4 per-stream median.
dl and verify ms are from c=1.

| arm | prose c1 | prose c4 agg / stream | prose dl | prose verify ms | code c1 | code c4 agg / stream | code dl | code verify ms | conv c1 | conv c4 agg / stream | conv dl | conv verify ms | mean c1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A DF2 --spec 8 (default; mean A1/A2) | **107.22** | 90.10 / 47.48 | 2.614 | 24.56 | 95.90 | 102.54 / 43.85 | 2.326 | 24.40 | 94.43 | 89.91 / 48.95 | 2.247 | 23.92 | 99.18 |
| B DF2 --spec 4 | 106.20 | 137.54 / 49.45 | 2.367 | 22.44 | **96.76** | 128.44 / 46.58 | 2.174 | 22.59 | 98.33 | 133.44 / 49.23 | 2.174 | 22.23 | **100.43** |
| B DF2 --spec 3 | 100.53 | 76.08 / 46.39 | 2.105 | 21.06 | 93.97 | 74.95 / 44.71 | 1.990 | 21.27 | **100.06** | 132.78 / 49.03 | 2.072 | 20.83 | 98.19 |
| B DF2 --spec 2 | 87.91 | 143.88 / 51.73 | 1.681 | 19.21 | 83.96 | 139.74 / 50.85 | 1.619 | 19.37 | 87.93 | 79.68 / 51.62 | 1.660 | 18.96 | 86.60 |
| C MTP --spec 8 | 86.77 | 70.43 / 38.64 | 1.923 | 22.32 | 74.64 | 73.59 / 41.98 | 1.600 | 21.54 | 78.01 | 118.53 / 41.39 | 1.688 | 21.75 | 79.81 |
| D --spec 0 | 69.31 | 71.85 / 39.50 | 1.000 | 14.46 | 69.44 | 73.67 / 41.62 | 1.000 | 14.44 | 69.67 | 72.73 / 40.88 | 1.000 | 14.38 | 69.47 |

A brackets at c=1 are tight: prose 107.42/107.01, code 96.15/95.65, conv 94.35/94.51, so A1->A2 drift is <= 0.5%.
At c=4, A's own aggregate swings 129.21 vs 75.87 on code and 103.64 vs 76.55 on prose. A's per-stream code c=4 swings 47.17 vs 40.53.
c=4 dl: DF2 s8 2.31/2.14/2.20, s4 2.24/2.07/2.18, s2 1.69/1.63/1.70 (prose/code/conv). MTP at c=4 drafts almost nothing (dl ~1.01).

## Verdict: KEEP `--spec 8` default on GB10. No width flip (RC2 parity gate FAIL is the known pre-existing #253; widths are exact on cea5baa9).

- **c=1 (clean, drift <= 0.5%):** no single width wins every workload. The best width is **prose s8** (s4 -0.9%, s3 -6.2%).
  For **code it is s4** (+0.9% vs s8), and for **conv it is s3** (+6.0%; s4 +4.1%). `--spec 4` is the only width with no >1%
  c=1 regression vs A on any workload: mean +1.3%, conv +4.1%. Across prose+code+conv, s3 is -1.0% and s2 is -12.7%.
- **Verify cost vs window:** verify step ms is 14.4 at s0, 19.2 at s2, 21.1 at s3, 22.4 at s4 and 24.5 at s8. dl saturates: 1.65 at s2,
  2.06 at s3, 2.24 at s4 and 2.40 at s8 (3-workload means). On GB10, going from 4 to 8 costs +2.1 ms per step (+9%) for +0.16 dl
  (+7%), which is roughly break-even. Prose still gains from the wider window; conv does not.
- **Regressions flagged (c=1 vs A):** MTP prose -19.1%, code -22.2%, conv -17.4%. s2 prose -18.0%, conv -6.9%.
  s3 prose -6.2%. spec0 prose -35.4%, conv -26.2%. DF2 s8 beats spec0 by +36-55% at c=1 on every workload.
- **c=4 is inconclusive.** The aggregate decode metric is bimodal (A's own runs differ by ~70%), and two 200-token reps cannot resolve it.
  On per-stream c=4 medians, s2 (~51.4) and s4 (~48.4) sit above s8 (~46.8), but A's code bracket alone drifts 14%.
  Don't decide c=4 from this receipt.
- **For the adaptive confidence-gated draft-window controller (sm_121):** use a 3-4 token window for conv-like turns
  (dl ~2.1, ~21-22 ms/step) and keep 8 for prose. That is per-workload gating, not one static default.
- **Next steps:** run a qualify cold ABBA of `--spec 4` vs `--spec 8` at c=1 and c=4 (3 reps, 400 tok) on the GB10
  `cea5baa9` / `d72817f5` line, where every width is exact. Do not flip widths on RC2 `6278d542`.

Notes:
- Order of operations: the first parity pass failed on a harness flag (`--answer-room` is a serve.server flag, not an
  engine flag) while the perf arms were already queued. Parity was re-run with the fix right after the sweep, on the same
  binary and fixtures. The perf numbers do not depend on it.
- Each arm's `arm_stats.json` `drafter_lines_tail` field is unreliable. It is read from the tail of the shared, append-only
  engine log, so arm 7 shows arm 6's MTP line. dl and verify ms are sliced by byte offset, so they are per call.
