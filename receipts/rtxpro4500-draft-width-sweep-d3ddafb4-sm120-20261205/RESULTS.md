# Internal run: RC2 d3ddafb4 draft-width sweep, prose/code/conv (RTX PRO 4500 32 GB, sm_120a)

Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

- Host RTX PRO 4500 box, lease epoch 25. No code changes: one binary for every arm, private lab engine RC2 auto-DF2
  `d3ddafb4`, CAS `4e5d07d279ef23c2a8c079514bc0b25360e5ee708647a26203a26d5eb59d0223` (rebuilt on RTX PRO 4500 box; the card's
  RTX 5090 box CAS `9bb44325…` no longer exists on RTX 5090 box and Site A cannot reach it, same as internal run).
- Server config is the internal run config: `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --prompt-cache 0
  --max-running 8 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`. DF2 arms use
  `--dflash2 <ext dir>` (this pack has no bundled DF2). The MTP arm uses `--drafter mtp --spec 8`; the engine ignores
  `q80p_2048` for the MTP head.
- Bench: `bench/speed_receipt.py --profile iterate` (8K calibrated, 2 reps, 200 tok). One call per workload (prose, code,
  conv) and per concurrency (1, 8). Prefill skipped. Arm order: A1(s8) D(s0) B4 B3 B2 C(MTP) A2(s8); one fresh server per arm.
- dl = generated / verify passes (passes = generated - accepted) and verify step ms = median decode ms / passes. Both come
  from the engine's per-request log lines in each call's slice (prompt >= 7000 tok).

## Parity: exact

Every drafted arm matches `--spec 0` exactly: 2,304/2,304 greedy token IDs (c=1 5x256, repeat OK; c=8 8x128, all slots).
`fast_gate.py --tier 1 --quality-mode exact --parity-first` PASS for df2_s8, df2_s4, df2_s3, df2_s2 and mtp_s8.

## Results (c=1 stream tok/s median; c=8 aggregate decode tok/s; dl and verify ms at c=1)

| arm | prose c1 | prose c8 | prose dl | prose verify ms | code c1 | code c8 | code dl | code verify ms | conv c1 | conv c8 | conv dl | conv verify ms | mean c1 (p+c+c) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A DF2 --spec 8 (default; mean A1/A2) | 280.95 | 210.86 | 2.548 | 9.20 | 276.43 | 234.93 | 2.367 | 8.67 | 282.49 | 204.02 | 2.432 | 8.75 | 279.95 |
| B DF2 --spec 4 | **294.03** | 244.36 | 2.286 | 7.88 | **282.86** | 269.45 | 2.210 | 7.93 | 294.25 | 196.00 | 2.299 | 7.93 | **290.38** |
| B DF2 --spec 3 | 292.43 | 243.23 | 2.094 | 7.26 | 280.40 | 196.78 | 2.010 | 7.27 | **295.42** | 298.65 | 2.094 | 7.20 | 289.42 |
| B DF2 --spec 2 | 257.66 | 242.69 | 1.674 | 6.56 | 254.36 | 210.03 | 1.653 | 6.57 | 264.33 | 211.13 | 1.688 | 6.47 | 258.78 |
| C MTP --spec 8 | 186.51 | 196.28 | 1.827 | 9.90 | 223.14 | 197.96 | 1.594 | 7.21 | 235.41 | 307.06 | 1.717 | 7.38 | 215.02 |
| D --spec 0 | 206.06 | 199.02 | 1.000 | 4.89 | 205.44 | 201.24 | 1.000 | 4.90 | 205.54 | 226.09 | 1.000 | 4.90 | 205.68 |

A brackets (c=1 mean): A1 276.14, A2 283.76 (+2.8% drift). Raw values for A: prose c1 274.51/287.39, code c1 278.63/274.22,
conv c1 275.29/289.68.

## Verdict: CONDITIONAL (shorter DF2 windows lead at c=1, but within drift)

- **c=1:** `--spec 4` (290.4) and `--spec 3` (289.4) beat the default `--spec 8` (280.0) by +3.7% / +3.4% on the prose+code+conv
  mean. Against A2 alone the lead is only +2.3% / +2.0%, so it is inside the A1->A2 drift. Best width per workload: prose
  s4, code s4, conv s3. Verify step ms rises with the window: 4.9 at s0, 6.6 at s2, 7.3 at s3, 7.9 at s4, 9.2 at s8. dl
  saturates: 1.67 at s2, 2.09 at s3, 2.29 at s4, 2.55 at s8. At s8, 8-wide windows cost +1.3 ms/step for +0.26 dl, which
  pays nothing back.
- **The "-51 tok/s prose verify tax" does not reproduce here:** DF2 s8 prose c=1 is +36% over `--spec 0` (281 vs 206).
- **Regressions flagged:** MTP is -33.6% on prose c=1 and -16.7% on conv c=1 vs A (dl 1.83 / 1.72). `--spec 2` is -8.3%
  on prose c=1 and -6.4% on conv c=1 vs A. `--spec 0` is -26.7% on prose and -27.2% on conv vs A. No DF2 s3/s4 arm
  regresses prose or conv c=1 vs A or MTP.
- **c=8 is inconclusive:** aggregates are bimodal. A's own code c=8 runs were 271 and 199, and conv c=8 swings 196-307
  across arms without a pattern. Two reps of 200 tokens can't resolve c=8; DF2 drafts little at c=8 anyway
  (`df2_busy_slots=8`). Don't decide c=8 from this receipt.
- **Next step:** a qualify cold ABBA of `--spec 4` vs `--spec 8` (and s3) at c=1 with more reps and 400 tokens, before
  any default flip. For the Neon adaptive draft-window controller: the sweet spot on this card is a 3-4 token window
  (dl ~2.1-2.3 at 7.3-7.9 ms/step).

Note: each arm's `arm_stats.json` `drafter_line` field is wrong. It came from the first match in a basalt engine log that
every run appends to (`~/.cache/basalt/<hash>/engine.log`). The MTP arm's own slice shows `basalt mtp: draft layer
loaded`. dl and verify ms are sliced by byte offset, so they are per call.
Unrelated: idle leftover nvcc/ninja processes from an 11 h old `optbot136-slot-reset` container build were present during
the run (0% CPU, load ~0.5).
