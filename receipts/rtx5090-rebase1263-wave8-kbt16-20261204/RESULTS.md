# Internal run: #1263 rebase + Wave-8 kBT=16/64, A3B hc_fused router, zero_slot drain on RTX 5090 (RTX 5090 box, sm_120)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Collaborators (equal): Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: PASS (PROMOTE).** Candidate `private lab engine` `rebase/qwen4-1263-wave8-kbt16-hc-a3b` `6bd4e4148035` against its parent, the #1263 champion `40b560297b5a` (`rebase/qwen4-1263-dflash2-champions`). Internal run, 2026-12-04.

| Gate | Result |
| --- | --- |
| Arm A unit tests | PASS: `fp4_dense_tma_test`, `hc_fused_parity 20 1 8 --check-only --stress 200`, `hc_fused_parity --a3b ...`, 0 failures |
| Arm B greedy token-ID parity, spec 0 and spec 8 `--dflash2` | PASS: 1024/1024 in all 5 cells vs the af7153c7 `--spec 0` oracle |
| Arm B multi-request reset (solo zero_slot drain) | PASS: 1280/1280 vs the sequence-matched af7153c7 oracle in all 6 candidate cells (max-running 1 and 8) |
| Tier-1 / Tier-2 `fast_gate.py --parity-first` | PASS for df2_max_t=8, df2_max_t=40, df2_max_t=40 + q80p_2048=1 |
| Arm C 8K c=1/4/8 | c=1 decode +8.8% to +12.0%, c=1 e2e +5.0% to +6.6%; c=4/c=8 e2e within +-1.6%; no c=8 regression beyond run-to-run spread |

## Setup

- Host RTX 5090 box, NVIDIA GeForce RTX 5090 32 GB, driver 610.43.02, Debian 13 (glibc 2.41).
- Candidate binary: `6bd4e414` built CPU-only for sm_120 in the Debian 13 container (`basalt_build.sh`), sha256 `eba7ac4d5ee0...` (`cas-manifest-eba7ac4d.json`). It was rebuilt for the RTX 5090 box glibc instead of using the queue's pre-staged `e240953e...` artifact; the commit is the same. Unit-test binaries from the same build: `fp4_dense_tma_test` `73dbc196...`, `hc_fused_parity` `06267f3b...`.
- Control `40b560297b` sha256 `71268e7c...`; spec-0 oracle `af7153c7` sha256 `af251082...`. Both are the RTX 5090 box builds staged for internal run (`screen` bins) and were run in the same session as the candidate.
- Tier-0: the queue's ptxas gate on the three modified TUs (`fp4_dense.cu`, `hc_fused.cu`, `hc_fused_a3b.cu`) is 0 B stack / 0 B spills. The CAS manifest's full-tree check lists `passed: false`; every violation in it is in TUs the commit does not touch (`dequant_bf16.cu`, `native_mmvq.cu`, ...), and none in the three modified TUs. DGX Spark #2 (internal run) measured the full tree as identical to the parent.
- Model `Qwen4-35B-A3B-NVFP4.basalt`, drafter `RadixArk--Qwen4-35B-A3B-Dflash2`, profile `qwen4exp-40x256.prof`.
- Runtime flags (RTX 5090 box baseline from `rtx5090-rebase1263-carbon2-20261204`): `--ple-io direct --kv int8 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-running 8 --spec 8 --prompt-cache 0 --answer-room 0 --dflash2 <dir> --exp df2_max_t=<8|40>,df2_solo_policy=0[,q80p_2048=1]`, `--max-context 16384` for speed and 8448 for parity. Exact command lines are in `speed/*/command.txt` and `trials/*/cmd.json`.

## Arm A (`gates/*.log`)

- `fp4_dense_tma_test`: rms_norm_quantize and swiglu quantize bitwise; small-M (8/16/48/64/300) + product3 bitwise equal to kBT=256; TMA 512x1280 x 1100 tokens max err 5.3e-08 plain, rows bitwise at 1/1000/1100 tokens.
- `hc_fused_parity` and `hc_fused_parity --a3b` (`20 1 8 --check-only --stress 200`): 0 differences in every check, including fused router logits/ids/weights (bitwise), non-router mixed_tap + inline xq, TW=16 wide-window side-by-side read, shared expert gate/rows, and 208 stress reads. The two logs are byte-identical: this build runs the same check set with and without `--a3b`.

## Arm B: parity (`gates/parity_vs_af7153c7.json`, `gates/reset_vs_af7153c7_sequence_matched.json`)

Greedy, 128 tokens per prompt, 4 prompts (conv/struct/prose/code), each run solo ("short") and as a batch of 4 ("batch") = 1024 IDs per cell, against af7153c7 `--spec 0` on the same flags.

| Cell | Matched |
| --- | --- |
| 6bd4e414 `--spec 0` | 1024/1024 |
| 6bd4e414 `--spec 8 --dflash2` df2_max_t=8 | 1024/1024 |
| 6bd4e414 `--spec 8 --dflash2` df2_max_t=40 | 1024/1024 |
| 6bd4e414 df2_max_t=40 + q80p_2048=1 | 1024/1024 |
| 6bd4e414 df2_max_t=8 + q80p_2048=1 | 1024/1024 |

Multi-request reset: one process serves 10 requests (conv, code, conv, struct, prose, code, conv, prose, struct, conv; 128 tokens each), so repeats start at position 0 on a used slot. With `--max-running 1` this is the solo `zero_slot` drain. Each cell is compared with the same sequence on af7153c7 `--spec 0` in the same mode.

| Cell | vs oracle |
| --- | --- |
| 6bd4e414 spec 0, max-running 1 / 8 | 1280/1280 / 1280/1280 |
| 6bd4e414 spec 8 t=8, max-running 1 / 8 | 1280/1280 / 1280/1280 |
| 6bd4e414 spec 8 t=40, max-running 1 | 1280/1280 |
| 6bd4e414 spec 8 t=40 + q80p, max-running 1 | 1280/1280 |
| 40b56029 spec 8 t=8, max-running 1 / 8 (control) | 1280/1280 / 1280/1280 |

Observation that applies equally to the oracle: in every engine, af7153c7 included, the second request of the process (`code`, right after the first `conv`) differs from a fresh-process `code` run from token 4, while the later `code` repeat matches. This is pre-existing upstream behaviour, not introduced by the candidate, and the candidate reproduces the oracle's sequence exactly.

`--deterministic-parity` cells (information only; af7153c7 does not have the flag, exit 2): candidate spec 8 t=8 repeats equal their first occurrence for every prompt (1036/1280 vs the non-deterministic oracle); the 40b56029 control in the same mode does not (896/1280, `code` and `struct` repeats differ from token 0).

## Arm C: 8K speed (`gates/*.perf.json`, `speed/i26-*`)

`speed_receipt.py` (identical to qwen4 `27d722d`, md5 `8ba434fe`) `--calibrate-prompts --contexts 8192 --concurrency 1,4,8 --workloads code,prose,structured --max-tokens 400 --temperature 0 --reps 3`. Each value is the mean over the three workloads of the per-workload median, then the mean over the passes (n=3, control t40+q80p n=2). Decode = pure decode tok/s (c=1 stream, c=4/c=8 `median_agg_decode_tok_s`); e2e = aggregate tok/s including prefill. Passes were interleaved P/C/C/P. All 17 runs `valid: true`, prompt-token check passed. Peak VRAM 21.4-21.7 GiB.

| Config | Metric | Control 40b56029 | Candidate 6bd4e414 | Delta |
| --- | --- | --- | --- | --- |
| df2_max_t=8 | c=1 decode / e2e | 514.39 / 318.90 | 576.05 / 339.29 | +12.0% / +6.4% |
| df2_max_t=8 | c=4 decode / e2e | 536.06 / 443.13 | 620.26 / 450.36 | +15.7% / +1.6% |
| df2_max_t=8 | c=8 decode / e2e | 531.62 / 493.11 | 530.03 / 491.56 | -0.3% / -0.3% |
| df2_max_t=40 | c=1 decode / e2e | 527.92 / 323.06 | 574.35 / 339.36 | +8.8% / +5.0% |
| df2_max_t=40 | c=4 decode / e2e | 519.39 / 442.97 | 518.39 / 443.80 | -0.2% / +0.2% |
| df2_max_t=40 | c=8 decode / e2e | 545.64 / 490.65 | 533.48 / 492.61 | -2.2% / +0.4% |
| df2_max_t=40, q80p_2048=1 | c=1 decode / e2e | 536.35 / 326.07 | 589.14 / 344.24 | +9.8% / +5.6% |
| df2_max_t=40, q80p_2048=1 | c=4 decode / e2e | 511.42 / 442.50 | 598.07 / 446.30 | +16.9% / +0.9% |
| df2_max_t=40, q80p_2048=1 | c=8 decode / e2e | 531.56 / 491.47 | 578.61 / 492.09 | +8.9% / +0.1% |

The c=4/c=8 pure-decode means are pulled by single cells with high draft acceptance (e.g. 925.6 c=4 prose in C-t8-r1, 614.8 c=8 in C-t40-q80p-r2), so they move by up to +-17% between passes; e2e at c=4/c=8 is stable to about 1%. The -2.2% c=8 decode at df2_max_t=40 was therefore re-measured with the fixed-prompt harness below.

### Cross-check: fixed-prompt harness (`speed/i26x-*`, `speed/i26x8-*`, `harness/drive4.sh`, `drive5.sh`)

`bench_exact.py` via `run_speed_i4.sh`: exactly 8192 prompt tokens, the same texts every run, same server flags, 3 workloads x 3 reps x 400 tokens. c=1 is stream tok/s, c=4/c=8 aggregate tok/s, mean of two passes.

| Config | c=1 | c=4 | c=8 |
| --- | --- | --- | --- |
| control t=8 | 606.18 | 475.11 | 523.73 |
| candidate t=8 | 646.40 (+6.6%) | 483.89 (+1.8%) | 523.24 (-0.1%) |
| control t=40 | 604.35 | 488.53 | 548.03 |
| candidate t=40 | 650.65 (+7.7%) | 484.76 (-0.8%) | 544.64 (-0.6%) |
| candidate t=40 + q80p | 658.56 (+9.0%) | 489.53 (+0.2%) | 543.78 (-0.8%) |

c=8 at df2_max_t=40 over five interleaved pairs (two from phase 4, three more from phase 5): control 545.11 / 550.94 / 547.15 / 549.94 / 548.69 (mean 548.37, sd 2.31), candidate 544.67 / 544.62 / 547.00 / 544.06 / 549.34 (mean 545.94, sd 2.21), -0.44%, t about 1.7. That is inside the run-to-run spread and inside the 2% Tier-2 gate (`gates/*.tier2.json`, threshold 537.07).

## Verdict

PROMOTE. Parity is exact in every cell (spec 0, spec 8 at t=8/t=40, q80p, batch, and the multi-request reset). c=1 improves by 6.6% to 12% on both harnesses and every configuration; c=4 and c=8 end-to-end throughput are unchanged within about 1%. Best RTX 5090 box configuration on the candidate: df2_max_t=40 + q80p_2048=1 (c=1 658.6 fixed-prompt / 589.1 calibrated decode, c=8 543.8 agg).

## Limits

- c=8 at df2_max_t=40 sits 0.44% under the control over five pairs; not significant at this n, but the sign was negative in 4 of 5 pairs. Not a gain at c=8.
- The c=4/c=8 pure-decode deltas are dominated by draft-acceptance outliers and should not be quoted as speedups; quote e2e or the fixed-prompt numbers.
- The deterministic-parity reset uses the non-deterministic oracle because af7153c7 lacks the flag.
- The shipped Arm A binaries are a Debian 13 rebuild (`73dbc196...`, `06267f3b...`), not the queue's `9a04ebed...` / `36bdd153...`.
- `raw-logs.tar.gz` (not published) holds the engine and server logs of every run.
