# RTX 5090 32 GB (`RTX 5090 box`) — `df2_row_cost` sweep and #1263 rebase `40b560297b` Tier-0/1/2 gate, 2026-12-04

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Outcome**

1. **`df2_row_cost` sweep on the champion `4849207c8c`: REJECT.** Every row-cost value is slower at c=1 than the champion's own setting `df2_solo_policy=0`; c=4 and c=8 do not move. Nothing promoted.
2. **#1263 rebase `40b560297b` (`private lab engine`, `rebase/qwen4-1263-dflash2-champions`): Tier-2 PASS, promoted to Tier-3.** Against the same-session champion it measures **c=1 609.60 (+43.4%), c=4 474.61 (+18.2%), c=8 525.50 (+21.1%)** tok/s with greedy token IDs identical to the upstream #1263 baseline `af7153c7` (1024/1024 at spec 0 and at spec 8).

**Caveat that Tier-3 must carry:** upstream #1263 itself (`af7153c7`) no longer reproduces the pinned `9e738488` oracle on the pack installed on `RTX 5090 box` (324/1024 prefix IDs; `conv` and `prose` differ at token 0). The rebase inherits this exactly. So the rebase is bit-identical to #1263, not to the old champion; the speed comparison uses the same prompts but the generated text differs. The cause (engine arithmetic in #1263, or a pack written by the pre-#1263 converter) was not investigated here.

| | c=1 stream | c=4 agg | c=8 agg | Parity |
|---|---|---|---|---|
| Before: champion `4849207c8c`, `df2_max_t=8,df2_solo_policy=0` (mean of 3 same-session sweeps) | 425.21 | 401.37 | 434.09 | 1024/1024 + 1024/1024 vs `9e738488` oracle |
| After: rebase `40b560297b`, same flags | **609.60** | **474.61** | **525.50** | 1024/1024 + 1024/1024 vs `af7153c7` |
| Delta | +43.4% | +18.2% | +21.1% | |

## Protocol

- Card: RTX 5090 32 GB, stock clocks, `--ple-io direct --kv int8`, 10,240 resident experts, `--max-running 8`, `--spec 8`, `--answer-room 0 --prompt-cache 0`, DFlash2 from the external directory `RadixArk--Qwen4-35B-A3B-Dflash2`.
- Throughput: `bench_exact.py`, exact 8192 prompt tokens, code / prose / structured, c=1, 4, 8, 3 reps, 400 tokens, one warmed server session per arm. c=1 is the mean of per-workload median stream tok/s; c=4 and c=8 are the mean of per-workload median aggregate tok/s. The three 8K prompt texts are byte-identical for the champion and the rebase arms.
- Parity: 4 solo `GEN` + 4 held `BGEN` prompts × 128 greedy token IDs (1024 IDs) per mode, one cold engine session per kind (`cell67.py`).
  - Part 1 uses `fast_gate.py` against the pinned oracle `ref-direct-int8-0-{short,batch}` (`9e738488`, spec 0).
  - Part 2 compares with the same-toolchain `af7153c7` build at spec 0 (`cmp_base.py`, `gates/r1263.parity_vs_base.json`), because the pinned oracle does not apply to #1263 (see caveat).
- One sweep per arm. The three champion sweeps span 0.6% at c=1 and 0.5% at c=8, so differences under about 0.6% are noise.
- The rebase arms run the server Python of their own commit (`serve/` from `40b560297b`, respectively `af7153c7`); the champion runs its own.

## Part 1 — `df2_row_cost` sweep on `4849207c8c`

`df2_row_cost` is only read when `df2_solo_policy > 0` and at most one slot is running (`qfn_session.cpp`, `own_window`). The champion is run with `df2_solo_policy=0`, where the flag is inert, so the sweep arms set `df2_solo_policy=1` (the engine default).

| Arm (installed binary `bins/wave6full`, sha256 `f05ee80f…`) | c=1 (code / prose / structured) | c=4 agg | c=8 agg | c=1 vs control | Parity spec 0 / spec 8 |
|---|---|---|---|---|---|
| control A1, `df2_solo_policy=0` | 426.81 (412.27 / 406.41 / 461.74) | 402.28 | 435.52 | — | 1024 / 1024 |
| `df2_row_cost=0.035` (default) | 396.02 (388.25 / 368.87 / 430.95) | 401.23 | 435.07 | −7.0% | 1024 / 1024 |
| `df2_row_cost=0.025` | 386.90 (380.73 / 367.48 / 412.48) | 401.21 | 434.32 | −9.1% | 1024 / 1024 |
| `df2_row_cost=0.020` | 381.62 (374.55 / 357.39 / 412.93) | 404.68 | 434.15 | −10.4% | 1024 / 1024 |
| `df2_row_cost=0.015` | 374.24 (363.59 / 353.96 / 405.17) | 400.42 | 434.15 | −12.1% | 1024 / 1024 |
| control A2, `df2_solo_policy=0` | 424.55 (411.55 / 403.65 / 458.45) | 401.54 | 433.59 | — | 1024 / 1024 |
| extra, c=1 only: `df2_row_cost=0.050` | 404.93 (401.41 / 387.73 / 425.65) | — | — | −4.9% | not run |
| extra, c=1 only: `df2_row_cost=0.080` | 416.69 (409.59 / 397.20 / 443.27) | — | — | −2.1% | not run |

- Control mean (A1, A2): c=1 425.68, c=4 401.91, c=8 434.56.
- c=1 falls monotonically as the row cost goes down, on all three workloads. No value reaches the `df2_solo_policy=0` control, including the two points above the default.
- c=4 and c=8 are unchanged (all within ±0.7% of control), as expected: the rule only applies with one running slot.
- In the 128-token parity cells the lowest row cost offers about twice as many draft rows for the same number accepted (`rc-0.015`: 82/240, 81/256, 88/264 accepted/offered on conv, prose, code; control: 76/118, 80/148, 86/164; struct is 113/123 vs 111/115). That is the measured reason for the loss: more verify rows per round, no more accepted tokens.
- Not run: the 800-token code check and a c=8 run of a "best candidate", because no value won at c=1.

## Part 2 — #1263 rebase `40b560297b`

### Tier-0 (hub, 0 s GPU)

- Built on `RTX PRO 4500 box`, pinned to CCD1 (`--cpuset-cpus 6-11,18-23`, 12 GiB), in the `debian:13` container with gcc 14.2 and CUDA 13.3.73, ccache on. Each commit has its own build directory, so the ptxas logs are complete (114 objects compared).
- `compile_stage.py check-ptxas`: max shared memory **48,128 B** for both builds (queue ceiling 48,128 B, Blackwell limit 101,376 B). The strict 0-spill / 0-stack rule fails for both, as for every build so far: 818 violations in the rebase, 817 in `af7153c7`.
- Differential vs `af7153c7` (`tier0/t0diff-rebase1263-vs-base-af7153c7.json`): 65 new kernels, 30 removed. **6 new kernels carry a stack frame or spill** — `q80p_rows_kernel<64,4>`, `<64,7>`, `q80p_screen_kernel<64,4>`, `<64,5>`, `<80,8>` (8 B stack, 8–16 spill instructions) and `native_gu_multi_kernel<40,false,128>` (8 B stack, no spill). **8 existing kernels are worse**: `native_down_multi_kernel<6|7>` in `dec_moe` and `iq_kernels` (spill 16→48 / 20→52 for `<6>`, stack 8→16 B for `<7>`). These are the same `native_down_multi` changes the champion `4849207c8c` already carries. `differential_passed` is therefore `false` by the tool's rule; the binary was run anyway because the affected kernels are inherited champion device code or belong to the opt-in q80p head.

### Arm A — Tier-1 parity (passed before any perf arm)

| Comparison (1024 IDs each) | Result |
|---|---|
| rebase spec 0 vs `af7153c7` spec 0 | 1024/1024 |
| rebase spec 8, `--dflash2`, `df2_max_t=8,df2_solo_policy=0` vs `af7153c7` spec 0 | 1024/1024 |
| rebase spec 8, `df2_max_t=40` | 1024/1024 |
| rebase spec 8, `df2_max_t=8,q80p_2048=1` | 1024/1024 |
| rebase spec 8, `a3b_down_stream_min=1` | 1024/1024 |
| rebase spec 8, `a3b_down_stream_min=1000000` | 1024/1024 |
| `af7153c7` spec 8 (its own MTP) vs `af7153c7` spec 0 | 1024/1024 |
| `af7153c7` spec 0 vs pinned `9e738488` oracle | **324/1024 prefix IDs** (`struct` matches; `conv`, `prose` differ at token 0; `code` at 53 solo / 15 batched) |
| rebase spec 0 vs pinned `9e738488` oracle | 324/1024, same cells and positions as `af7153c7` |

A one-question HTTP check per arm ("capital of France") returned "The capital of France is Paris." on every rebase and baseline arm (`speed/*/sanity.json`). That shows the engine answers coherently; it is not a quality evaluation.

### Arms B, C, D — throughput (tok/s)

| Arm | c=1 (code / prose / structured) | c=4 agg | c=8 agg | vs champion (c1 / c4 / c8) | vs Arm B (c1 / c4 / c8) | Peak VRAM |
|---|---|---|---|---|---|---|
| champion `4849207c8c`, mean of A1, A2, A3 | 425.21 | 401.37 | 434.09 | — | — | 21,316 MiB |
| champion A3 (closing control of Part 2) | 424.28 (411.89 / 399.61 / 461.35) | 400.29 | 433.16 | | | 21,308 MiB |
| upstream `af7153c7`, `--spec 8` (its MTP, no `--dflash2`) | 435.67 (437.32 / 396.77 / 472.93) | 420.80 | 513.55 | +2.5% / +4.8% / +18.3% | | 20,650 MiB |
| **B: rebase, `df2_max_t=8,df2_solo_policy=0`** | **609.60** (572.72 / 532.79 / 723.29) | **474.61** | **525.50** | **+43.4% / +18.2% / +21.1%** | — | 21,390 MiB |
| B: rebase, `df2_max_t=40,df2_solo_policy=0` | 609.12 (564.97 / 535.27 / 727.13) | 488.23 | 549.73 | +43.3% / +21.6% / +26.6% | −0.1% / +2.9% / +4.6% | 21,546 MiB |
| C: B (t=8) + `q80p_2048=1` | 612.83 (571.48 / 538.61 / 728.40) | 474.78 | 524.75 | +44.1% / +18.3% / +20.9% | +0.5% / 0.0% / −0.1% | 21,278 MiB |
| D: B (t=8) + `a3b_down_stream_min=1` | 588.71 (545.77 / 511.72 / 708.64) | 473.86 | 525.86 | +38.5% / +18.1% / +21.1% | −3.4% / −0.2% / +0.1% | 21,274 MiB |
| D: B (t=8) + `a3b_down_stream_min=1000000` | 604.79 (570.44 / 521.94 / 721.99) | 477.83 | 524.34 | +42.2% / +19.1% / +20.8% | −0.8% / +0.7% / −0.2% | 21,278 MiB |

Arm B is the default `a3b_down_stream_min=65`.

### What the numbers say

- **The rebase is faster than the champion at every concurrency**, with the same 8K prompts and under 21.6 GiB. Over upstream #1263 with its own MTP drafter, our DFlash2 engine adds +39.9% at c=1, +12.8% at c=4 and +2.3% at c=8; the c=8 gain over the old champion therefore comes almost entirely from #1263 (513.55 without our engine).
- **`df2_max_t=40`** leaves c=1 unchanged and is higher at c=4 (+2.9%) and c=8 (+4.6%), but its per-workload cells are spread (c=8: 539.53 / 528.51 / 581.14; c=4: 494.52 / 463.26 / 506.90, with prose below t=8's 467.85). One sweep is not enough to make it the default; it needs repeats.
- **`q80p_2048=1`** is within noise of Arm B on this card (+0.5% c=1). No measurable gain or loss.
- **`a3b_down_stream_min=1`** (always stream) costs 3.4% at c=1 and nothing at c=4/c=8. **`=1000000`** (never stream) is within noise of the default. The default 65 stays.
- c=1 draft acceptance per round is not higher on the rebase (example server lines: 54% accepted, draft length 2.8 on the rebase; 63%, 2.9 on the champion), so the c=1 gain comes from time per round, not from more accepted tokens. This is read from single log lines, not profiled.

## Artifacts

| Build | Commit | Binary SHA-256 |
|---|---|---|
| `rebase1263` (hub deb13 build) | `40b560297b5a9730c86497d266a8801aacdb2d17` | `71268e7c1699703c7a219037306ca3ef7fd82397d43a3535e3583e77e5f92a85` |
| `base-af7153c7` (hub deb13 build) | `af7153c7a74427d1bcf4e1987166cdaafa551a76` | `af251082c4149c894c0deb313d417af01a8e1b8eeb06db2045e3654f396cc93a` |
| champion (installed on `RTX 5090 box`) | `4849207c8c87c6ea02cdc9becf9b659561848569` | `f05ee80f1a484c2fb4dd09e8558cd34e1192af382046cc2d7406b31c595e13f9` |

The queue entry lists artifact `a05e4328…` for the rebase; that is the RTX PRO 6000 box build. The binary measured here is the hub container build above.

- `perf_summary.json` — every throughput arm with per-workload cells. `gates/` — `fast_gate.py` Tier-1/Tier-2 JSON for Part 1, per-arm perf JSON and `r1263.parity_vs_base.json` for Part 2. `gates/r1263.tier1.json` is the expected FAIL of the rebase against the old oracle.
- `speed/i4-*/` — receipts, server command lines, per-request rows, sanity answers. `trials/` — token IDs and engine command per parity cell. `raw-logs.tar.gz` (not published) — server, engine and wire logs.
- `tier0/` — build scripts, ptxas summaries, differential. `harness/` — scripts and driver logs.
