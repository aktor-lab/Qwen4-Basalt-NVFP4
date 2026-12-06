# RTX 5090 32 GB (`RTX 5090 box`) — Wave-5/6/7 `sm_120` Tier-1/Tier-2 parity-first screen, 2026-12-04

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Outcome: no candidate beats the champion `lane3/dflash2-wave6-full` (`4849207c8`). Nothing was promoted and no ABBA receipt was run.**

| Candidate (`private lab engine`) | Tier-1 parity (IDs, spec 0 / spec 8) | Tier-2 vs `4849207c8` | Verdict |
|---|---|---|---|
| `wave7/ka3b-hybrid-vram-tma-dispatch` `3075c5f2` | 1024/1024 / 1024/1024 | FAIL: c=1 396.89 (−6.9%), c=8 419.77 (−3.3%) | REJECT |
| `wave6/ka3b-tma-nvfp4-experts` `92d60d8e` | 1024/1024 / 1024/1024 | FAIL: c=1 389.97 (−8.5%), c=8 431.62 (−0.6%) | REJECT as standalone (lever already inside the champion as `d44b314396`) |
| `wave5/dflash2-carbon2-stack-sm120` `f13df5e2`, flags off / WHILE / adaptive | 1024/1024 / 1024/1024 in all six configs | within the 2% gate but no gain: c=1 421.3–424.2, c=8 427.3–428.8 (−0.3% to −1.8%) | REJECT (neutral, not a winner) |
| `f13df5e2` DDTree `df2_tree_nodes=9/12/16` | spec 8 aborts: `ERR verify: commit count out of range` after 2 tokens | not run | REJECT (correctness) |

Gate percentages above are against the published champion numbers (`direct+int8` c=1 426.25, c=8 434.22), as `fast_gate.py` was configured.

## Protocol

- Card: RTX 5090 32 GB, stock clocks, `--ple-io direct --kv int8` (two arms `--ple-io mapped`), 10,240 resident experts, `--max-running 8`, DFlash2 `--spec 8 --exp df2_max_t=8`.
- Tier-1: `fast_gate.py --tier 1 --parity-first`. Each mode is 4 solo `GEN` plus 4 held `BGEN` prompts × 128 greedy token IDs (1024 IDs) compared with the cached pinned-control oracle `ref-direct-int8-0-{short,batch}` (`9e738488`, spec 0). One cold engine session takes 5.7–13.1 s.
- Tier-2: `fast_gate.py --tier 2 --parity-first`, then the same warmed 8K sweep as the lane-3 final receipt (`bench_exact.py`, exact 8192 prompt tokens, code/prose/structured, c=1/4/8, 3 reps, 400 tokens). c=1 is the mean of per-workload median stream tok/s; c=4 and c=8 are the mean of per-workload median aggregate tok/s. A full sweep takes about 3.5 min, longer than the nominal 25 s Tier-2 budget, so that numbers are comparable with the champion receipt.
- Same-session controls bracket the candidates: champion at the start (A1, existing `RTX 5090 box` binary) and at the end (A2, rebuilt on the hub). Champion same-session mean: c=1 425.59, c=4 402.02, c=8 434.92.

## Throughput (tok/s)

| Arm | c=1 stream | c=4 agg | c=8 agg | vs champion (c1 / c4 / c8) | vs own control (c1 / c4 / c8) |
|---|---|---|---|---|---|
| 4849207c8 champion (RTX 5090 box build, A1) | 426.18 | 402.98 | 435.55 | +0.14% / +0.24% / +0.14% | — |
| 4849207c8 champion (hub deb13 build, A2) | 425.00 | 401.07 | 434.29 | -0.14% / -0.24% / -0.14% | — |
| 86e1b56d parent of candidates 1 and 2 | 391.53 | 386.76 | 424.96 | -8.00% / -3.80% / -2.29% | — |
| **3075c5f2 wave7 hybrid dispatch** | 396.89 | 379.60 | 419.77 | -6.74% / -5.58% / -3.48% | +1.37% / -1.85% / -1.22% |
| **92d60d8e wave6 TMA experts** | 389.97 | 392.01 | 431.62 | -8.37% / -2.49% / -0.76% | -0.40% / +1.36% / +1.57% |
| 7466b6e8 parent of candidate 3 | 424.97 | 396.18 | 429.03 | -0.15% / -1.45% / -1.35% | — |
| **f13df5e2 carbon2, flags off** | 424.03 | 397.24 | 428.06 | -0.37% / -1.19% / -1.58% | -0.22% / +0.27% / -0.23% |
| f13df5e2 `df2_while_rounds=8`, `--ple-io direct` (WHILE inert) | 421.30 | 396.53 | 427.98 | -1.01% / -1.37% / -1.60% | -0.64% / -0.18% / -0.02% |
| f13df5e2 `df2_while_rounds=8,ple_gpu_gather=1`, `--ple-io mapped` | 423.06 | 396.42 | 428.81 | -0.59% / -1.39% / -1.40% | -0.23% / -0.21% / +0.18% |
| f13df5e2 `df2_adaptive=1` | 424.10 | 396.01 | 427.97 | -0.35% / -1.49% / -1.60% | +0.02% / -0.31% / -0.02% |
| f13df5e2 `df2_adaptive=1,df2_busy_slots=8,df2_busy_window=1` | 422.00 | 396.01 | 427.28 | -0.84% / -1.49% / -1.76% | -0.48% / -0.31% / -0.18% |
| f13df5e2 WHILE + adaptive, `--ple-io mapped` | 424.15 | 399.18 | 427.72 | -0.34% / -0.71% / -1.66% | +0.03% / +0.49% / -0.08% |

"Own control" is the candidate's parent commit measured in this session (`86e1b56d` for candidates 1 and 2, `7466b6e8` for carbon2 flags-off, carbon2 flags-off for the opt-in configs). One sweep per arm; the two champion sweeps differ by 0.3%, so deltas under about 0.5% are noise.

## What the numbers say

- **Wave-7 hybrid (`3075c5f2`)**: over its parent the lever gives +1.4% at c=1 but loses 1.9% at c=4 and 1.2% at c=8. It is also 3.2% (c=4) and 2.7% (c=8) below its TMA sibling `92d60d8e`, so the hybrid does not retain the TMA batched gain it was meant to combine.
- **Wave-6 TMA (`92d60d8e`)**: over its parent −0.4% at c=1, +1.4% at c=4, +1.6% at c=8, which matches the RTX PRO 6000 box result. The branch sits on `86e1b56d`, so on its own it is 8% behind the champion at c=1; the champion already carries this commit.
- **Carbon2 (`f13df5e2`)**: with all flags off it equals its parent `7466b6e8`. The WHILE loop only engages with `--ple-io mapped` (with `direct` the engine logs `device PLE view unavailable` and the flag is inert); engaged, it is −0.2% at c=1. `df2_adaptive=1` with defaults and with the GB10 busy guard (`busy_slots=8, busy_window=1`) is within noise at c=8. The stack is based on wave-5, so it stays 1.4–1.8% below the champion at c=8.
- **DDTree**: every tree size tried (9, 12, 16) aborts the first tree window with `ERR verify: commit count out of range` (`trials/c2-tree*/wire.log`).

## Build and Tier-0

- Binaries were built once per commit on `RTX PRO 4500 box`, pinned to CCD1 (`--cpuset-cpus 6-11,18-23`, 12 GiB), inside a `debian:13` container with gcc 14.2 and CUDA 13.3.73 copied from `RTX 5090 box`. A native hub build needs `GLIBC_2.43` and does not run on `RTX 5090 box` (glibc 2.41). The container-built champion reproduces the `RTX 5090 box`-built one (425.00 / 434.29 vs 426.18 / 435.55), so the toolchain is equivalent.
- **The strict Tier-0 gate (0 spill, 0 stack frame) fails for every build, including the champion and both parents.** Upstream kernels that no candidate touches (sampler, dequant, `mul_mat_q`, `dm_peer_kernel`, …) already carry spills and stack frames: 783 violations across the full `3075c5f2` build log, 383 in the 18 objects rebuilt for the champion. Shared memory passes everywhere (max 48,128 B ≤ 101,376 B). `compile_stage.py stage` therefore wrote `tier0_passed: false` manifests for all binaries (`cas/*/manifest.json`).
- Because the strict gate cannot separate candidates, `tier0/tools/tier0_diff.py` compares each candidate with a control built by the same toolchain, over the objects rebuilt in both logs (`tier0/out/t0diff-*.json`):

| Candidate vs control | New kernels with stack or spill | of which with spills | Existing kernels made worse |
|---|---|---|---|
| `3075c5f2` vs `86e1b56d` | 67 | 37 | 8 |
| `92d60d8e` vs `86e1b56d` | 1 (8 B stack) | 0 | 8 |
| `f13df5e2` vs `4849207c8` | 6 | 1 | 8 (wave-5 vs wave-6 base, not the candidate's own change) |

  The 8 "worse" kernels for candidates 1 and 2 are `native_down_multi_kernel<6|7>` (spill 16→48 B, stack 8→16 B); the champion carries the same ones.
- Binaries were staged and run before the differential was complete, because the parent control build finished later. This is a deviation from "Tier-0 before staging".

## Artifacts

| Build | Commit | Binary SHA-256 |
|---|---|---|
| `wave7-hybrid` | `3075c5f22d294c154a6482ff12b87b0aa3fa69cc` | `79b5da3aa4848e2b39d1f17d4f9f8f01f68264d62c92542fe5f9fba6adedcecb` |
| `wave6-tma` | `92d60d8ee12ec93a1bc86b66a7672e8743283eb4` | `c4298b0e00cb68d7687c59502e9da6d5f5edb41fb373f508cb019038bb32518a` |
| `wave5-carbon2` | `f13df5e293cea0bc410b6c2227941a5a0218dd07` | `65454932e99c2effa9a178a569c92a8e8565d66e146064dec565c6f5afa5b92c` |
| `ctrl-wave6full` (hub rebuild) | `4849207c8c87c6ea02cdc9becf9b659561848569` | `ca3f8d9e60fafdaea7c2e3c82fac557596581a753c274a79fed43d2d2500ac1f` |
| `parent-clean` (Tier-0 control only) | `86e1b56dcbc184d3ed40f9cf67dc6c6f75a3c7af` | `3149880163f0ae79271183f3f8709e2852d80b54daa4ead7b135f103f97c2ccf` |

The queue entry for carbon2 lists artifact `a2a17a3e…`; no CAS store holding it was found on the hub or on `RTX 5090 box`, so it was rebuilt.

- `gates/` — `fast_gate.py` Tier-1 and Tier-2 JSON per arm. `speed/w67-*/` — receipts, server command lines, per-request rows. `trials/` — token IDs per parity cell. `perf_summary.json`, `deltas.json` — the table above. `harness/`, `tier0/` — scripts used.
