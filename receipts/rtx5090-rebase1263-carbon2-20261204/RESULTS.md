# RTX 5090 32 GB (`RTX 5090 box`) — Carbon #2 WHILE loop + DDTree port `60b5cf6c73` Tier-0/1/2 gate, 2026-12-04

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Outcome: REJECT (no winner).** `60b5cf6c73` (`private lab engine`, `rebase/qwen4-1263-carbon2-while-ddtree`) does not beat its parent, the champion `40b560297b`, with any of the new flags on the RTX 5090. Nothing promoted.

- **Flags off (Arm A):** token IDs identical to `af7153c7` (1024/1024 at spec 0 and spec 8) and the same speed as the champion: c=1 609.19, c=4 477.94, c=8 526.49 tok/s against a same-session champion mean of 607.11 / 478.80 / 525.73. The commit is safe as a base.
- **WHILE loop + PLE GPU gather (Arm B):** parity 1024/1024 with `--ple-io mapped`, `ram` and `direct`; speed is inside the noise of the champion or slightly below (mapped, mean of 2: 603.63 / 474.19 / 525.30 = −0.6% / −1.0% / −0.1%). With `--ple-io direct` the flags are inert.
- **DDTree (Arm C):** aborts on the first tree window with `ERR verify: commit count out of range`, on the engine wire and over HTTP. This is the same failure the wave-6/7 screen saw on `f13df5e2`; the port did not fix it.
- **Adaptive concurrency (Arm D):** parity 1024/1024; no gain at c=1, 4 or 8 with `df2_max_t=40` (mean of 2: 602.78 / 483.81 / 547.66 vs champion t=40 607.83 / 485.12 / 546.78) or with `df2_max_t=8`.
- **Arm E (combination):** not run, because no single arm won.

## Protocol

- Card: RTX 5090 32 GB, stock clocks, `--kv int8`, `--ple-io direct` unless the arm names another mode, 10,240 resident experts, `--max-running 8`, `--spec 8`, `--answer-room 0 --prompt-cache 0`, `--dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`, every arm with `--exp df2_solo_policy=0`. Peak VRAM 21,276–21,548 MiB across all arms.
- Throughput: `bench_exact.py`, exact 8192 prompt tokens, code / prose / structured, c=1, 4, 8, 3 reps, 400 tokens, one warmed server session per arm. c=1 is the mean of per-workload median stream tok/s; c=4 and c=8 are the mean of per-workload median aggregate tok/s. Same prompt texts and harness as internal run (`rtx5090-rebase1263-rowcost-20261204`).
- Parity: 4 solo `GEN` + 4 held `BGEN` prompts × 128 greedy token IDs (1024 IDs) per configuration, one cold engine session per kind, compared with the cached `af7153c7` spec-0 oracle from internal run (`parity_i8.py`, `cmp_i8.py`). Every arm's parity cells ran before its timing.
- Controls: the champion binary `40b560297b` (sha256 `71268e7c…`, already on `RTX 5090 box`) was timed in the same session, three times at `df2_max_t=8` (start, middle, end) and twice at `df2_max_t=40`. The three t=8 controls span 0.7% at c=1, 0.8% at c=4 and 0.4% at c=8; the two t=40 controls differ by 0.4% / 1.0% / 1.1%. Differences below about 1% are noise.
- `--deterministic-parity` was **not** passed. The flag restricts the engine to one request with a fixed draft width, so it cannot serve the held-batch cells or c=4/c=8, and the cached oracle and the internal run champion numbers were taken without it.
- `fast_gate.py` Tier-1 and Tier-2 (`--parity-first`, 2% regression limit, thresholds = same-session champion mean) were run over the same cells and receipts for Arms A, B and D (`gates/*.tier{1,2}.json`). All return PASS; Tier-2 PASS means "parity holds and not more than 2% slower", it does not mean faster.

## Tier-0 (hub, 0 s GPU)

- Ancestry: `60b5cf6c73` is one commit on top of `40b560297b`; `a4325592` is not an ancestor.
- Built on `RTX PRO 4500 box`, pinned to CCD1 (`--cpuset-cpus 6-11,18-23`, 12 GiB), in the `debian:13` container (gcc 14.2, CUDA 13.3.73, ccache on, own build directory): `basalt`, `native_grouped_parity`, `q80_vhead_parity`. 7 min 48 s. No build ran on `CPU host` or `RTX 5090 box`.
- `compile_stage.py check-ptxas` on the whole build: max shared memory **48,128 B** (limit 101,376 B). The strict 0-spill / 0-stack rule fails with **818 violations, the same count as the parent** (`tier0/ptxas-summary.jsonl`). The queue card's "36 kernel entries, 0 B stack, 0 B spills, max 8192 B" does not describe the whole binary.
- Differential against the parent build (`tier0/t0diff-c2wd-vs-rebase1263.json`, 115 objects): **11 new kernels, none with a stack frame or spill; no existing kernel is worse.** `differential_passed: true`.
- Kernel tests on the 5090: `q80_vhead_parity` OK. `native_grouped_parity` exits 2 at `Q8_0/IQ4_XS plan: 7 entries > cap 4`; the parent's own build of the test exits the same way at the same line (`gates/parent-40b56.native_grouped_parity.log`), and the commit does not touch the test or `src/kernels`. Every case printed before the exit is bitwise equal. Inherited, not caused by this commit.

## Parity (1024 IDs each, vs `af7153c7` spec 0)

| Configuration (`60b5cf6c73`, all with `df2_solo_policy=0`) | `--ple-io` | Result |
|---|---|---|
| A: spec 0 | direct | 1024/1024 |
| A: spec 8, `df2_max_t=8` | direct / mapped / ram | 1024/1024 each |
| A: spec 8, `df2_max_t=40` | direct | 1024/1024 |
| B: `df2_while_rounds=8,ple_gpu_gather=1` | mapped / ram / direct | 1024/1024 each |
| B split: `df2_while_rounds=8` only; `ple_gpu_gather=1` only | mapped | 1024/1024 each |
| C: `df2_tree_nodes=12,df2_tree_min_p=0.04` | direct | **abort** after 1 token: `ERR verify: commit count out of range` |
| D: `df2_adaptive=1,df2_row_budget=32,df2_busy_slots=24,df2_busy_window=2`, `df2_max_t=40` and `=8` | direct | 1024/1024 each |

The WHILE graph is captured only with `mapped` or `ram` (`captured DFlash2 WHILE graph for T=8`). With `direct` the engine logs `device PLE view unavailable: device PLE view requires --ple-io mapped or --ple-io ram` and both flags do nothing. In the solo parity cells the draft counters change when WHILE is on (conv 68 accepted / 119 offered vs 69 / 115 with flags off), so the path does run.

## Throughput (tok/s, 8K)

Champion `40b560297b`, same session:

| Control | c=1 (code / prose / structured) | c=4 agg | c=8 agg |
|---|---|---|---|
| t=8, run 1 | 608.79 (571.63 / 528.41 / 726.32) | 480.88 | 526.83 |
| t=8, run 2 | 604.32 (570.73 / 524.83 / 717.40) | 478.54 | 525.00 |
| t=8, run 3 | 608.21 (569.79 / 531.66 / 723.18) | 476.99 | 525.37 |
| **t=8 mean** | **607.11** | **478.80** | **525.73** |
| t=40, run 1 | 606.61 (569.57 / 535.87 / 714.39) | 482.72 | 549.69 |
| t=40, run 2 | 609.05 (568.75 / 535.34 / 723.05) | 487.51 | 543.86 |
| **t=40 mean** | **607.83** | **485.12** | **546.78** |

Candidate `60b5cf6c73` (sha256 `d44aac04…`). Deltas are against the champion mean at the same `df2_max_t`.

| Arm | `--ple-io` | c=1 (code / prose / structured) | c=4 agg | c=8 agg | Delta c1 / c4 / c8 |
|---|---|---|---|---|---|
| A: flags off, t=8 | direct | 609.19 (570.94 / 537.39 / 719.24) | 477.94 | 526.49 | +0.3% / −0.2% / +0.1% |
| A: flags off, t=8 | mapped | 605.75 (566.23 / 532.09 / 718.93) | 477.73 | 525.44 | −0.2% / −0.2% / −0.1% |
| A: flags off, t=8 | ram | 608.68 (570.28 / 534.58 / 721.19) | 474.06 | 526.26 | +0.3% / −1.0% / +0.1% |
| A: flags off, t=40, run 1 | direct | 606.35 (565.93 / 535.39 / 717.72) | 487.04 | 544.75 | −0.2% / +0.4% / −0.4% |
| A: flags off, t=40, run 2 | direct | 606.36 (569.06 / 538.31 / 711.70) | 487.50 | 544.54 | −0.2% / +0.5% / −0.4% |
| B: WHILE 8 + gather, run 1 | mapped | 603.26 (565.38 / 525.99 / 718.41) | 474.29 | 524.44 | −0.6% / −0.9% / −0.2% |
| B: WHILE 8 + gather, run 2 | mapped | 604.00 (564.90 / 530.42 / 716.67) | 474.09 | 526.16 | −0.5% / −1.0% / +0.1% |
| B: WHILE 8 + gather | ram | 606.99 (567.77 / 529.22 / 723.99) | 474.66 | 524.69 | 0.0% / −0.9% / −0.2% |
| B: WHILE 8 + gather (inert) | direct | 605.08 (568.41 / 525.31 / 721.51) | 474.31 | 524.38 | −0.3% / −0.9% / −0.3% |
| B split: WHILE 8 only | mapped | 605.33 (566.51 / 530.62 / 718.86) | 473.53 | 524.13 | −0.3% / −1.1% / −0.3% |
| B split: gather only | mapped | 605.11 (564.89 / 529.24 / 721.20) | 473.75 | 523.93 | −0.3% / −1.1% / −0.3% |
| C: DDTree 12 nodes | direct | abort on the first request | — | — | — |
| D: adaptive, t=40, run 1 | direct | 606.30 (560.31 / 536.73 / 721.86) | 483.48 | 545.87 | −0.3% / −0.3% / −0.2% |
| D: adaptive, t=40, run 2 | direct | 599.26 (552.22 / 524.99 / 720.56) | 484.13 | 549.45 | −1.4% / −0.2% / +0.5% |
| D: adaptive, t=8 | direct | 608.38 (570.08 / 534.21 / 720.85) | 476.68 | 525.72 | +0.2% / −0.4% / 0.0% |

Arm D per workload (code / prose / structured aggregate tok/s):

| | c=4 | c=8 |
|---|---|---|
| champion t=40, run 1 | 477.90 / 465.17 / 505.09 | 540.18 / 528.00 / 580.88 |
| champion t=40, run 2 | 477.01 / 478.08 / 507.44 | 538.58 / 527.33 / 565.66 |
| D adaptive t=40, run 1 | 479.14 / 465.85 / 505.46 | 540.57 / 531.52 / 565.51 |
| D adaptive t=40, run 2 | 477.59 / 467.02 / 507.77 | 539.98 / 543.69 / 564.69 |
| D adaptive t=8 | 472.72 / 477.59 / 479.72 | 528.17 / 525.41 / 523.59 |

### What the numbers say

- **No arm is faster than the champion beyond noise.** The largest positive delta of any configuration is +0.5%, inside the control spread.
- **WHILE + gather costs nothing measurable at c=8 and is 0.5–0.6% below the champion at c=1 with `mapped`** (two runs agree: 603.26, 604.00; the control range is 604.32–608.79). The c=4 value of about 474 also appears with flags off (`ram`: 474.06) and in the direct arm where the flags are inert, so it is the low mode of the c=4 measurement, not an effect of the flags.
- **Adaptive concurrency does nothing at `--max-running 8`.** `df2_busy_slots=24` can never be reached with 8 slots. One prose cell at c=8 is higher in run 2 (543.69 vs 527–532 elsewhere) and c=1 is lower in the same run (599.26); neither repeats in run 1.
- **`df2_max_t=40` vs `8` on this binary and on the champion:** c=8 +3.4% to +4.0%, c=4 +1.3% to +2.0%, c=1 unchanged. This repeats the internal run observation and is independent of the new commit.
- One HTTP question per arm ("capital of France") returned "The capital of France is Paris." in all 20 arms that ran; the DDTree arm returned the engine error instead (`speed/*/sanity.json`).

## DDTree diagnostic (not part of the gated artifact)

The abort has a visible cause in `qfn_solo.cpp`: `solo_window` stores the number of kept rows in `*r.tree_accepted`, while the serve loop (`session_engine.cpp`, `accept_drafts`) and the dense engine (`session.cpp`, `*r.tree_accepted = L - 1`) treat the value as the number of accepted drafts and commit one row more. To test this, an uncommitted one-line variant (`treefix-diag.patch`, `tree_keep - 1`) was built on the hub (sha256 `5d71c5c4…`):

| `60b5cf6c73` + one-line fix, DDTree 12 nodes | Result |
|---|---|
| parity, `--ple-io direct` | no abort; **849/1024** (solo `conv` differs at token 77, solo `code` at token 4; the 4 batched cells match) |
| parity, `--ple-io mapped` | **556/1024** (all 4 solo cells differ, at tokens 14, 22, 4, 4; batched cells match) |
| 8K c=1 | 422.87 (406.70 / 351.75 / 510.17), **−30.3%** vs the champion |

So the off-by-one explains the abort, but with it removed the tree path still produces different greedy tokens and is slower. DDTree needs a correctness fix in the tree verify / compaction path before it can be gated again. The cause of the divergence was not investigated here. The patch was not pushed to any engine repository.

## Artifacts

| Build | Commit | Binary SHA-256 |
|---|---|---|
| candidate `c2wd` (hub deb13 build) | `60b5cf6c73c79376f404d514e1f64e85408dc11c` | `d44aac04e89dfbf7ce2337c19b3011569208dc757204ebe627b7d68a049d105c` |
| champion (already on `RTX 5090 box`) | `40b560297b5a9730c86497d266a8801aacdb2d17` | `71268e7c1699703c7a219037306ca3ef7fd82397d43a3535e3583e77e5f92a85` |
| DDTree diagnostic `c2wd-treefix` | `60b5cf6c73` + `treefix-diag.patch` | `5d71c5c4e47b50a4845ea97200667efdc80eccffe0e1a8c6bea3abde6114c7e7` |

The queue card lists artifact `343f4f59…` for the candidate; that is another host's build. The binary measured here is the hub container build above.

- `perf_summary.json` — every throughput arm with per-workload cells. `gates/` — `fast_gate.py` Tier-1/Tier-2 JSON, per-arm perf JSON, `parity_vs_af7153c7.json`, kernel test logs.
- `speed/i8-*/` — receipts, server command lines, per-request rows, sanity answers. `trials/` — token IDs and engine command per parity cell. `raw-logs.tar.gz` (not published) — server, engine and wire logs.
- `tier0/` — build scripts, ptxas summary, differential, CAS manifest summary. `harness/` — scripts and driver logs (the cell runner `cell67.py` and `run_speed_i4.sh` are the unchanged internal run files in `rtx5090-rebase1263-rowcost-20261204/harness/`).
