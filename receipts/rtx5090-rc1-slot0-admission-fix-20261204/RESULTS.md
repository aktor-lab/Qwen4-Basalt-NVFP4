# RTX 5090 RC1 slot-0 deferred-commit drain fix (`d77c9e3c` vs `4e74c440`): Internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators are Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: HOLD. Not promoted to RTX PRO 6000 box.** The fix removes the internal run slot-0 corruption on sm_120. Fixture 0 now gives 128/128 identical IDs at c=8 slot 0, at c=1 and at c=8 reversed slot 7, in both spec 0 and DFlash2. On RC1 the same check matched only 3/128 positions, so 125 of 128 differed. Plain decode does not regress at c=1/8/16/32. However, the same-toolchain cold ABBA shows **DFlash2 c=1 at 8K down 10.89%** (spreads 0.82% / 1.01%). Draft acceptance falls on every 8K request that follows a slot reset. The greedy output stays exact, so this is a speed regression in DFlash2 serving, not a quality change.

## Build, CTest and Tier-0 (RTX 5090 box, sm_120a)

- Source: `private lab engine` branch `fix/qwen4-rc1-slot0-admission-parity`, `d77c9e3c4ada6f3f6efa464d5132da921ee582e6` on parent `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`. Host-only diff: 7 files, 0 `.cu` files. Built unmodified.
- Toolchain: CUDA 13.3 `nvcc`, GCC 14.2, Ninja, `-DCMAKE_CUDA_ARCHITECTURES=120a-real -DBASALT_MODELS=qwen4exp`, `CUDAFLAGS=-Xptxas=-v`. ccache is not installed on RTX 5090 box, so the build ran without it. `4e74c440` was also built on RTX 5090 box with the same toolchain (target `basalt`) for the ptxas comparison and the ABBA (`harness/build.sh`).
- CPU CTest on the candidate (`ctest -L cpu`): **108/108 passed (100%)**, including `qwen4_slot_reset_test`. The direct `qwen4_slot_reset_test` run returned rc=0 (`build/ctest.log`, `build/slot_reset_direct.log`).
- Tier-0 ptxas against `4e74c440` (same toolchain, `harness/ptxdiff.py`, `build/ptxas_diff.json`): all **4,047 baseline kernel entries are present unchanged** in the candidate (registers, SMEM, stack, spill stores and spill loads). That means **0 new or increased spills**, 0 B SMEM delta and 0 B stack delta. The candidate has 61 extra entries, all from targets that only `BUILD_TESTING=ON` adds: parity tests, the `mid_chain_hold` test copy of `mid_chain.cu`, and the fp8/q8/mxfp8 prefill libraries. They account for +76 B spill stores and +112 B stack, none of it in the `basalt` binary. The absolute `compile_stage.py check-ptxas` 0-spill gate reports `passed: false` for **both** builds, because the RC1 kernels already spill (35,768 B stores in the baseline). This is pre-existing and identical on both builds.
- Binaries (`binaries.sha256`): CAS baseline `72cc3331…` (RTX PRO 6000 box CAS, GCC 13.3 / CUDA 13.0), candidate `543fe51a…`, same-toolchain baseline `078321d7…`. All three run on RTX 5090 box's native glibc 2.41, so no loader was needed.

## Internal run fixture 0 reproduction: PASS (primary gate)

There is one engine process per leg: `--serve --deterministic-parity --kv int8 --ple-io direct --prompt-cache 0 --expert-cache 10240 --resident-experts`, `--exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0`. The panel is the internal runs one: 64 fixtures × 8,192 actual prompt tokens (`fixtures.json`), with 128 greedy IDs per slot and seed 42. Rounds run in one process: `w1` (fixture 0 alone in slot 0), `w8`, `w16`, `w32`, `w64`, then `w8perm` (slot s ← fixture 7−s, so fixture 0 is in slot 7). The `w1` solo leaves the deferred commit on slot 0 that corrupted `w8` slot 0 on RC1. DFlash2 legs use `--spec 8 --dflash2` with widths 1 and 8 plus `w8perm` and `--max-running 8`. Spec-0 legs use `--max-running 64`.

| Fixture 0 | Mode | `4e74c440` | `d77c9e3c` |
|---|---|---:|---:|
| c=8 slot 0 vs c=1 | spec 0 | **3/128** (first diff at token 0: 760 vs 32) | **128/128** |
| c=8 reversed slot 7 vs c=1 | spec 0 | 128/128 | **128/128** |
| c=8 slot 0 vs c=8 reversed slot 7 | spec 0 | 3/128 | **128/128** |
| c=8 slot 0 vs c=1 | DFlash2 | **3/128** (760 vs 32) | **128/128** |
| c=8 reversed slot 7 vs c=1 | DFlash2 | 128/128 | **128/128** |

- Candidate cross-width check: every candidate row at widths 1/8/16/32/64 and in `w8perm` matches its fixture's first spec-0 IDs, in both modes. On the baseline, `w8_s0` is the only failing row in both modes.
- Candidate against baseline: 16,384/16,512 spec-0 IDs and 2,048/2,176 DFlash2 IDs match. The only differing row is `w8_s0`, which is the baseline's corrupted row.
- A/A (two launches per build, spec 0): both baseline and candidate match exactly. Candidate DFlash2 matches candidate spec 0 on every row.
- Every round admitted all slots before the first completion, with zero `BWAIT`s and all 10,240 experts resident. DFlash2 drafts accepted/offered: 1,341/2,225 on the baseline and 1,342/2,219 on the candidate.
- Files: `parity/summary.json` and `parity/<leg>/{cmd.json,rows.json,engine.log.gz}`.

## 8K decode and concurrency (prefill not measured)

Each arm starts a fresh server: `serve.server --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --max-context 8704`, `--exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65`. The bench is `bench/speed_receipt.py --profile iterate`: temperature 0, 200 tokens, code and structured workloads × 2 reps, prompts calibrated within 1% of 8,192. Each cell is the median over workloads of the summed per-stream decode tok/s. All 10,240 experts stayed resident on every arm (no CPU experts).

### Same-toolchain cold ABBA (decisive): L = `4e74c440` built on RTX 5090 box, C = `d77c9e3c`

| Mode | c | L1 | C1 | C2 | L2 | C vs L | L spread | C spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| plain | 1 | 332.23 | 332.05 | 331.98 | 331.84 | −0.01% | 0.12% | 0.02% |
| plain | 8 | 1102.27 | 1078.70 | 1106.03 | 1079.86 | +0.12% | 2.05% | 2.50% |
| plain | 16 | 1456.55 | 1432.04 | 1473.34 | 1448.30 | +0.02% | 0.57% | 2.84% |
| plain | 32 | 1713.62 | 1679.84 | 1734.63 | 1694.61 | +0.18% | 1.12% | 3.21% |
| DFlash2 | 1 | 642.23 | 572.88 | 567.10 | 637.00 | **−10.89%** | 0.82% | 1.01% |

The DFlash2 c=1 loss is −17.55% on code and −4.48% on structured.

### Requested A/B/A against the CAS baseline `72cc3331` (mixed toolchain)

| Mode | c | A1 | B | A2 | B vs faster A | A1/A2 spread |
|---|---:|---:|---:|---:|---:|---:|
| plain | 1 | 333.52 | 332.24 | 333.33 | −0.39% | 0.06% |
| plain | 8 | 1045.70 | 1043.53 | 1045.32 | −0.21% | 0.04% |
| plain | 16 | 1416.05 | 1452.95 | 1377.59 | +2.61% | 2.75% |
| plain | 32 | 1668.89 | 1711.22 | 1667.66 | +2.54% | 0.07% |
| DFlash2 | 1 | 635.59 | 606.60 | 637.62 | **−4.86%** | 0.32% |

The plain +2.5% at c=16/32 in this table comes from the compiler. It disappears in the same-toolchain ABBA.

### Why DFlash2 c=1 is slower

The total number of accepted drafts drops on every candidate arm (`df2_acceptance.json`):

| Arm | Accepted / offered | Accept rate |
|---|---:|---:|
| L1 / L2 (`4e74c440`, same toolchain) | 551/886, 548/886 | 62.2%, 61.9% |
| C1 / C2 (`d77c9e3c`) | 511/875, 516/942 | 58.4%, 54.8% |
| A1 / A2 (CAS `4e74c440`) | 548/887, 548/883 | 61.8%, 62.1% |
| B (`d77c9e3c`) | 533/881 | 60.5% |

In each server the first request (55 tokens, on a fresh slot) accepts the same 12/17 drafts on both builds. After the speed_receipt calibration probes (1-token requests that end and reset slot 0), every following 8K request accepts fewer drafts on the candidate. For example, the first code rep accepts 121/224 on C1 against 143/207 on L1. The parity harness did not catch this, because its DFlash2 `w1` row is the first request on a fresh slot, where both builds behave the same (85 accepted / 142 offered). The likely cause is the new `zero_slot` path. It either refreshes `solo_bound_`'s PLE token window or drains `mtp.idle` / the deferred verifier commit before `clear_slot`, and one of these leaves the solo DFlash2 drafter context degraded for the next prompt. This was not confirmed with a profiler or a bisect, and no code was changed (host-only audit scope). The GB10 receipt (`--ple-io mapped`, `df2_busy_*`, `--vram-elastic`) measured DFlash2 c=1 at +0.86%. The flag sets differ, so the sm_120 `--ple-io direct`, `df2_solo_policy=0` path is the one to bisect.

## Next step

Fix or bisect the DFlash2 solo drafter state after `zero_slot` on `--ple-io direct`. Try the PLE window refresh and the drain-order change separately. Rerun this panel and keep the same-toolchain ABBA as the perf gate, adding a probe-then-8K DFlash2 sequence to the parity harness. Promote to RTX PRO 6000 box only after DFlash2 c=1 is within noise.

## Method and files

- Host RTX 5090 box (RTX 5090 32 GB, sm_120, driver 610.43.02). Every GPU job was launched with `the internal benchmark runner run --profile iterate`.
- `harness/`: `build.sh`, `ptxdiff.py`, `parity.py` (`job_parity.sh`), `sweep.py` + `agg.py` (CAS A/B/A, `job_sweep.sh`), `sweep_st.py` + `agg_st.py` (same-toolchain ABBA, `job_sweep_st.sh`), and `speed_receipt.py`.
- `speed/` and `speed_st/`: per-arm `receipt.json`, `residency.json`, `command.txt`, `bench-command.txt` and `engine.log.gz`. `speed_summary.json` and `speed_st_summary.json` hold the aggregates.
- Prefill was not measured, per the owner's policy.
