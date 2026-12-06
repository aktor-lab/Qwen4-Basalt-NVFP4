# RTX 5090 32 GB (`RTX 5090 box`, `sm_120a`, 170 SMs): CR-1 small-N `dense_tc_one` Split-K/NW=16 + wide `gates_kernel<8>`, per-lever exact screen on a ≥160-SM card (`59d80849`, internal run)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

**Equal collaborators & co-authors:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

Follow-up to internal run (RTX PRO 4500, 82 SMs, receipt `43755f1`). The Split-K half was gated to ≥160 SMs and could not fire there. Internal run, `tier_class: exact`.

## Verdicts

| Lever | `--exp` | Parity | nsys: fires? | Default-path verdict |
|---|---|---|---|---|
| **B1** Split-K + NW=16 | `dense_tc_one_splitk=1` | exact | yes, every Q6_K one-tile launch is replaced | **REJECT.** Prose/conv c=1 −1.46 % separated (spec0). Tier-2 spec0 FAIL. |
| **B2** wide gates grid | `gates_wide_grid=1` | exact | yes, 100 % of `gates_kernel<8>` at spec0 and 97 % at spec8 | **KEEP, CONDITIONAL.** No prose/conv regression. Small spec0 c=4/c=8 gains. Tier-2 PASS ×2. Not promoted (needs independent diff audit). |
| **B12** both | `dense_tc_one_splitk=1,gates_wide_grid=1` | exact | yes, both | **REJECT.** It inherits B1's c=1 loss. Tier-2 spec0 FAIL. |

- **Split-K fires on the 5090 and is slower.** nsys shows the Q6_K one-tile path takes about 18 % more total GPU time with `dense_tc_one_splitk=1`: 74.8 → 88.5 ms (spec0 session) and 58.1 → 69.0 ms (spec8 session). The time goes into the split-K kernel plus its reduce pass. At c=1 that costs a separated −1.2 to −1.5 % per stream on plain decode (A-spread 0.03–0.35 %). Under DFlash2 the cost is −0.5 to −0.9 %.
- **The PRO 4500's spec0 c=4 stream regression (B12 −4.94 %) does not reproduce as a lever effect.** On this card the c=4 per-stream median is bimodal and follows the prefill stagger (TTFT mode 1.59 / 1.72 / 1.82 s). The one large cell, B12 conv c=4 at −8.61 %, has both B12 legs in the 1.717 s TTFT mode. Its E2E aggregate is only −0.37 %. B12's code (+0.65 %) and structured (−0.40 %) c=4 cells, the two workloads #247 measured, are within noise. c=4/c=8 cells should be read on E2E aggregate, where the A-spread is 0.01–1.2 %.

## Parity — `fast_gate.py --quality-mode exact --parity-first`

- **Tier 1: PASS for every arm.** Reference is A_base on the same candidate binary. Each mode runs solo c=1 ×5 (8K prompts) plus batch widths 4/8/4/8 with slot reuse, 128 tokens per row: 3,712 tokens per arm per mode. All batch rounds overlapped fully, with 0 BWAIT.

| Arm vs A | spec_0 | spec_8 DFlash2 |
|---|---:|---:|
| B1 | 3,712 / 3,712 | 3,712 / 3,712 |
| B2 | 3,712 / 3,712 | 3,712 / 3,712 |
| B12 | 3,712 / 3,712 | 3,712 / 3,712 |
| P = parent `e9cbba9f` (default exp, control) | 3,712 / 3,712 | 3,712 / 3,712 |

- **Totals:** 22,272 / 22,272 for the levers and 29,696 / 29,696 including the parent control. 0 mismatches.
- **DF2 draft counters are identical in every arm:** solo 438 / 1,456, w4 1,116 / 386, w8 0 / 2,046. In this harness the BDONE draft-field columns are only informative relative to each other. At w8 the base exp's `df2_busy_slots=8` switches DF2 windows off, so the spec8 c=8 cells are effectively plain decode under DF2 serving.
- **Tier 2** (perf from the ABBA below; `8k_c1` slot = c=1 per-stream decode, `8k_c8` slot = c=8 E2E aggregate, each the worst of prose/conv; 1.0 % budget):

| Arm | spec0 | spec8 |
|---|---|---|
| B1 | **FAIL** (c1 −1.46 %, c8 −0.44 %) | PASS (−0.90 %, −0.74 %) |
| B2 | PASS (−0.08 %, +0.25 %) | PASS (−0.13 %, −0.29 %) |
| B12 | **FAIL** (c1 −1.37 %, c8 −0.04 %) | PASS (−0.94 %, −0.85 %) |

## nsys kernel-launch proof (`nsys/nsys_summary.json`)

- **Setup:** `nsys profile --trace=cuda --cuda-graph-trace=node`, so kernels replayed inside CUDA graphs are counted per node. nsys 2026.1.3.
- **Session:** raw `--serve`, solo 8K GEN 64, then BGEN w4 and BGEN w8 (64 tokens each), then QUIT. One session per arm and mode.
- **Kernel names:** template id 14 is GGML Q6_K. `dense_tc_one_splitk_kernel` only exists for Q6_K. So the counts below show the levers acting on Q6_K tensors.

| Kernel (launch count) | A spec0 | B1 spec0 | B2 spec0 | B12 spec0 | A spec8 | B1 spec8 | B2 spec8 | B12 spec8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_tc_one_kernel<14,24>` (standard) | 9,690 | 0 | 9,690 | 0 | 8,040 | 0 | 8,040 | 0 |
| `dense_tc_one_splitk_kernel` (+ `_reduce`, same count) | 0 | **5,810** | 0 | **5,810** | 0 | **5,060** | 0 | **5,060** |
| `dense_tc_one_kernel<14,16>` (NW=16) | 0 | **3,880** | 0 | **3,880** | 0 | **2,980** | 0 | **2,980** |
| `gates_kernel<8>` | 3,870 | 3,870 | 0 | 0 | 2,760 | 2,760 | 90 | 90 |
| `gates_wide_kernel<8>` | 0 | 0 | **3,870** | **3,870** | 0 | 0 | **2,670** | **2,670** |

- **Every standard Q6_K one-tile launch is rerouted** (5,810 + 3,880 = 9,690; 5,060 + 2,980 = 8,040). The remaining 90 `gates_kernel<8>` launches at spec8 are n_tok > 16 verify windows, which `dec_gdn_gates_use_wide` excludes by design.
- **GPU time from `kern_sum.csv`:**
  - Q6_K one-tile, spec0: A 74.80 ms vs B1 88.47 ms (split-K 60.76 + reduce 6.47 + NW=16 21.24).
  - Q6_K one-tile, spec8: 58.12 vs 68.97 ms.
  - `gates*_kernel<8>`, spec0: 44.77 → 42.89 ms (−4.2 %).
  - `gates*_kernel<8>`, spec8: 30.03 → 29.00 ms (−3.4 %).
- The 2-way split on 170 SMs doubles CTAs as designed (128 → 256). The extra pass plus scratch round-trip costs more than the fill gain at these shapes.
- **This contradicts the lever's premise.** On a ≥160-SM card the SM-underfill fix makes `out_proj`/`o_proj` slower. It is not a tuning issue the harness could hide.

## Per-lever ABBA — single binary, cold `A→B1→B2→B12→B12→B2→B1→A` per mode

- **Bench:** `speed_receipt.py --profile iterate`, 8K `--calibrate-prompts` (cal cache from internal run; `conv` was probed and cached on the first leg, drift ≤1 %, all cells valid), 200 greedy tokens, 2 reps, c=1/4/8, workloads prose, conv, code, structured. Decode and concurrency only (prefill skipped). Fresh server per leg.
- **Server:** `--answer-room 0 --prompt-cache 0 --max-running 8`.
- **Validity:** all 16 legs valid. Every leg had all experts resident (10,240 / 10,240, 0 CPU experts, 0 BWAIT). Spec0 leg 2_B1's engine log was not captured, and its `serve` log shows "every expert is resident".
- **Board:** 448–450 W active median (power limit reads 450 W, default 600 W, not modified), 2,696–2,730 MHz, max 67 °C on every leg. Peak VRAM 22.8 GiB (spec8) and 21.6 GiB (spec0), with no change between arms.
- **Table key:**
  - Δ = arm mean (2 legs) vs A mean (legs 1 and 8).
  - ▲/▼ = separated: both arm legs are outside the A bracket on that side.
  - **Bold** = |Δ| ≥ 1 % and separated.
  - "stream" = median per-stream decode tok/s. "E2E" = median aggregate tok/s including TTFT.
  - c=4 stream cells with an A-spread above 2 % are stagger-bimodal (see above). Use E2E for those.

### DFlash2 `--spec 8`

| Workload | c | A stream | B1 | B2 | B12 | A-spread | A E2E | B1 | B2 | B12 | A-spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 641.78 | -0.72 % ▼ | -0.13 % | -0.51 % ▼ | 0.10 % | 249.44 | -0.59 % ▼ | -0.35 % | -0.49 % ▼ | 0.87 % |
| prose | 4 | 209.44 | +6.22 % | +9.38 % | -1.39 % | 2.77 % | 296.52 | -0.90 % ▼ | -0.14 % | -0.91 % ▼ | 1.22 % |
| prose | 8 | 150.46 | **-1.44 % ▼** | -0.25 % | **-1.67 % ▼** | 0.49 % | 321.14 | -0.74 % ▼ | -0.29 % | -0.85 % ▼ | 0.83 % |
| conv | 1 | 558.13 | -0.90 % ▼ | +0.24 % | -0.94 % ▼ | 0.18 % | 239.55 | -0.53 % ▼ | -0.12 % | -0.44 % | 0.66 % |
| conv | 4 | 251.24 | +3.32 % | +5.76 % | -0.39 % | 12.31 % | 303.69 | -0.66 % ▼ | +0.02 % | -0.61 % ▼ | 0.01 % |
| conv | 8 | 152.83 | **-1.37 % ▼** | -0.49 % ▼ | **-1.32 % ▼** | 0.03 % | 320.83 | -0.57 % | -0.24 % ▼ | -0.74 % ▼ | 0.18 % |
| code | 1 | 583.91 | **-1.22 % ▼** | -0.27 % | -0.59 % ▼ | 0.23 % | 247.53 | -0.95 % ▼ | -0.49 % | -0.70 % ▼ | 0.65 % |
| code | 4 | 236.56 | +1.66 % | -0.67 % | -1.64 % | 7.52 % | 298.71 | -0.86 % ▼ | -0.15 % | -0.89 % ▼ | 0.36 % |
| code | 8 | 154.97 | -0.76 % ▼ | +0.54 % ▲ | +0.04 % | 0.39 % | 322.13 | -0.32 % ▼ | +0.01 % | -0.08 % | 0.39 % |
| structured | 1 | 681.60 | +0.05 % | +0.16 % ▲ | +0.36 % ▲ | 0.14 % | 262.37 | +0.04 % | +0.18 % | +0.03 % | 0.21 % |
| structured | 4 | 269.44 | +3.71 % | **-5.17 % ▼** | +3.53 % | 8.46 % | 310.73 | -0.47 % ▼ | -0.15 % | -0.72 % ▼ | 0.58 % |
| structured | 8 | 151.15 | +0.02 % | +0.23 % | **-1.32 % ▼** | 1.12 % | 319.74 | +0.10 % | -0.01 % | -0.44 % ▼ | 0.12 % |

### Plain `--spec 0`

| Workload | c | A stream | B1 | B2 | B12 | A-spread | A E2E | B1 | B2 | B12 | A-spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 348.59 | **-1.46 % ▼** | -0.08 % | **-1.33 % ▼** | 0.06 % | 188.99 | -0.86 % ▼ | -0.10 % ▼ | -0.76 % ▼ | 0.04 % |
| prose | 4 | 162.08 | +5.57 % | **+2.01 % ▲** | +0.66 % | 2.20 % | 275.38 | -0.43 % | +0.75 % ▲ | +0.22 % | 1.00 % |
| prose | 8 | 144.37 | -0.54 % ▼ | +0.91 % ▲ | -0.29 % | 0.32 % | 319.52 | -0.04 % | +0.32 % ▲ | -0.04 % | 0.04 % |
| conv | 1 | 348.50 | **-1.46 % ▼** | +0.04 % ▲ | **-1.37 % ▼** | 0.03 % | 193.15 | -0.93 % ▼ | -0.10 % | -0.62 % ▼ | 0.32 % |
| conv | 4 | 201.48 | **-1.45 % ▼** | +0.72 % ▲ | **-8.61 % ▼** | 0.21 % | 284.25 | -0.64 % ▼ | +0.01 % | -0.37 % ▼ | 0.17 % |
| conv | 8 | 152.92 | -0.94 % ▼ | **+1.49 % ▲** | +0.07 % | 0.08 % | 323.84 | -0.44 % ▼ | +0.25 % | -0.01 % | 0.12 % |
| code | 1 | 347.68 | **-1.48 % ▼** | +0.02 % | **-1.31 % ▼** | 0.35 % | 193.53 | -0.85 % ▼ | +0.01 % | -0.72 % ▼ | 0.27 % |
| code | 4 | 202.21 | -0.81 % | **+1.86 % ▲** | +0.65 % | 0.87 % | 284.61 | -0.25 % | +0.60 % ▲ | +0.31 % | 0.27 % |
| code | 8 | 153.26 | **-1.18 % ▼** | +0.39 % | +0.09 % | 0.57 % | 324.29 | -0.39 % ▼ | +0.01 % | +0.21 % | 0.32 % |
| structured | 1 | 348.31 | **-1.16 % ▼** | -0.03 % | **-1.56 % ▼** | 0.44 % | 193.33 | -0.76 % ▼ | +0.04 % | -0.68 % ▼ | 0.03 % |
| structured | 4 | 194.94 | +2.82 % | +0.89 % | -0.40 % | 8.24 % | 284.83 | -0.44 % ▼ | +0.28 % ▲ | -0.12 % | 0.24 % |
| structured | 8 | 148.84 | -0.83 % ▼ | +0.18 % | -0.83 % ▼ | 0.77 % | 321.35 | -0.31 % ▼ | -0.06 % | -0.24 % | 0.42 % |

## Reading per lever and workload

- **B1 (Split-K + NW=16):** worse or flat everywhere.
  - Prose: c=1 −1.46 % ▼ (spec0) and −0.72 % ▼ (spec8). c=8 spec8 stream −1.44 % ▼.
  - Conv: c=1 −1.46 % ▼ (spec0) and −0.90 % ▼ (spec8). c=4 spec0 −1.45 % ▼. c=8 spec8 −1.37 % ▼.
  - Code and structured go the same way: c=1 spec0 −1.48 % / −1.16 %.
  - E2E aggregate is −0.3 to −0.95 %, separated in most cells.
  - Under the card rule (reject if prose or conv regress), **REJECT as default-path**.
- **B2 (wide gates grid):**
  - c=1 is flat in both modes (−0.35 to +0.24 %).
  - Spec0 c=4 stream: prose +2.01 % ▲, code +1.86 % ▲, conv +0.72 % ▲. Spec0 c=8 stream: conv +1.49 % ▲, prose +0.91 % ▲. Spec0 E2E: +0.25 to +0.75 %.
  - Spec8 is neutral (all E2E between −0.49 and +0.18 %).
  - No prose or conv cell regresses beyond −1 %.
  - The only cell beyond −1 % is structured c=4 spec8 stream at −5.17 % ▼, and that cell's A-spread is 8.46 % (stagger-bimodal); its E2E is −0.15 %.
  - This matches the PRO 4500's c=8 gain (+0.6 to +1.8 %). The PRO 4500's c=4 spec0 loss (−2.05 %) is not reproduced here (+0.72 to +2.01 %).
  - **KEEP-CONDITIONAL:** exact, low-risk, small gain at batched plain decode. Promotion needs the independent diff audit, so it is **not promoted** here.
- **B12:** the sum of both. B1's c=1 loss dominates.
  - Prose: c=1 spec0 −1.33 % ▼, c=8 spec8 −1.67 % ▼.
  - Conv: c=1 spec0 −1.37 % ▼, c=4 spec0 −8.61 % ▼. That cell is a stagger artifact; its E2E is −0.37 %.
  - **REJECT as default-path.**

## Sanity checks

- A-arm absolute numbers match internal run / #282 on the same card. Spec8 c=1 is 584–682 tok/s per stream (#263: 652–656 on code + structured with RC2 and `df2_solo_policy=0`). Spec8 c=8 E2E is 320–322 (#263: 319–321).
- Run-to-run A drift at c=1 is 0.03–0.44 % in every cell. So the −1.2 to −1.5 % B1 deltas at c=1 are 3–40× the A-spread and appear in both modes. They are consistent with the +18 % Q6_K kernel time from nsys.
- Parity timings are plausible for the 5090: solo 8K + 128 tokens ≈ 0.80 s, w4 2.57 s, w8 4.5 s.

## Setup

- **Candidate:** `private lab engine` `opt/qwen4-cr1-smalln-gemv-gates` @ `59d808499a9445b494770f6e61606cb74bc1219e`. **Parent:** `e9cbba9f6632c4bcf2d9cfea40014f59b9d77333`.
- **Why the binaries were rebuilt:** CAS `142cb9a6` (internal run: host CUDA 13.4 / GCC 15 on Arch) needs `GLIBC_2.43` and does not load on RTX 5090 box (Debian 13, glibc 2.41). Both arms were rebuilt with the same toolchain:
  - Builder: RTX PRO 4500 box CCD1, `docker run --cpuset-cpus=6-11,18-23`, `nvidia/cuda:13.0.2-devel-ubuntu24.04` (CUDA 13.0.88, GCC 13.3, glibc 2.39; binaries need ≤ `GLIBC_2.38`).
  - Method: `tools/basalt_build.sh` (`-Xptxas=-v`, `-j6`, `--force`, never `--allow-zero-kernels`), then `compile_stage.py stage`.
  - Script: `harness/docker_build-b8fadc.sh`. Build trees were on `/tmp` tmpfs, because the shared data disk on RTX PRO 4500 box is 100 % full (303 MB free). They were removed after staging.
  - Zero builds on CPU host or RTX 5090 box. Zero source or kernel edits.
- **CAS:** parent `fe1b6830038ecd9cc06067820ab13f9ae1abc4370ad919b4a55a6d862bcc3db6`, candidate `a86a1481da64155f1be987bb71d20a36832fcf9c18210f9103ccf449f2173f09`. `gpu_run.py` and `fast_gate.py` toolchain check: `match`.
- **Tier 0** (`tier0/tier0_delta.json`):
  - The absolute `check-ptxas` gate fails for both arms on the same 762 pre-existing violations (37,008 B spill stores, 20,456 B stack). So `tier0_passed: false` in both manifests, the same situation as internal runs.
  - **Delta Tier-0: PASS.** 4,021 / 4,021 parent kernels are identical in regs, SMEM, stack and spills after normalizing anonymous-namespace hashes. 0 new violations.
  - The 4 new kernels have 0 stack and 0 spills: `gates_wide_kernel<8>` 80 regs, `dense_tc_one_kernel<14,16>` 73, `dense_tc_one_splitk_kernel` 82, `dense_tc_one_splitk_reduce_kernel` 28.
  - `ctest -R qwen4exp_cr1_smalln_gates_test`: PASS.
- **Engine:**
  - Base exp, identical to internal run: `a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`, plus the lever pair.
  - Flags: `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0 --checkpoint-pool-mib 0 --prompt-cache 0`.
  - Parity adds `--deterministic-parity --eos-ids 2147483647`.
  - DF2: `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`.
  - `serve/` and `tools/` come from the candidate tree (`git archive 59d80849`).
- **Runner:** `the internal benchmark runner run --gpu RTX 5090 box --profile iterate`, three jobs:
  - `cr1-160sm`: Tier 1 passed, then the ABBA's first server failed. My first `serve/` export missed `tools/model_file.py`. It was fixed and no measurement was affected.
  - `cr1-160sm-r2`: parity rows reused, full ABBA. The analysis then stopped on the empty-engine-log residency parse; that was fixed and a server-log fallback added.
  - `cr1-160sm-r3-nsys`: analysis, Tier 2, nsys. After that, the nsys regexes were fixed to match nsys's `(int)` template demangling, and the summary was regenerated from the same CSVs (no extra GPU work).

## Caveats

- This screen uses the earlier run's production exp (`df2_busy_slots=8`) for comparability with the PRO 4500, not the 5090 RC2 recipe exp (`df2_solo_policy=0`, no busy-slots). B2's spec8 c=8 is therefore measured with DF2 windows off at 8 slots.
- The `.nsys-rep` files (~13 MB each) are kept on RTX 5090 box at `<work>/qwen4-work/cr1-160sm-59d80849/nsys/*/report.nsys-rep`. Only `kern_sum.csv` and the summary are in this receipt.
- No projection or promotion claim is made. Any promotion of B2 needs a separate independent diff audit first.

## Files

- `parity/`: per-arm, per-mode token-ID JSONs, `spec{0,8}-summary.json`, `gate_pass.json`, `gate_tier1_*.json`, `gate_tier2_*_spec{0,8}.json`, and per-session `cmd.json` / engine logs.
- `abba/spec{8,0}/N_ARM/`: `receipt.json`, `leg_done.json`, `command.txt`, `bench-command.txt`, `board.csv`, `server.log`. Also `abba/analysis.json` and `abba/perf_for_gate_*.json`.
- `nsys/`: `nsys_summary.json` and per-session `kern_sum.csv`, `cmd.json`, `wire.log`.
- `tier0/`: ptxas logs (parent + candidate), gate JSONs, `tier0_delta.json`, CAS manifests, toolchain JSONs, ctest log, build logs.
- `harness/`: build, parity, ABBA, analysis, perf-for-gate, nsys and job scripts. Adapted from the internal run drivers; `speed_receipt.py` is the private control repo copy, sha256 `f841ae55…`.
