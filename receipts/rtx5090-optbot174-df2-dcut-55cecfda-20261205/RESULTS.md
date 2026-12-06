# RTX 5090 32 GB (`sm_120a`): D-cut Uniform Adaptive Verify Width for DFlash2 (`--exp df2_dcut=1`, `55cecfda`): Internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: CONDITIONAL on RTX 5090.** Exact parity passes. The PRO 4500 BREAKTHROUGH (internal run) does **not** fully carry over to the 5090. D-cut wins at `c=4` (+6.1% stream vs best A, +2.4% E2E) and at `c=32` (+2.4% stream, +2.0% E2E). It **regresses `c=8` (−3.1% stream, −3.6% server decode) and `c=16` (−2.5% stream, −2.3% server decode)**. `c=1` is neutral because D-cut is inactive below `min_bs=2`. The card stays queued for the `RTX PRO 6000 box` Tier-3 run.
- **Candidate:** `private lab engine` `opt/qwen4-rc1-dcut-adaptive-verify` @ `55cecfda43f8a0f0d974c9a42e3cac5db20a7827` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`). The pre-built CAS binary SHA-256 `2d8560c6657c8e750cb2899cfc27fa08767a7bdba001b26588bd912cc8fceefc` (Ubuntu 24.04 / GCC 13.3.0 / CUDA 13.0.2, `sm_120a`) was staged from `RTX PRO 4500 box` and verified on the host. The oracle is RC1 CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`. **There were zero builds and zero kernel edits.** Both speed arms ran on the identical binary.
- **Policy:** no `sudo`, stock clocks, and the GPU power limit was left as found (450 W). Prefill was skipped (owner policy). All runs used `gpu_run.py`.

## 1. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

Engine `--serve`, 8K fixtures × 128 greedy tokens, `--deterministic-parity`, **a fresh process for each (arm, width)** so every batched slot is a fresh slot. Common flags: `--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts`, `--exp a3b_down_stream_min=65,df2_max_t=40[,df2_dcut=0|1]`. Gate result in `parity/gate_pass.json`: **PASS**, with spec_0 at 2,816 / 2,816 and spec_8 at 5,632 / 5,632.

| Comparison (vs RC1 `4e74c440 --spec 0` oracle) | c=1 (10 prompts) | c=4 | c=8 | Status |
|---|---:|---:|---:|---|
| `55cecfda --spec 0` | 1,280 / 1,280 | 512 / 512 | 1,024 / 1,024 | PASS |
| `55cecfda --spec 8` `df2_dcut=0` | 1,280 / 1,280 | 512 / 512 | 1,024 / 1,024 | PASS |
| `55cecfda --spec 8` `df2_dcut=1` | 1,280 / 1,280 | 512 / 512 | 1,024 / 1,024 | PASS |
| `df2_dcut=1` vs `df2_dcut=0` | 1,280 / 1,280 | 512 / 512 | 1,024 / 1,024 | PASS |

- Every session ran 10,240 / 10,240 resident experts with 0 CPU experts, full batch overlap (4/4, 8/8) and 0 BWAIT.
- At `c=1`, draft accounting is identical (876 accepted / 2,912 offered on both arms), which confirms that D-cut is inactive at bs=1. At `c=4/8` the raw BDONE draft counters differ between dcut=0 and dcut=1, which confirms D-cut is active, yet the target tokens stay identical.
- Peak parity VRAM at c=8: dcut=0 22,750 MiB, dcut=1 22,656 MiB.

## 2. Cold Bracketed A1 → B → A2 (decode + concurrency, prefill skipped)

Each leg is a fresh `serve.server` on the identical `2d8560c6` binary with `--max-context 8704 --max-running 32 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --spec 8 --dflash2 --exp a3b_down_stream_min=65,df2_max_t=40,df2_dcut={0,1}`. The bench is `speed_receipt.py --profile iterate --contexts 8192 --concurrency 1,4,8,16,32 --workloads code,structured --reps 2 --max-tokens 200 --calibrate-prompts --cal-cache`. All 30 cells are `valid` with `cpt_source=cache` and prompt drift ≤ 0.66%. Values are code+structured means.

- **HTTP stream×c:** median per-stream decode × c.
- **HTTP E2E:** aggregate HTTP tok/s, including prefill.
- **Server decode:** mean per-request `[server] done … tg=200 X t/s` × c. This is engine-side and decode-only, but because prefill is staggered at high c it overlaps other requests' prefill.
- **Deltas:** measured against `mean(A1,A2)`; the value in brackets is against the best A leg. "Outside A" means B sits outside the [A1, A2] range.

| c | Metric | A1 (dcut=0) | B (dcut=1) | A2 (dcut=0) | B vs mean A | A spread | Outside A |
|---:|---|---:|---:|---:|---:|---:|:-:|
| 1 | HTTP stream | 574.15 | 571.40 | 573.00 | −0.38% (−0.48%) | 0.20% | below |
| 1 | HTTP E2E | 241.60 | 240.46 | 240.60 | −0.27% (−0.47%) | 0.41% | below |
| 1 | server decode | 560.95 | 563.50 | 559.92 | +0.55% (+0.45%) | 0.18% | above |
| 4 | HTTP stream×c | 853.24 | **973.62** | 917.32 | **+9.98%** (+6.14%) | **7.24%** | above |
| 4 | HTTP E2E | 291.60 | **298.62** | 291.07 | **+2.50%** (+2.41%) | 0.18% | above |
| 4 | server decode | 588.83 | **609.88** | 582.80 | **+4.11%** (+3.57%) | 1.03% | above |
| 8 | HTTP stream×c | 1,203.36 | 1,169.80 | 1,209.88 | **−3.05%** (−3.31%) | 0.54% | below |
| 8 | HTTP E2E | 317.09 | 315.56 | 316.15 | −0.34% (−0.48%) | 0.30% | below |
| 8 | server decode | 651.15 | 626.45 | 648.52 | **−3.60%** (−3.79%) | 0.40% | below |
| 16 | HTTP stream×c | 1,505.68 | 1,462.32 | 1,492.72 | **−2.46%** (−2.88%) | 0.86% | below |
| 16 | HTTP E2E | 333.30 | 335.43 | 332.55 | +0.75% (+0.64%) | 0.23% | above |
| 16 | server decode | 697.42 | 680.55 | 695.23 | **−2.27%** (−2.42%) | 0.32% | below |
| 32 | HTTP stream×c | 1,693.76 | **1,733.76** | 1,692.00 | **+2.41%** (+2.36%) | 0.10% | above |
| 32 | HTTP E2E | 342.09 | **348.54** | 341.54 | **+1.97%** (+1.88%) | 0.16% | above |
| 32 | server decode | 714.38 | 722.67 | 711.85 | +1.34% (+1.16%) | 0.35% | above |

**Server verify telemetry** (mean per request; `acc` = draft acceptance %, `dl` = tokens per verify window):

| c | acc A → B | dl A → B | ms/window A → B |
|---:|---|---|---|
| 1 | 48.3% → 48.0% | 3.20 → 3.20 | 5.69 → 5.67 (inactive) |
| 4 | 54.5% → 78.0% | 2.97 → 2.04 | 22.73 → 15.32 (−33.0%) |
| 8 | 60.1% → 88.5% | 3.01 → 1.50 | 43.06 → 22.22 (−48.5%) |
| 16 | 70.8% → 91.1% | 2.19 → 1.32 | 60.11 → 36.89 (−38.7%) |
| 32 | 72.8% → 10.0% | 1.35 → 1.00 | 74.99 → 53.87 (−28.3%; drafting suppressed) |

**Per-workload notes:**
- The large `c=4` A spread comes from structured A1 (221.5 vs 254.4 per-stream on A2). On code, B beats both A legs by +13% (231.5 vs 205.2/204.3), and on structured B is +0.4% vs A2.
- The `c=8` and `c=16` regressions come from **structured** (−7.1% and −5.0% per-stream), while code is flat to +1.9%.

**Board telemetry and VRAM:** all three legs ran 10,240 / 10,240 resident with 0 CPU experts/layer. Peak VRAM (nvidia-smi, 200 ms):

| Leg | Peak VRAM | Steady VRAM | Receipt peak VRAM |
|---|---:|---:|---:|
| A1 | 27,806 MiB | 27,678 MiB | 22,298 MiB |
| **B** | **27,696 MiB** | 27,664 MiB | 22,188 MiB |
| A2 | 27,806 MiB | 27,678 MiB | 22,298 MiB |

B therefore uses −110 MiB at peak. Active median SM clock was 2,685–2,700 MHz, power 449–450 W (capped at the 450 W limit), max temperature 67–68 °C.

## 3. Interpretation

- D-cut does on the 5090 what it did on the PRO 4500: it trims K, acceptance rises, ms/window roughly halves at c=8, and drafting is suppressed at c=32 under `df2_max_t=40`. The **net** result depends on whether the drop in time per window outweighs the drop in tokens per window. At `c=8` the window time falls by 48.5%, but `dl` falls by 50% (3.01 → 1.50), so tokens/ms drop by about 3%. That matches the measured −3.6% server decode.
- The cost model constants (`knee=8, t_fixed=3.5, t_req=0.05, t_mem=0.15, t_comp=0.35 ms`) were tuned on the RTX PRO 4500. The 5090 has about 2× the memory bandwidth and 170 SMs, so its verify step cost stays flat well past 8 rows. The model therefore over-penalises wide verifies at bs=8/16 and cuts K too far. `c=4` (where baseline ragged rows are wasteful) and `c=32` (where drafting can't keep up with cap 40) still gain.
- **Recipe guidance for 5090:** do not enable `df2_dcut=1` as a blanket default on the 5090 with the PRO 4500 cost constants. A per-SKU calibration of the roofline cost (higher knee / lower `t_comp`) or a bs∈{8,16} exclusion would likely turn c=8/16 into wins. That needs a code/config change and is out of scope for this zero-build run. The flagship `RTX PRO 6000 box` (RTX PRO 6000) Tier-3 run remains the deciding qualification.

## 4. Reproduction & Files

- **Hardware:** RTX 5090 32 GB (`sm_120a`, 170 SMs), driver 610.43.02, Debian kernel 6.12, 94 GiB RAM, power limit 450 W as found (default 600 W).
- **Model / drafter:** `Qwen4-35B-A3B-NVFP4.basalt`, profile `qwen4exp-40x256.prof`, DFlash2 `RadixArk--Qwen4-35B-A3B-Dflash2`.
- **Files:**
  - `binaries.sha256` and `host_env.txt`
  - `harness/{parity-15f49c.py,abba-0673ed.py,analyze-f0c137.py,run_parity.sh,run_abba.sh}`
  - `parity/{gate_pass.json,spec0-summary.json,spec8-summary.json}`, plus `cmd.json` for each session (`{O,S,A,B}-c{1,4,8}`)
  - `speed/{aba_summary.json,cal_cache.json}`
  - `speed/df2-8k-{A1,B1,A2}/{receipt.json,residency.json,leg_done.json,command.txt,bench-command.txt,free_m.txt,ple_log.txt,dcut_log.txt}`

*Qwen4 Track 1 equal collaborators: Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`). D-cut is a port of sglang#55442.*
