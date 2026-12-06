# GB10 (DGX Spark #1, sm_121a): DFlash2 2-bit draft head row screen `492674fb` vs RC1 `4e74c440` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

**Verdict: INCONCLUSIVE. Safe to merge, but the change never runs on the GB10 card path.**

- Tier-0 passes. Parity is exact: greedy token IDs match at c = 1, 4 and 8 under both DFlash2 and spec-0, and the base A/A check reproduces.
- The cold A→B→A run is neutral: every decode, E2E and engine-window cell is within ±1.3%. VRAM is unchanged.
- **The 2-bit screen (`q80_screen_topk`) never runs on the production GB10 path.** The commit changes only the BF16 block drafter (`Dflash2Drafter`, `src/models/qwen4exp/decode/dflash2.cpp`).
  - The card's `--dflash2 <RadixArk dir>` runs the separate NVFP4 DFlash2 engine in `decode/dflash2_nvfp4.cpp`. The commit does not touch that file.
  - The BF16 path (`--drafter dflash2`) cannot start on this pack. `Qwen4-35B-A3B-NVFP4.basalt` has no `dflash2` section; its sections are dense, experts, hc8, mtp/*, vision/*, gguf and meta. The RC1 GB10 receipt records the same N/A.
- So the A→B→A run is a no-op check, not a measurement of the screen. **Breakthrough: no.**
- Follow-up: port `q80_screen_topk` into the NVFP4 drafter's head scoring in `dflash2_nvfp4.cpp` so the card path benefits. The other option is to qualify the BF16 path on a pack with an attached drafter (`convert.py --drafter`). The coordinator declined that here (Option 1).

| | |
|---|---|
| Card / lane | DGX Spark #1 (DGX Spark GB10, sm_121a, 121 GiB unified) |
| Candidate | `private lab engine` `opt/qwen4-rc1-df2-2bit-head-screen` @ `492674fb` (cherry-pick of jesdga95/basalt@49fc44f3). basalt sha256 `48b4e5c1ed6ebb2b60c59e2c101f6cb247f89dc202d1b0ed1d6a75dd3ed1991e`, built on DGX Spark #1 (Grace cores 12-19, `~/qwen4-ccache`, `CUDACXX=/usr/local/cuda/bin/nvcc`, `BASALT_MODELS=qwen4exp`, `121a-real`) and staged in CAS `<cas>/48b4e5c1…/` with its tier0 receipt and ptxas log |
| Baseline | RC1 `4e74c440`, basalt sha256 `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d` (pre-staged CAS) |
| Model | `Qwen4-35B-A3B-NVFP4.basalt` (Q8_0 head, n_embd 2048); DFlash2 = `RadixArk--Qwen4-35B-A3B-Dflash2` (NVFP4 engine) |
| Flags | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --spec 8 --dflash2 <dir> --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`, `--expert-cache 10240` (40×256 profile, full residency), `--max-context 8848 --max-running 8` |
| Prefill | **Skipped**, per the owner directive to run decode and concurrency only. TTFT is still recorded at 8K. |
| Guard | `memguard.sh` with a 2.5 GiB soft floor, 4 s hold and 1.0 GiB hard floor on every engine, server and nsys process (via `sm121-39/guard.py`). No kills. |

## 0. Change and Tier-0

On a Q8_0 head of width 2048 or 3072, `Dflash2Drafter::bind` packs a 2-bit copy of the head (`q80_screen_pack`). `draft()` then replaces `native_mmvq` + `row_logprobs` over the full vocabulary with `q80_screen_topk`. That call reads the 2-bit copy once, screens every vocabulary row against the block's rows, and scores the rows near each row's best exactly. The selector uses raw logits in place of log-probs, which is valid because its softmax is shift-invariant. Only drafts change; target verification stays exact.

Tier-0 is a ptxas diff against the `4e74c440` log (`tier0/tier0_ptxas_diff_vs_4e74c440.json`). Result: **PASS**.
- 114/114 CUDA units. Functions go from 4058 to 4065; the 7 new records are all in `q80_screen.cu`.
- Spill and stack bytes are identical (37036 / 83128 / 20472), with 0 new or increased spill records.
- Max static smem is 48128 B, against a 101376 B limit.
- New kernels: all 0 spill. The largest is `q80_screen_score_cols_kernel<3072>` at 146 registers / 34816 B smem; `q80_screen_topk_kernel<2048>` is 59 registers / 6232 B (`tier0/q80_screen_ptxas.txt`).

## 1. Which DFlash2 path runs `q80_screen_topk`

| Path | Engine source | Uses q80_screen_topk | Runs on DGX Spark #1 pack |
|---|---|---|---|
| `--drafter dflash2` (BF16 block drafter, the pack's dflash2 section) | `decode/dflash2.cpp` | **yes** (Q8_0 head, n_embd 2048) | **no**: the pack has no dflash2 section |
| `--dflash2 <dir>` / `--drafter dflash2-nvfp4` (NVFP4 DFlash2 engine, the card path) | `decode/dflash2_nvfp4.cpp` | no | yes |

Runtime evidence that the card path is unchanged:
- The engine log reports `drafter: DFlash 2 head + scratch ready (total 719.18 MiB)` from `dflash2_nvfp4.cpp` in every run of both binaries.
- nsys (`raw/prof/PROF_{A,B}_cuda_gpu_kern_sum.csv`, c=1, 128 tokens, DFlash2) shows an identical set of 73 kernels for A and B. No `q80_screen_*` kernel appears, not even the one-time `q80_screen_pack` at bind. Decode windows run as CUDA graphs and do not appear as separate kernels, so this check rests on `q80_screen_pack`, which runs once at bind and is not inside a graph.

## 2. Exact greedy token-ID parity (parity first)

The engine was driven directly over stdin (`--serve --max-running 8`), with the card flags above. Every slot gets its own 8192-token prompt: a distinct slice of `long32k.ids` followed by a fixture tail. All slots decode 256 tokens together at temperature 0, at c = 1, 4 and 8, in one fresh engine per (binary, arm). Order: A1 base, B1 candidate, A2 base.

| Arm | c | tokens compared | A1 vs A2 (A/A) | A1 vs B1 | A2 vs B1 |
|---|---|---|---|---|---|
| DFlash2 (`--spec 8 --dflash2`) | 1 / 4 / 8 | 256 / 915 / 1939 | **exact** | **exact** | **exact** |
| spec-0 | 1 / 4 / 8 | 256 / 915 / 1939 | **exact** | **exact** | **exact** |

Base spec-0 and base DFlash2 tokens differ at c = 4 (2 slots) and c = 8 (1 slot), first divergence at tokens 61 to 133 (`raw/parity/X_spec0_vs_dflash2_base.json`). Batched verification therefore changes the numerics when the drafts change. Since the candidate's DFlash2 tokens match the base exactly, its drafts are also unchanged on this path, which fits the screen not running.

## 3. Cold A→B→A decode + concurrency (card DFlash2 path)

The server path is `serve.server` + `speed_receipt.py`, with a fresh process per arm. Prompts are calibrated to 8192 tokens; workloads are code, prose and structured; output is 400 tokens at temperature 0; there are 3 cold reps per (workload, c) at c = 1, 4, 8. Order: A1 21:57, B1 22:06, A2 22:15 CET. All arms rc=0, with 117/117 timed requests per arm valid and on-length. The Δ column compares B with the mean of A1 and A2.

| c | E2E agg tok/s A1 / A2 → B | Δ | per-stream decode tok/s A1 / A2 → B | Δ | draft+verify step: A1 / A2 → B | Δ | acceptance A1 / A2 → B |
|---|---|---|---|---|---|---|---|
| 1 | 68.95 / 67.49 → 68.53 | +0.5% | 105.7 / 102.7 → 105.0 | +0.8% | 40.5 / 40.9 → 40.6 windows/s (≈24.6 ms/window) | -0.3% | 40.2 / 38.8 → 39.4 % (2.59 / 2.51 → 2.57 tok/window) |
| 4 | 96.64 / 96.62 → 97.12 | +0.5% | 48.16 / 47.77 → 47.81 | -0.3% | 40.76 / 40.17 → 40.56 ms/window | +0.2% | 49.8 / 48.5 → 49.3 % (2.26 / 2.18 → 2.22 kept/slot) |
| 8 | 107.77 / 107.57 → 107.93 | +0.2% | 29.34 / 29.33 → 29.47 | +0.5% | 34.28 / 34.03 → 33.71 ms/window | -1.3% | no drafts: `df2_busy_slots=8` gives 1-token windows |

- At c = 1 the step is the whole draft+verify window, from the server's per-request `dl` and tok/s. At c ≥ 4 it is the engine's batched window over the 256-window blocks.
- Engine-kept aggregate tok/s: c=4 217.6 / 213.9 → 215.7 (0.0%), c=8 235.3 / 235.7 → 237.0 (+0.6%).
- The client "decode agg" column is unreliable here because of staggered 8K prefills (B c=4 shows 148 vs 110 on the base arms). It is kept raw in `summary.json` and not used for the verdict.
- TTFT at 8K: 2.02 / 8.04 / 16.04 s for B vs 2.03 / 8.09 / 16.11 s for the base mean.

### Memory

| | A1 base | B1 cand | A2 base |
|---|---|---|---|
| Peak RSS (server group, GiB) | 46.70 | 46.70 | 46.71 |
| Min MemAvailable (GiB) | 68.1 | 68.1 | 68.1 |
| Drafter head + scratch | 719.18 MiB | 719.18 MiB | 719.18 MiB |
| VRAM delta | — | **0 MiB** (the +147 MiB 2-bit copy is only allocated on the BF16 path) | — |
| memguard kills / OOM | 0 | 0 | 0 |

## 4. Summary for the release notes

`4e74c440 → 492674fb` on GB10 DGX Spark #1, 8K calibrated, DFlash2 card path, E2E agg tok/s: c=1 68.2 → 68.5, c=4 96.6 → 97.1, c=8 107.7 → 107.9.

- Parity: exact at c = 1, 4, 8, for DFlash2 and spec-0.
- Breakthrough: **no**. The candidate is neutral because the screen does not run on this path. It is INCONCLUSIVE for the lever itself.
- Next step: port the 2-bit screen to `dflash2_nvfp4.cpp`, or qualify it on a pack with an attached `dflash2` section.

## Files

- `summary.json`: `analyze.py` output for the three arms.
- `tier0/`: the ptxas diff receipt, the q80_screen ptxas records and the build log (`build.out.gz`).
- `harness/`: `build.sh`, `main.sh`, `parity.py`, `cmp.py`, `arm.sh`, `run_arm.py`, `speed_receipt.py`, `analyze.py`.
- `raw/parity/`: token IDs, commands, engine stderr, guard logs, and the A/A, A/B and cross-arm comparisons.
- `raw/prof/`: nsys kernel and NVTX summaries (CSV) for A and B.
- `raw/DF_*`: per-arm `receipt.json`, `bench.log`, `server.log`, `engine.arm.log` (the engine log trimmed to the arm's span), launch command, engine sha256, meminfo/vmstat, memguard log and telemetry.
- `raw/main.out`: the job log.
