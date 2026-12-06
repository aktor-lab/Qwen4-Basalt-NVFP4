# GB10 (DGX Spark #4, sm_121a): wide M=16/32/64 Q8_0 MMA LM head `4cec02b5` vs RC1 `4e74c440` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: KEEP (Tier-2 PASS on sm_121a).** The candidate is exact-parity clean. In plain (spec 0) decode it clears the +5% bar at c=16 and c=32 on per-stream decode, with fully separated brackets. Every other cell is neutral, including all DFlash2 cells and plain c=1/4/8.

- **Plain c=32:** per-stream decode **10.22 → 11.59 tok/s (+13.4%)**. B1 and B2 (11.59 / 11.59) both sit above A1 and A2 (10.25 / 10.20). E2E aggregate 76.84 → 79.00 tok/s (+2.8%).
- **Plain c=16:** per-stream decode **17.35 → 18.91 tok/s (+9.0%)**. B1/B2 18.89 / 18.92 vs A1/A2 17.37 / 17.33. E2E aggregate +2.2%.
- **Protected c=1/4/8:** all cells within ±0.7% (M ≤ 8 uses the unchanged narrow kernel).
- **DFlash2 c=1..32:** neutral, except that DFlash2 c=1 reads −4.6% against mean(A1, A2). That gap comes from one outlier cell in the first arm (A1 structured 146.6 vs A2 122.4 and B1/B2 122.4). Against A2 the c=1 delta is −0.1%, and the code workload matches across all four arms (A1/B1/B2/A2 131.15 / 130.85 / 130.97 / 131.17). DFlash2 c=16/32 shows no gain either: the per-stream rate stays flat (10.85 vs 10.88 at c=32) and E2E moves −0.1%. The plain-mode win does not carry over to the DFlash2-configured server at these widths. Finding out why (for example with an nsys dispatch check of which LM-head kernel the DFlash2 server launches at c ≥ 8) is a follow-up, not a blocker.
- **Exact greedy parity:** **27,392 / 27,392 token IDs.** spec 0 matched 13,696/13,696 and DFlash2 matched 13,696/13,696. The check covered 107 streams per mode, base vs candidate, with 0 differing streams (`fast_gate.py --tier 1 --parity-first --quality-mode exact` → PASS).
- **Tier-0 (ptxas, matched pair built on DGX Spark #4):** no new or increased spill/stack record. The only added record is `native_q80_mma_wide_kernel`: 208 regs, 16,896 B static smem (≤ 99 KiB), 0 stack, 0 spill stores/loads. The absolute `check-ptxas` reports 762 violations for **both** binaries, all of them pre-existing in 4e74c440 (37,036 B spill stores / 20,472 B stack in other units). The relative gate is the binding one (`tier0/tier0-delta.json`).

| | |
|---|---|
| Card / lane | DGX Spark #4 (DGX Spark GB10, sm_121a, 121 GiB unified) |
| Candidate | `private lab engine` `4cec02b51f78600f31088c925dfa4a4ed8fbbda9` (basalt sha256 `643af94a6aff67f3799a5ae81a4180f4b0e5f31508e9d874675a961c4188f752`) |
| Baseline | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` (basalt sha256 `8b3b98d061d3877885a8f3a81e4912bdaa20b820762ae2cb7a8ffa37fd6b9e4a`) |
| Build | Both binaries built on DGX Spark #4 with the same toolchain: CUDA 13.0.88, GCC 13.3.0, Ninja, `-DBASALT_MODELS=qwen4exp`, `121a-real`, `-Xptxas=-v`. Source diff: `src/kernels/cuda/native_mmvq.cu` only (+105 lines), no edits made here. |
| Model | `Qwen4-35B-A3B-NVFP4.basalt`, sha256 `e8aa71d29047e1a1215e8f401e58ee65a1f58c4d171fa835b27f1477223af0f5` (copied from RTX 5090 box). DFlash2 = `RadixArk--Qwen4-35B-A3B-Dflash2` (`model.safetensors` `50dd263e…`) |
| Driver | 580.178.04 |
| Guard | `memguard.sh` at 2.5 GiB soft / 4 s hold / 1.0 GiB hard on every parity and ABBA process group. No kills. Lowest MemAvailable across all arms was 62.7 GiB. |
| Prefill | Not optimised or benchmarked (Owner Directive). TTFT is recorded only as a side effect of the 8K requests. |

## 1. Exact parity (`parity/`, `fast_gate.json`)

The engine's own `tools/batch_identity.py` ran for each binary with the GB10 card flags. Each run covered a 1-slot reference over conv/struct/prose, then 4, 16 and 32 slots, each slot both alone and together, at 128 tokens and temperature 0. Oracle: every candidate stream must equal the base stream at the same slot count.

| Mode | Streams | Tokens equal | Differing streams | Together tok/s base → cand (4 / 16 / 32 slots, short prompts) |
|---|---:|---:|---:|---|
| spec 0 | 107 | 13,696 / 13,696 | 0 | 97.9 → 96.7 / 144.7 → 150.2 / 113.7 → 148.0 |
| DFlash2 (spec 8) | 107 | 13,696 / 13,696 | 0 | 152.0 → 150.7 / 201.6 → 201.9 / 176.7 → 229.7 |

DFlash2 was actively drafting during the reference runs (77/214, 114/126 and 71/237 drafts accepted, identical on both binaries). Within each binary, alone vs together differs for the conv/prose slots on **both** base and candidate (`BATCH DIFFERS`). This is the GB10 batch non-invariance already recorded in internal runs, not a candidate regression.

## 2. 8K decode + concurrency ABBA (`abba/`, `abba_summary.json`)

- Cold, bracketed A1/B1/B2/A2 (A = 4e74c440, B = 4cec02b5). Every arm started a fresh `serve.server`. DFlash2 arms ran 22:00–22:46 CET and plain arms 22:46–23:33 CET. All 8 arms finished rc=0 with 0 invalid cells.
- Settings: `speed_receipt.py --profile iterate`, calibrated 8K prompts (8,225–8,237 tokens), workloads code and structured, 200 output tokens, 2 reps, c = 1, 4, 8, 16, 32.
- Flags: `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-running 32 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`, with `--spec 0` (plain) or `--spec 8 --dflash2 …`.
- Metric: per-stream decode tok/s is the median over workloads of `median_stream_tok_s`. Base = mean(A1, A2), cand = mean(B1, B2). E2E aggregate (`median_agg_tok_s`) includes the 8K prefill/TTFT, which dominates at high c (TTFT ≈ 64 s at c=32).

| Mode | c | per-stream decode A1 / B1 / B2 / A2 | base → cand | Δ | brackets separate | E2E agg base → cand | Δ |
|---|---:|---|---|---:|---|---|---:|
| DFlash2 | 1 | 138.86 / 126.60 / 126.70 / 126.80 | 132.83 → 126.65 | −4.65% (vs A2 −0.12%) | yes (A1 outlier) | 56.25 → 54.75 | −2.68% |
| DFlash2 | 4 | 55.20 / 54.50 / 55.92 / 55.95 | 55.58 → 55.21 | −0.67% | no | 67.24 → 67.35 | +0.16% |
| DFlash2 | 8 | 29.19 / 28.98 / 29.27 / 29.39 | 29.29 → 29.13 | −0.55% | no | 69.90 → 69.73 | −0.24% |
| DFlash2 | 16 | 18.43 / 18.38 / 18.36 / 18.43 | 18.43 → 18.38 | −0.30% | (by 0.01) | 74.55 → 74.46 | −0.12% |
| DFlash2 | 32 | 10.86 / 10.84 / 10.85 / 10.91 | 10.88 → 10.85 | −0.34% | (by 0.01) | 77.58 → 77.49 | −0.12% |
| Plain | 1 | 68.73 / 68.82 / 68.66 / 68.83 | 68.78 → 68.74 | −0.05% | no | 40.43 → 40.41 | −0.04% |
| Plain | 4 | 37.63 / 37.64 / 38.23 / 38.04 | 37.83 → 37.93 | +0.26% | no | 60.24 → 60.31 | +0.10% |
| Plain | 8 | 27.77 / 27.81 / 27.84 / 27.95 | 27.86 → 27.83 | −0.13% | no | 69.16 → 69.12 | −0.05% |
| **Plain** | **16** | 17.37 / **18.89 / 18.92** / 17.33 | 17.35 → **18.91** | **+8.99%** | **yes** | 73.73 → 75.36 | +2.21% |
| **Plain** | **32** | 10.25 / **11.59 / 11.59** / 10.20 | 10.22 → **11.59** | **+13.37%** | **yes** | 76.84 → 79.00 | +2.81% |

Metric caveat: `median_agg_decode_tok_s` (total decode tokens / decode span) is bimodal at c ≥ 4 with 8K prompts. The span depends on how the serialized prefills overlap the first decodes, so one plain c=16 base arm reads 76.5 (code) vs 197.7 (structured). Same-binary arms swing by up to 50%, so that metric is not used for the verdict (it is still in `abba_summary.json`).

Cross-check with internal run (RTX PRO 4500, sm_120a): plain 8K c=32 aggregate decode +6.56%. On GB10 the per-stream gain at c=32 is larger (+13.4%). This fits GB10's lower memory bandwidth: re-reading the ~540 MB Q8_0 LM head `ceil(rows/8)` times per step costs proportionally more there.

## Reproduction

`harness/` holds the build script (`build153.sh`), the Tier-0 diff (`ptxas-diff.py`), the parity gate (`gate.sh`, `parity153.py`), the ABBA driver (`abba.sh`, `arm.sh`, `run_arm.py`) and the memguard wrapper (`guarded.sh`). `analyze.py abba` regenerates the tables. Every launch went through `the internal benchmark runner run --gpu DGX Spark #4`.

Notes for the next GB10 cross-arch run:
- `basalt_build.sh` does not pass `BASALT_MODELS`. Pre-configure with `-DBASALT_MODELS=qwen4exp`.
- The binary links to `<src>/bin/basalt`, outside the build dir, so the script's CAS `find` misses it. Stage by hand.
- DGX Spark #4's `spark-speicherwaechter` kills `rsync`/`scp` when MemFree < 8 GiB and Cached > 20 GiB. For large copies, use an `O_DIRECT` `dd` pipe.
