# Internal run: #1263 rebase + Wave-8 kBT=16/64, A3B hc_fused router, zero_slot drain on GB10 (DGX Spark #2, sm_121)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

Collaborators (equal): Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: PASS (KEEP).** Candidate `private lab engine` `rebase/qwen4-1263-wave8-kbt16-hc-a3b` `6bd4e4148035` against its parent `40b560297b5a` (`rebase/qwen4-1263-dflash2-champions`), 2026-12-04.

| Gate | Result |
| --- | --- |
| Tier-0 ptxas, 3 modified CUDA TUs | PASS: 0 B stack, 0 B spill stores/loads, max static smem 512 B (cap 99 KiB) |
| Tier-0 full tree vs parent | PASS: identical (266 spill kernels, 37036 B stores, 83128 B loads, max smem 48128 B in both; all in untouched TUs) |
| Arm A unit tests | PASS: 4 of 4, 0 failures |
| Arm B greedy token-ID parity | PASS: 2560/2560 (5 x 512) vs parent, in two configs; also 2560/2560 vs parent `--spec 0` |
| Arm B solo zero_slot reset | PASS: repeated requests in one process reproduce their first run exactly |
| Arm C 8K speed, c=1/4/8 | No regression: c=4/c=8 within +-1.3%, c=1 step rate +2.2% |

## Setup

- Host DGX Spark #2, NVIDIA GB10 121 GiB unified memory, driver 595.99.02, kernel 7.0.0-1019-nvidia, CUDA 13.0.88.
- Both commits built on DGX Spark #2 with the same configuration: `-DBASALT_CUDA_CC=121 -DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_FLAGS=-Xptxas=-v`, `-j12`, ccache launcher (`build.sh`). FP4 targets compile for `121a-real` through the tree's own `BASALT_CUDA_ARCH_A`. Binary and input hashes are in `SHA256SUMS.txt`.
- Model `Qwen4-35B-A3B-NVFP4.basalt` (sha256 `3e69f13e...`, copied from DGX Spark #1 and hash-verified), drafter `RadixArk--Qwen4-35B-A3B-Dflash2` (byte-identical to DGX Spark #1's copy).
- Every GPU process ran under `memguard.sh` (2.5 GiB soft / 4 s hold / 1.0 GiB hard). No breach was logged; MemAvailable was 116 GiB before each load.

## Tier-0 (`tier0_ptxas.json`)

The three modified TUs were recompiled one at a time for both commits so that the ptxas output is not interleaved (`ptxas-*.log.gz`).

| TU | Kernels parent -> candidate | Stack | Spills | Max smem |
| --- | --- | --- | --- | --- |
| `src/prefill/fp4_dense.cu` | 9 -> 22 | 0 B | 0 B | 0 B |
| `src/models/qwen4exp/kernels/hc_fused.cu` | 21 -> 21 | 0 B | 0 B | 512 B |
| `src/models/qwen4exp/kernels/hc_fused_a3b.cu` | 18 -> 18 | 0 B | 0 B | 512 B |

Full tree (4 build targets): parent 4046 kernels, candidate 4059. Spill-bearing kernels, spill bytes, max stack (688 B) and max smem (48128 B) are equal in both. The pre-existing spills are the ones internal run measured on this toolchain.

## Arm A (`arm_a/`)

`fp4_dense_tma_test`, `hc_fused_parity 20 1 8 --check-only --stress 200`, `hc_fused_parity --a3b 20 1 8 --check-only --stress 200` and `mid_chain_parity` all exit 0 with 0 differing cases. Small-M (8/16/48/64/300) and product3 are bitwise equal to kBT=256.

## Arm B (`arm_b_parity/parity_report.json`)

Engine `--serve` protocol, `--max-context 8192 --expert-cache 10240 --prompt-cache 0`, 512 greedy tokens per request, five requests per process in the order conv, struct, prose, conv, struct. Requests 4 and 5 start at position 0 on a used slot, which is the solo zero_slot path.

| Comparison | Matched |
| --- | --- |
| candidate `--deterministic-parity --spec 8 --dflash2` vs parent, same flags | 2560/2560 |
| candidate, plus `--ple-io mapped --exp q80p_2048=1`, vs parent, same flags | 2560/2560 |
| each candidate arm vs parent `--spec 0 --ple-io ram` | 2560/2560 |
| candidate request 4 = request 1 and request 5 = request 2, both configs | equal |

Per-prompt parity is 512/512 on all five requests in every comparison.

One observation that does not affect output: on the struct prompt the candidate's drafter accepted 451 of 462 drafts where the parent accepted 450 of 469, so the DFlash2 draft proposals are not bit-identical to the parent's on that prompt. Verified output tokens are identical.

The same logs give an A/B with identical verify windows on conv and prose (accept counts equal): the candidate is 2.2% to 3.2% faster per request, and 3.3% (default) to 3.7% (mapped + q80p) faster over all five requests.

## Arm C (`arm_c/*/receipt.json`)

`speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --workloads code,prose,structured --max-tokens 400 --temperature 0 --reps 3`, server `--max-running 8 --max-context 8848 --expert-cache 10240 --vram-elastic --prompt-cache 0 --answer-room 0 --spec 8 --dflash2 <dir> --ple-io mapped --exp q80p_2048=1 --exp df2_max_t=<8|40>`. Values are the mean over the three workloads of the per-workload median. c=1 is stream tok/s, c=4 and c=8 are aggregate tok/s. Run order: parent t=8, candidate t=8, candidate t=40, parent t=40. All 36 cells passed the prompt-token check.

| Config | c | Parent 40b56029 | Candidate 6bd4e414 | Delta |
| --- | --- | --- | --- | --- |
| df2_max_t=8 | 1 | 100.75 | 98.98 | -1.8% |
| df2_max_t=8 | 4 | 92.79 | 94.01 | +1.3% |
| df2_max_t=8 | 8 | 103.41 | 103.03 | -0.4% |
| df2_max_t=40 | 1 | 91.71 | 99.14 | +8.1% |
| df2_max_t=40 | 4 | 90.93 | 91.30 | +0.4% |
| df2_max_t=40 | 8 | 103.17 | 102.36 | -0.8% |

The c=1 receipt numbers move with draft acceptance, which is not deterministic in this mode (tokens per window ranged 2.1 to 3.3 across requests). Normalised by tokens per window from `server.log` (`derived_step_rate.json`), c=1 verify steps per second are 38.56 -> 39.40 at t=8 and 38.33 -> 39.16 at t=40, +2.2% in both. Prefill at c=1 is 3737 -> 3769 tok/s.

Per workload (code / prose / structured):

| Arm | c=1 stream | c=4 agg | c=8 agg |
| --- | --- | --- | --- |
| parent t=8 | 90.53 / 107.29 / 104.42 | 93.86 / 92.58 / 91.94 | 104.70 / 103.15 / 102.38 |
| candidate t=8 | 97.82 / 94.67 / 104.45 | 94.03 / 95.27 / 92.73 | 104.74 / 102.89 / 101.45 |
| parent t=40 | 88.87 / 89.32 / 96.94 | 90.81 / 90.99 / 91.00 | 104.33 / 103.45 / 101.72 |
| candidate t=40 | 95.09 / 92.60 / 109.73 | 91.85 / 90.92 / 91.14 | 103.58 / 102.30 / 101.20 |

## Limits

- Each Arm C arm ran once (3 reps inside). A second ABBA pass and a `--deterministic-parity` 8K c=1 A/B were queued but not run, because the DGX Spark #2 lease was superseded on the fleet board during the screen (epoch 3 -> 4, internal run). The c=4 and c=8 deltas are therefore single-pass and have not been separated from run-to-run noise.
- The run without `--ple-io mapped` was not measured.
- df2_max_t=40 gives no gain over df2_max_t=8 at c=4/c=8 on either commit here.
