# RTX PRO 6000 Blackwell 96 GB (`RTX PRO 6000 box`) — internal run Tier-3 Cold ABBA: Wave-8 `kBT=16/64` + A3B `hc_fused` (`6bd4e41480`) vs `40b560297b` on Official `#1263` Pack, 2026-12-04

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Verdict: KEEP / PASS (Tier-3 Flagship Qualification).**

## Provenance

- **Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` (T400 skipped).
- **Queue Card:** `queue/basalt-sm120/010-rebase-1263-wave8-kbt16-hc-a3b-pro6000-tier3.json` (internal run, `lease_epoch=8`, `worker=rtxpro6000-pro6000-wave8-6bd4e414-tier3`, auto-promoted from RTX 5090 Tier-2 PASS).
- **Official Pack:** `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, Apache-2.0)
  - **SHA-256 (verified):** `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`
- **Baseline (`40b560297b`):** `40b560297b5a9730c86497d266a8801aacdb2d17` (`private lab engine`)
  - **Binary:** `/scratch/work/basalt-1263-rebase/repo/bin/basalt`
  - **SHA-256:** `a05e43283d9bbb2b8fade0980a1afd7c3b6733772a627960f0f0f8932061802d`
- **Candidate (`6bd4e41480`):** `6bd4e4148035c62dc48501e44976f39dec952ab3` (`private lab engine`, `rebase/qwen4-1263-wave8-kbt16-hc-a3b`)
  - **Built & CAS-staged on `RTX PRO 6000 box` (`sm_120`, `BASALT_MODELS=qwen4exp`):** `/scratch/cas/e06de49385398e9b8f1a09081efc64d97826fd1a9dace11088b39c9f6e654e70/basalt`
  - **SHA-256:** `e06de49385398e9b8f1a09081efc64d97826fd1a9dace11088b39c9f6e654e70`

---

## 1. Parity-First Gate (Exact 1024-ID Greedy Token-ID Parity)

4 solo `GEN` (`conv`, `struct`, `prose`, `code`) + 4 held `BGEN` × 128 greedy token IDs = **1024 IDs**, `--kv int8 --ple-io direct --prompt-cache 0`, on the official `#1263` pack:

| Comparison vs `40b560297b` (`--spec 0`) | Result |
|---|---|
| `6bd4e41480` (`--spec 0`) | **1024/1024 exact** |
| `6bd4e41480` (`--spec 8 --drafter mtp`) | **1024/1024 exact** |
| `6bd4e41480` (`--spec 8 --dflash2 /data/hf/RadixArk--Qwen4-35B-A3B-Dflash2 --exp df2_max_t=40`) | **1024/1024 exact** |

All three candidate modes match `40b560297b` (`--spec 0`) bit-for-bit (**1024/1024**).

---

## 2. Cold Bracketed ABBA Benchmarks (8192 Context, `c=1,4,8`)

Two cold 4-arm brackets (`A1 → B1 → B2 → A2`) on `RTX PRO 6000 box`, `--kv int8 --ple-io direct --spec 8 --max-context 131072 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --pool-workers 4 --prefill-cpu-share 0`, workloads `code, prose, structured`, 3 reps × 400 tokens, `--calibrate-prompts --nonce-seed abba-v1`, `temperature=0.0`.

### Bracket 1: `--drafter mtp` (`40b560297b` vs `6bd4e41480`)

| Concurrency | Baseline `40b560297b` E2E / Decode (tok/s) | Candidate `6bd4e41480` E2E / Decode (tok/s) | Delta `6bd4` vs `40b5` (E2E / Decode) |
|---|---|---|---|
| **c=1** | 320.25 / 471.70 (code 320.75/471.42, prose 323.14/477.72, struct 316.87/465.95) | **324.52 / 481.23** (code 327.01/486.13, prose 325.44/484.06, struct 321.10/473.51) | **+1.33% / +2.02%** |
| **c=4** | 442.09 / 792.76 (code 437.26/777.56, prose 447.39/813.18, struct 441.63/787.54) | 436.94 / 791.74 (code 433.99/784.60, prose 435.89/792.42, struct 440.94/798.20) | -1.16% / -0.13% |
| **c=8** | 548.25 / 1187.49 (code 551.36/1203.24, prose 547.42/1185.04, struct 545.97/1174.20) | 544.49 / 1185.57 (code 543.11/1198.00, prose 546.36/1184.28, struct 544.00/1174.44) | -0.69% / -0.16% |
| **Peak VRAM** | 23,034 MiB | **23,032 MiB** | **-2 MiB** |

*(internal run reference MTP baseline on `cafda9ea`: c=1 `320.61/471.76`, c=4 `437.83/784.43`, c=8 `547.29/1187.09`.)*

### Bracket 2: `--dflash2 /data/hf/RadixArk--Qwen4-35B-A3B-Dflash2 --exp df2_max_t=40` (`40b560297b` vs `6bd4e41480`)

| Concurrency | Baseline `40b560297b` E2E / Decode (tok/s) | Candidate `6bd4e41480` E2E / Decode (tok/s) | Delta `6bd4` vs `40b5` (E2E / Decode) |
|---|---|---|---|
| **c=1** | 317.33 / 466.58 (code 308.56/446.61, prose 325.38/485.25, struct 318.04/467.89) | **330.42 / 494.80** (code 320.79/472.61, prose 339.47/515.81, struct 331.01/495.98) | **+4.13% / +6.05%** |
| **c=4** | 459.01 / 878.76 (code 449.42/858.82, prose 458.45/888.76, struct 469.16/888.70) | **461.19 / 889.09** (code 456.37/892.42, prose 460.19/888.82, struct 467.00/886.04) | **+0.47% / +1.18%** |
| **c=8** | 528.93 / 1153.65 (code 522.65/1121.44, prose 534.04/1196.04, struct 530.10/1143.48) | 528.34 / 1144.43 (code 522.12/1115.24, prose 533.06/1186.12, struct 529.84/1131.92) | -0.11% / -0.80% |
| **Peak VRAM** | 23,672 MiB | **23,658 MiB** | **-14 MiB** |

*(internal run reference DFlash2 `hc_block_input` c=4 baseline: `466.22 / 850.66`.)*

---

## Conclusion

- **PASS / KEEP:** `6bd4e41480` achieves **1024/1024 exact parity** across `spec=0`, `mtp`, and `dflash2` on the official `#1263` pack, and delivers a clean **+4.13% E2E / +6.05% decode** c=1 speedup under DFlash2 (`330.42 / 494.80 tok/s`, surpassing MTP at c=1 on RTX PRO 6000) plus **+1.33% E2E / +2.02% decode** at c=1 under MTP (`324.52 / 481.23 tok/s`), while holding c=4 (+0.47% E2E / +1.18% decode DFlash2; -1.16% E2E / -0.13% decode MTP) and c=8 (-0.11% E2E / -0.80% decode DFlash2; -0.69% E2E / -0.16% decode MTP) flat within ~1% and saving 2–14 MiB VRAM.

## Artifacts

- `parity/parity_summary.json`
- `abba/abba_summary.json`, `abba/*.receipt.json`, `abba/*.cmd.json`
- `scripts/run_parity.py`, `scripts/run_abba.py`
