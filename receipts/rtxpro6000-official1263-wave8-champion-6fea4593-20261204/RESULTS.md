# RTX PRO 6000 Blackwell 96 GB (`RTX PRO 6000 box`) — internal run Tier-3 Cold ABBA: Wave-8 + `basalt main` (`9de6226b`) DFlash2 Champion (`6fea459319`) vs `6bd4e41480` on Official `#1263` Pack, 2026-12-04

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict: KEEP (Parity-clean / speed-neutral rebase on RTX PRO 6000; NOT a >=+5% breakthrough over `6bd4e41480`).**
> - **Tier-1 Exact Greedy Parity (`--deterministic-parity`)**: **100% PASS** across every tested mode (`--spec 0`, explicit `--dflash2`, `--drafter dflash2 --dflash2`, and `--drafter mtp`): **768/768** solo + consecutive pos-0 `zero_slot` (`conv/struct/prose` ×2, **384/384** `[3..5]` vs `[0..2]` repeat exact) and **512/512** `c=4` held batch (`conv/struct/prose/code`).
> - **Cold Bracketed ABBA (8192 ctx, `a3b_down_stream_min=65, df2_max_t=8, q80p_2048=0`)**: Speed-neutral within ±0.8% noise across all 8 measured cells (`c=1,4,8` DFlash2, `c=1,4,8` MTP, and `c=32,64` DFlash2) with identical VRAM (`23,126 MiB` / `23,032 MiB` / `37,306 MiB`) and zero resource-limited cells or OOMs up to `c=64` (`2,114.45` agg decode tok/s, >60 GiB VRAM headroom).
> - **PRO 6000 `df2_max_t=8` lane note**: Compared against internal run's `df2_max_t=40` bracket on `6bd4e41480`, holding `df2_max_t=8` improves PRO 6000 `c=4` from `461.19 / 889.09` to **`485.78 / 957.52` tok/s (+5.3% E2E / +7.7% decode)** and `c=8` from `528.34 / 1144.43` to **`551.71 / 1215.40` tok/s (+4.4% E2E / +6.2% decode)** while saving ~532 MiB VRAM (`23,126` vs `23,658` MiB).

---

## Provenance

- **Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` (T400 skipped), power limit locked at `600.00 W`.
- **Queue Card:** `queue/basalt-sm120/000-rebase-main-9de6226b-wave8-champion-sm120.json` (internal run, `lease_epoch=9`, `worker=rtxpro6000-pro6000-wave8-champion-6fea4593`, `needs_build=false`; shared card left open for `RTX 5090 box`).
- **Official Pack:** `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, Apache-2.0)
  - **SHA-256 (verified):** `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`
  - **Note on `--drafter dflash2`:** The official `#1263` pack has MTP embedded and no embedded `dflash2` section (`--drafter dflash2` without `--dflash2` exits `rc=2`: `has no dflash2 section` on both baseline and candidate). External NVFP4-planed DFlash2 drafter path: `/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2` (`model.safetensors` SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`).
- **Baseline (`A`, `6bd4e41480`):** `6bd4e4148035c62dc48501e44976f39dec952ab3` (`rtxpro6000:/scratch/work/optbot52/reference-portable/basalt`)
  - **SHA-256 (verified):** `41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463`
- **Candidate (`B`, `6fea459319`):** `6fea45931921c69e71ea48935dcafc3044f28420` (`private lab engine`, `rebase/qwen4-main-9de6226b-wave8-champion`, `rtxpro6000:/scratch/cas/13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05/basalt`)
  - **SHA-256 (verified):** `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05`
- **Fixed Lane Settings (all arms):** `--kv int8 --ple-io direct --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200 --pool-workers 4 --prefill-cpu-share 0 --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0`.

---

## 1. Parity-First Gate (Exact Greedy Token-ID Parity)

Compares candidate `6fea459319` against baseline `6bd4e41480` (`--spec 0`) with `--deterministic-parity --kv int8 --prompt-cache 0 --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0` on the official `#1263` pack:
- **Solo + `zero_slot`:** 6 consecutive position-zero `GEN` requests (`conv`, `struct`, `prose`, `conv`, `struct`, `prose` × 128 tokens = **768 IDs**) on the reused solo slot, verifying both cross-binary match and `[3..5]` vs `[0..2]` repeat (**384 IDs**).
- **Batch `c=4`:** 4 held `BGEN` requests (`conv`, `struct`, `prose`, `code` × 128 tokens = **512 IDs**).

| Arm | Solo + `zero_slot` vs `6bd4e41480` (`--spec 0`) | `zero_slot` Repeat `[3..5]` vs `[0..2]` | `c=4` Batch vs `6bd4e41480` (`--spec 0`) | Verdict |
|---|---|---|---|---|
| `6bd4e41480` (`--spec 0`, oracle) | 768/768 (ref) | **384/384 exact** | 512/512 (ref) | PASS |
| `6bd4e41480` (explicit `--dflash2`) | **768/768 exact** | **384/384 exact** | **512/512 exact** | PASS |
| `6fea459319` (`--spec 0`) | **768/768 exact** | **384/384 exact** | **512/512 exact** | PASS |
| `6fea459319` (explicit `--dflash2`) | **768/768 exact** | **384/384 exact** | **512/512 exact** | PASS |
| `6fea459319` (`--drafter dflash2 --dflash2`) | **768/768 exact** | **384/384 exact** | **512/512 exact** | PASS |
| `6fea459319` (`--drafter mtp`) | **768/768 exact** | **384/384 exact** | **512/512 exact** | PASS |
| `--drafter dflash2` alone (base & cand) | `rc=2` (`has no dflash2 section`) | — | — | Expected |

---

## 2. Cold Bracketed ABBA Benchmarks (8192 Context)

Three cold 4-arm brackets (`A1 → B1 → B2 → A2`) on `RTX PRO 6000 box`, 8192-token calibrated prompts (`--calibrate-prompts --nonce-seed abba-v1`), workloads `code, prose, structured`, 3 reps × 400 tokens, `temperature=0.0`, power limit `600.0 W` on all 12 launches.

### Bracket 1: DFlash2 (`--dflash2 /data/hf/RadixArk--Qwen4-35B-A3B-Dflash2 --spec 8 --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0`, `max-running=8`, `max-context=131072`)

| Concurrency | Baseline `6bd4e41480` E2E / Agg Decode (tok/s) | Candidate `6fea459319` E2E / Agg Decode (tok/s) | Delta `B` vs `A` (E2E / Decode) | Cand Acc / Kept (`dl` / agg) | Cand Passes/s / Win (ms) | Peak VRAM (`A` / `B`) |
|---|---|---|---|---|---|---|
| **c=1** | 330.26 / 493.93 (code 320.59/471.26, prose 339.72/515.66, struct 330.46/494.87) | **329.32 / 493.03** (code 319.05/469.43, prose 338.92/514.86, struct 329.99/494.80) | -0.28% / -0.18% | 38.67% / 2.522 (2.52) | 195.49 / 5.115 ms | 23,126 / 23,126 MiB |
| **c=4** | 484.36 / 958.42 (code 486.11/958.96, prose 487.20/965.12, struct 479.76/951.18) | **485.78 / 957.52** (code 485.17/952.16, prose 485.98/959.22, struct 486.19/961.18) | +0.29% / -0.09% | 64.36% / 1.665 (6.66) | 143.77 / 6.956 ms | 23,126 / 23,126 MiB |
| **c=8** | 550.92 / 1218.13 (code 554.02/1235.72, prose 550.12/1208.44, struct 548.63/1210.24) | **551.71 / 1215.40** (code 556.62/1234.68, prose 547.62/1205.28, struct 550.90/1206.24) | +0.14% / -0.22% | 33.16% / 1.000 (8.00) | 151.93 / 6.582 ms | 23,126 / 23,126 MiB |

### Bracket 2: MTP (`--drafter mtp --spec 8 --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0`, `max-running=8`, `max-context=131072`)

| Concurrency | Baseline `6bd4e41480` E2E / Agg Decode (tok/s) | Candidate `6fea459319` E2E / Agg Decode (tok/s) | Delta `B` vs `A` (E2E / Decode) | Cand Acc / Kept (`dl` / agg) | Cand Passes/s / Win (ms) | Peak VRAM (`A` / `B`) |
|---|---|---|---|---|---|---|
| **c=1** | 323.01 / 479.50 | **323.24 / 481.31** | +0.07% / +0.38% | 66.06% / 1.839 (1.84) | 261.72 / 3.821 ms | 23,032 / 23,032 MiB |
| **c=4** | 435.28 / 788.83 | **438.61 / 783.93** | +0.77% / -0.62% | 42.39% / 1.215 (4.86) | 161.30 / 6.200 ms | 23,032 / 23,032 MiB |
| **c=8** | 541.17 / 1177.08 | **539.74 / 1174.87** | -0.26% / -0.19% | 22.68% / 1.000 (8.00) | 146.86 / 6.809 ms | 23,032 / 23,032 MiB |

### Bracket 3: High-Concurrency DFlash2 (`c=32,64`, `max-running=64`, `max-context=16384`, `df2_max_t=8`)

Zero resource-limited cells, zero OOMs, zero preemptions; elastic KV ceiling `1,048,576` cells, mean GPU power draw `543.8–545.6 W` (`600.0 W` limit).

| Concurrency | Baseline `6bd4e41480` E2E / Agg Decode (tok/s) | Candidate `6fea459319` E2E / Agg Decode (tok/s) | Delta `B` vs `A` (E2E / Decode) | Cand Acc / Kept (`dl` / agg) | Cand Passes/s / Win (ms) | Peak VRAM (`A` / `B`) |
|---|---|---|---|---|---|---|
| **c=32** | 627.86 / 1719.95 | **624.63 / 1707.09** | -0.51% / -0.75% | 66.52% / 1.688 (54.02) | 31.60 / 31.646 ms | 37,290 / 37,306 MiB |
| **c=64** | 679.42 / 2119.04 | **678.53 / 2114.45** | -0.13% / -0.22% | 7.02% / 1.000 (64.00) | 33.04 / 30.266 ms | 37,290 / 37,306 MiB |

---

## Artifacts

- `parity/parity_summary.json`
- `abba/abba_summary.json`, `abba/*.receipt.json`, `abba/*.cmd.json`
- `scripts/run_parity.py`, `scripts/run_abba.py`
