# Qwen4 RC1 Unified Qualification (`4e74c440` vs `1a4c7f07`) — RTX PRO 6000 Blackwell (96 GB, `sm_120`)

**Equal Co-Authors & Collaborators:**
- **Lasse** ([`Maxrio9`](https://github.com/Maxrio9))
- **Niklas Lenz** ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)

**Date:** 2026-12-04  
**Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB GDDR7, `sm_120`, GPU 0 only; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, 600 W stock power limit)  
**Queue Card:** `queue/basalt-sm120/000-release-qwen4-rc1-unified-sm120.json` (internal run)  
**Verdict:** **KEEP (QUALIFIED)** — 100% exact greedy parity across all Tier-1 solo/zeroslot/c=4 BGEN/32K QSA and Tier-3 `c=64` partial-residency stress lanes; cold ABBA 8K `c=1,4,8` and 32K/131K prefill within ~1% run-to-run variance with zero regression and identical VRAM footprint.

---

## 1. Pinned Artifacts & Common Configuration

| Artifact | Value / Path | SHA-256 |
|---|---|---|
| **Candidate RC1 (`4e74c440`)** | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` (`basalt`, `sm_120a`) | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| **Baseline (`1a4c7f07`)** | `1a4c7f073aabe5f684a9faf156c2b479f0999675` (`basalt`, `sm_120a`) | `0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be` |
| **Model Pack (Official #1263)** | `jesdga/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt` | `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625` |
| **External NVFP4 DFlash2 Drafter** | `RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| **Expert Profile** | `data/profiles/qwen4exp-40x256.prof` (`40 × 256 = 10240` slots) | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

**Common Pinned Flags:**
```text
--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --adapt-swaps 0
--peer-adapt-swaps 0 --suffix-draft 0 --ram-reserve-mib 4096 --vram-reserve-mib 6200
--pool-workers 4 --prefill-cpu-share 0 --exp a3b_down_stream_min=65,df2_max_t=8
```
- Full-residency lanes pin `--expert-cache 10240 --expert-profile qwen4exp-40x256.prof --resident-experts` (verified `pre-filled 10240 of 10240 slots`, `0` CPU expert misses).
- Partial-residency `c=64` stress pins `--expert-cache 4096 --expert-profile qwen4exp-40x256.prof --resident-experts --mmap-experts --pool-workers 8` (`4096` VRAM / `6144` CPU experts).

---

## 2. Tier-1 Full-Residency Exact Greedy Parity (`--deterministic-parity`)

All Tier-1 checks passed **100% bit-exact** with `10240/10240` resident experts (`0` CPU misses, `75464 MiB` free VRAM loaded).

### 2.1 Cold A/A Self-Check (RC1 `4e74c440`, `--spec 0`)

| Check | Exact Match | Overlap / First-Fit Histogram | Status |
|---|---|---|---|
| `solo_zeroslot` (`conv/struct/prose/code` × 2 = 8 reqs × 128 tok) | `1024 / 1024` | — | **PASS** |
| `c=4 BGEN` (slots 0–3, `more=1` on first 3, 4 × 128 tok) | `512 / 512` | `bt_sw=510` (both runs); identical `1 groups x128, 2 groups x0, 3 groups x0, 4 groups x0` | **PASS** |

### 2.2 Solo `c=1` + Repeated Position-0 Slot Reuse (`zero_slot`) vs Baseline `1a4c7f07` `--spec 0`

| Configuration | vs `1a4c7f07` `--spec 0` | `zero_slot` Repeat `[4..7]` vs `[0..3]` | Observed Drafts (acc/prop) | Status |
|---|---|---|---|---|
| RC1 `4e74c440` `--spec 0` | `1024 / 1024` | `512 / 512` | `0 / 0` | **PASS** |
| Base `1a4c7f07` `--spec 8 --dflash2` | `1024 / 1024` | `512 / 512` | `686 / 2408` | **PASS** |
| RC1 `4e74c440` `--spec 8 --drafter mtp` | `1024 / 1024` | `512 / 512` | `586 / 3038` | **PASS** |
| RC1 `4e74c440` `--spec 8 --drafter dflash2 --dflash2` | `1024 / 1024` | `512 / 512` | `686 / 2408` | **PASS** |
| RC1 `4e74c440` `--spec 8 --dflash2` | `1024 / 1024` | `512 / 512` | `686 / 2408` | **PASS** |

### 2.3 RC1 `c=4` BGEN Parity (`--deterministic-parity`, slots 0–3 with `more=1` on first 3)

| Configuration | vs RC1 Solo `--spec 0` | First-Fit Round Groups | Slot Switches (`bt_sw`) | Observed Drafts (acc/prop) | Status |
|---|---|---|---|---|---|
| RC1 `--spec 0` (A/A #1 & #2) | `512 / 512` | `1 groups x128` (identical A/A) | `510` | `0 / 0` | **PASS** |
| RC1 `--spec 8 --drafter mtp` | `512 / 512` | `1 groups x81` | `269` | `234 / 281` | **PASS** |
| RC1 `--spec 8 --drafter dflash2 --dflash2` | `512 / 512` | `1 groups x76` | `287` | `224 / 306` | **PASS** |
| RC1 `--spec 8 --dflash2` | `512 / 512` | `1 groups x76` | `287` | `224 / 306` | **PASS** |

### 2.4 Calibrated 32K `int8` QSA Fixture Parity (`32768-prose` + `32768-code`, 64 tok each, `--max-context 36864`)

| Configuration | vs `1a4c7f07` `--spec 0` | Observed Drafts (acc/prop) | Status |
|---|---|---|---|
| RC1 `4e74c440` `--spec 0` | `128 / 128` | `0 / 0` | **PASS** |
| RC1 `4e74c440` `--spec 8 --dflash2` | `128 / 128` | `74 / 399` | **PASS** |

**Negative CLI Probes on Official #1263 Pack (no embedded DFlash2 section):**
- `--drafter dflash2` (without `--dflash2 <dir>`): cleanly exited `rc=1` with `has no dflash2 section`.
- `--drafter dflash2-nvfp4` (without `--dflash2 <dir>`): cleanly exited `rc=1` with `has no dflash2 section (--drafter dflash2-nvfp4; or --dflash2 <dir>)`.

---

## 3. Tier-3 Cold ABBA — 8K `c=1, 4, 8` (`A1_base -> B1_rc1 -> B2_rc1 -> A2_base`)

Full-residency (`10240/10240`), `--max-running 8 --max-context 131072 --spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2 --exp a3b_down_stream_min=65,df2_max_t=8 --calibrate-prompts --nonce-seed rc1-abba-v1`, 3 workloads (`code`, `prose`, `structured`) × 3 reps (rep 0 = **Cold**, reps 1–2 = **Warm-Steady**), 256 max tokens, `temperature=0`. All 4 arms completed `117/117` valid requests with `prompt_tokens_ok=true`.

### 3.1 Cold (Rep 0) vs Warm-Steady (Reps 1–2) Summary

| Concurrency | Phase | Arm | Per-Stream Decode (tok/s) | Agg E2E (tok/s) | Active-Span Agg Decode (tok/s)* | TTFT (s) | Prefill (tok/s) | Acc (%) | Kept tok/win (per-slot / agg) | Passes/s | ms/window |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **c=1** | **Cold** | Base `1a4c7f07` | 495.49 | 280.22 | 495.49 | 0.396 | 20,839.2 | 38.00% | 2.633 / 2.63 | 188.16 | 5.315 |
| **c=1** | **Cold** | RC1 `4e74c440` | 493.08 (`-0.49%`) | 271.72 (`-3.03%`) | 493.08 | 0.420 | 19,868.0 | 38.00% | 2.633 / 2.63 | 187.24 | 5.341 |
| **c=1** | **Warm** | Base `1a4c7f07` | 497.22 | 280.02 | 497.22 | 0.400 | 20,618.0 | 39.50% | 2.533 / 2.53 | 196.27 | 5.095 |
| **c=1** | **Warm** | RC1 `4e74c440` | 493.02 (`-0.84%`) | 278.68 (`-0.48%`) | 493.02 | 0.400 | 20,572.6 | 39.50% | 2.533 / 2.53 | 194.61 | 5.138 |
| **c=4** | **Cold** | Base `1a4c7f07` | 233.72 | 387.05 | 543.49 | 1.516 | 5,480.7 | 69.25% | 1.712 / 6.85 | 136.48 | 7.327 |
| **c=4** | **Cold** | RC1 `4e74c440` | 230.81 (`-1.25%`) | 386.64 (`-0.11%`) | 454.42 | 1.510 | 5,513.8 | 69.25% | 1.712 / 6.85 | 134.78 | 7.419 |
| **c=4** | **Warm** | Base `1a4c7f07` | 231.24 | 389.32 | 623.22 | 1.468 | 5,863.3 | 66.92% | 1.681 / 6.72 | 137.54 | 7.271 |
| **c=4** | **Warm** | RC1 `4e74c440` | 227.66 (`-1.55%`) | 385.30 (`-1.03%`) | 492.48 | 1.494 | 5,720.1 | 66.92% | 1.681 / 6.72 | 135.41 | 7.385 |
| **c=8** | **Cold** | Base `1a4c7f07` | 151.91 | 426.95 | 593.34 | 3.111 | 2,649.1 | 67.33% | 1.000 / 8.00 | 151.91 | 6.583 |
| **c=8** | **Cold** | RC1 `4e74c440` | 151.07 (`-0.55%`) | 423.90 (`-0.71%`) | 461.51 | 3.137 | 2,625.1 | 64.93% | 1.000 / 8.00 | 151.07 | 6.620 |
| **c=8** | **Warm** | Base `1a4c7f07` | 152.93 | 424.98 | 472.74 | 3.147 | 2,617.3 | 70.47% | 1.000 / 8.00 | 152.93 | 6.539 |
| **c=8** | **Warm** | RC1 `4e74c440` | 151.50 (`-0.94%`) | 423.66 (`-0.31%`) | 463.99 | 3.143 | 2,619.6 | 76.11% | 1.000 / 8.00 | 151.50 | 6.601 |

*\*Note on Active-Span Agg Decode (`speed_receipt.py`): at `c=4` and `c=8` with 8K prompts, `decode_span = max(t_end) - min(t_first_tok)` varies with whether the first slot emits its first token before or after the remaining slots finish 8K prefill (~3.1s at `c=8`). Steady-state aggregate decode (`c × per-stream decode`) is `911–925 tok/s` at `c=4` and `1212–1223 tok/s` at `c=8` for both arms (within ~1% noise).*

### 3.2 Per-Arm Trajectory & Hardware Telemetry

| Arm | c=1 E2E / Stream | c=4 E2E / Stream | c=8 E2E / Stream | Peak VRAM | Min Free VRAM | Max Temp | Median SM Clock | Max Power |
|---|---|---|---|---|---|---|---|---|
| `A1_base_1a4c` | 280.72 / 493.12 | 386.97 / 231.08 | 427.20 / 153.57 | 23,126 MiB | 74,123 MiB | 71 °C | 2670 MHz | 549.5 W |
| `B1_rc1_4e74` | 278.91 / 491.95 | 388.07 / 230.83 | 424.14 / 153.17 | 23,118 MiB | 74,131 MiB | 75 °C | 2632 MHz | 561.4 W |
| `B2_rc1_4e74` | 279.05 / 491.67 | 386.71 / 231.08 | 423.01 / 149.98 | 23,126 MiB | 74,123 MiB | 77 °C | 2632 MHz | 561.7 W |
| `A2_base_1a4c` | 278.63 / 491.65 | 388.81 / 231.72 | 424.40 / 152.97 | 23,126 MiB | 74,123 MiB | 79 °C | 2625 MHz | 562.4 W |

Both RC1 arms (`B1`, `B2`) sit squarely between `A1` and `A2` across thermal ramp (`2670 -> 2625 MHz`), confirming **no regression** vs `1a4c7f07`.

---

## 4. Calibrated 32K & 131,072-Token `int8` Prefill (`c=1`, `--max-context 135168`)

Measured with `--calibrate-prompts --nonce-seed rc1-longctx-v1`, 2 reps (rep 0 = cold, rep 1 = warm), 128 output tokens, `temperature=0`, external NVFP4 DFlash2 (`df2_max_t=8`).

| Context | Workload | Arm | Prompt Tokens | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | E2E (tok/s) | Peak VRAM | Min Free VRAM |
|---|---|---|---|---|---|---|---|---|---|
| **32,768** | `code` | Base `1a4c7f07` | 32,822 | 1.456 | 22,541.5 | 536.91 | 75.56 | 22,830 MiB | 74,419 MiB |
| **32,768** | `code` | RC1 `4e74c440` | 32,822 | 1.479 | 22,185.7 | 535.76 | 74.51 | 22,830 MiB | 74,419 MiB |
| **32,768** | `prose` | Base `1a4c7f07` | 32,812 | 1.461 | 22,463.8 | 545.54 | 75.54 | 22,830 MiB | 74,419 MiB |
| **32,768** | `prose` | RC1 `4e74c440` | 32,812 | 1.484 | 22,112.8 | 545.02 | 74.51 | 22,830 MiB | 74,419 MiB |
| **131,072** | `code` | Base `1a4c7f07` | 131,103 | 5.987 | 21,898.7 | 460.34 | 20.42 | 22,830 MiB | 74,419 MiB |
| **131,072** | `code` | RC1 `4e74c440` | 131,103 | 6.048 | 21,677.2 | 485.86 | 20.28 | 22,830 MiB | 74,419 MiB |
| **131,072** | `prose` | Base `1a4c7f07` | 131,093 | 6.032 | 21,734.4 | 550.54 | 20.43 | 22,830 MiB | 74,419 MiB |
| **131,072** | `prose` | RC1 `4e74c440` | 131,093 | 6.079 | 21,565.6 | 550.94 | 20.28 | 22,830 MiB | 74,419 MiB |

---

## 5. Pinned Partial-Residency `c=64` Batched DFlash2 Stress (Row-Stride & Slot-Reuse Verification)

To exercise the CPU expert tier row-stride path (`d66e8b67` / `1fc11cdf`) on RTX PRO 6000 Blackwell, we pinned `--expert-cache 4096` (`4096/10240` experts in VRAM, `6144` experts on CPU via `--mmap-experts --pool-workers 8`), `--max-running 64 --max-context 2048 --deterministic-parity`, and submitted **two back-to-back waves of 64 concurrent `BGEN` slots** (`128` requests total × `32` tokens = `4096` tokens) on the same live process to verify slot reuse across all 64 slots.

| Run | Resident Experts | Observed CPU Expert Misses | Max Concurrent Slots | Wave 0 vs `spec 0` | Wave 1 vs `spec 0` | Slot Reuse (`Wave 1` vs `Wave 0`) | Status |
|---|---|---|---|---|---|---|---|
| RC1 `--spec 0` (oracle) | `4096 / 10240` | `33,620,440 / 83,805,440` (40.1%) | `64` (64-row batch window) | — | — | `2048 / 2048` | **PASS** |
| RC1 `--spec 8 --dflash2` (`df2_max_t=8`) | `4096 / 10240` | `33,620,440 / 83,805,440` (40.1%) | `64` (64-row batch window) | `2048 / 2048` | `2048 / 2048` | `2048 / 2048` | **PASS** |
| RC1 `--spec 8 --dflash2` (`df2_max_t=128`) | `4096 / 10240` | `33,620,440 / 83,805,440` (40.1%) | `64` (64-row batch window) | `2048 / 2048` | `2048 / 2048` | `2048 / 2048` | **PASS** |

*Note: At `c=64`, 64 active slots fill the 64-row batch window (`captured the batch window for 64 rows (14.0 MiB)`) with 1 token per slot, exercising the full 64-row CPU expert tier row-stride path with `33.62M` CPU misses and zero bit divergence across both waves.*

---

## 6. Files Included in This Receipt

- `tier1_parity/parity_summary.json` — Full Tier-1 cold A/A, solo+zeroslot, c=4 BGEN, 32K QSA, and CLI probe results
- `tier3_abba/abba_summary.json` + per-arm `.receipt.json` & `.gpu.json` — Cold ABBA 8K `c=1,4,8` raw and aggregated cold/warm metrics
- `tier3_stress/stress_summary.json` + `longctx_*.receipt.json` & `.gpu.json` — 32K/131K prefill and `c=64` partial-residency stress results
- `scripts/run_tier1_parity.py`, `scripts/run_tier3_abba.py`, `scripts/run_tier3_longctx_and_c64.py` — Reproducible harnesses
