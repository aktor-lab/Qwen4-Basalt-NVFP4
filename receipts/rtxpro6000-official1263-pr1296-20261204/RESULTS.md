# RTX PRO 6000 Blackwell 96 GB (`RTX PRO 6000 box`) — Official `#1263` Pack Validation & PR `#1296` (`cafda9ea`) ABBA, 2026-12-04

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Provenance

- **Host / GPU:** `RTX PRO 6000 box` — NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` (T400 skipped).
- **Official Pack:** `jesdga/Qwen4-35B-A3B-Basalt` (`Qwen4-35B-A3B-NVFP4.basalt`, commit `4c3f4dbf3b`, 45,373,384,493 bytes, Apache-2.0)
  - **SHA-256 (verified):** `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`
- **Candidate Binary (CAS):** `cafda9ea56127a664ef0a5ce0e107d704d27fbea` (`40b560297b` + PR `#1296` `hc_block_input` tap)
  - **Binary SHA-256:** `6d05daaaea2678cffb1ac85007129c6f8f1bea103e5b27f7b0c736b3b17a47ff`
  - **Unit kernel parity:** `dflash2_tap_parity` **PASS** (0 diffs vs host reference across rows 1, 7, 9, 64, 2048 for both `hc_mean` and `hc_block_input`).
- **Queue Item:** `queue/basalt-sm120/001-official-1263-pack-parity-and-pr1296-ref.json` (internal run).

---

## 1. Exact Greedy Token-ID Parity (Pre-`#1263` Caveat Closed)

4 solo `GEN` (`conv`, `struct`, `prose`, `code`) + 4 held `BGEN` × 128 greedy token IDs = **1024 IDs**, `--ple-io direct --kv int8`, on the official `#1263` pack:

| Comparison vs upstream `#1263` head `af7153c7` (`--spec 0`) | Result |
|---|---|
| `40b560297b` (`--spec 0`) | **1024/1024 exact** |
| `cafda9ea` (`--spec 0`) | **1024/1024 exact** |
| `cafda9ea` (`--spec 8 --dflash2 ... --dflash2-features hc_mean --exp df2_max_t=40`) | **1024/1024 exact** |
| `cafda9ea` (`--spec 8 --dflash2 ... --dflash2-features hc_block_input --exp df2_max_t=40`) | **1024/1024 exact** |
| `cafda9ea` (`--spec 8 --drafter mtp`) | **1024/1024 exact** |
| Cross-check: `cafda9ea` `hc_block_input` vs `hc_mean` | **1024/1024 exact** |

**Conclusion:** The pre-`#1263` converter caveat is **closed**. Both `40b560297b` and `cafda9ea` (with `spec=0`, `mtp`, `dflash2 hc_mean`, and `dflash2 hc_block_input`) match upstream `#1263` head `af7153c7` bit-for-bit (**1024/1024**) on the official `#1263` pack.

---

## 2. Full-Vocab Teacher-Forced KLD Sanity

Evaluated with `cafda9ea` (`--spec 0`, vocab `248,320`) across 6 prompts (`code`, `prose`, `structured`, `code_8k`, `prose_8k`, `structured_8k` × 256 tokens = 1,536 scored tokens). Note: no local BF16 `.kld` reference exists on `RTX PRO 6000 box`/`CPU host`; upstream `jesdga/Qwen4-35B-A3B-Basalt` reports BF16 KLD `0.0230 ± 0.0028`, top-1 `95.19%`, PPL ratio `1.0015` for this exact SHA-256 pack.

| Mode (vs `official_fp16` reference) | All Finite | KL Mean ± SE (nats) | KL p95 | Top-1 Agree | PPL Ratio |
|---|---|---|---|---|---|
| `official_fp16` (official `#1263` pack, `--kv fp16`) | `true` | ref (`NLL=0.1405`, `PPL=1.1508`) | — | — | `1.0000` |
| `official_int8` (official `#1263` pack, `--kv int8`) | `true` | `0.0217 ± 0.0029` | `0.0993` | `96.09%` | `1.0202` |
| `pre1263_fp16` (legacy pre-`#1263` pack, `--kv fp16`) | `true` | `0.0766 ± 0.0067` | `0.3925` | `92.19%` | `1.0841` |

The `0.0766` nat KL (`92.19%` top-1) between the legacy pre-`#1263` pack and the official `#1263` pack directly accounts for the earlier pre-`#1263` divergence; `--kv int8` on the official pack stays healthy at `0.0217 ± 0.0029` nats (`96.09%` top-1).

---

## 3. Bracketed Cold ABBA: `--drafter mtp` vs `--dflash2 ... --dflash2-features hc_block_input --exp df2_max_t=40`

Cold 4-arm bracket (`A1_mtp → B1_df2_hc_block_input → B2_df2_hc_block_input → A2_mtp`) on `cafda9ea` (`--kv int8 --ple-io direct --spec 8 --max-context 131072 --prompt-cache 0 --answer-room 0`), 8192 context, `c=1,4,8`, workloads `code, prose, structured`, 3 reps × 400 tokens, `--calibrate-prompts`, `temperature=0.0`:

| Concurrency | Arm A (`--drafter mtp`) E2E / Decode (tok/s) | Arm B (`dflash2 hc_block_input`, `df2_max_t=40`) E2E / Decode (tok/s) | Delta B vs A (E2E / Decode) |
|---|---|---|---|
| **c=1** | **320.61 / 471.76** (code 320.07/469.63, prose 324.03/479.09, struct 317.72/466.56) | 305.23 / 440.73 (code 302.06/433.05, prose 306.24/442.17, struct 307.39/446.96) | **-4.80% / -6.58%** |
| **c=4** | 437.83 / 784.43 (code 427.93/754.88, prose 445.12/810.58, struct 440.45/787.82) | **466.22 / 850.66** (code 460.41/810.76, prose 468.11/879.30, struct 470.13/861.92) | **+6.48% / +8.44%** |
| **c=8** | **547.29 / 1187.09** (code 550.74/1194.64, prose 548.44/1193.28, struct 542.69/1173.36) | 528.89 / 1145.64 (code 520.10/1088.24, prose 530.35/1173.40, struct 536.21/1175.28) | **-3.36% / -3.49%** |
| **Peak VRAM** | **23,034 MiB** | 23,672 MiB | **+638 MiB** |
| **Mean `dl` (tok/win)** | 1.28–1.35 | 2.29–2.30 | +0.98 tok/win |

**Verdict: CONDITIONAL.** On the official `#1263` pack with `cafda9ea` (`--kv int8 --ple-io direct`, 8192 ctx):
- **`--drafter mtp`** wins at **c=1** (`+5.04% E2E / +7.04% decode` over B) and **c=8** (`+3.48% E2E / +3.62% decode` over B) while using **638 MiB less VRAM** (`23,034` vs `23,672 MiB`).
- **`--dflash2 ... --dflash2-features hc_block_input --exp df2_max_t=40`** wins at **c=4** (`+6.48% E2E / +8.44% decode`) due to higher tokens/window (`dl=2.30` vs `1.31`), before `df2_max_t=40` verify-batch overhead overtakes it at c=8.

## Artifacts

- `parity/parity_summary.json`
- `kld/kld_summary.json`
- `abba/abba_summary.json`, `abba/*.receipt.json`, `abba/*.cmd.json`
- `scripts/run_parity.py`, `scripts/run_kld.py`, `scripts/run_abba.py`
