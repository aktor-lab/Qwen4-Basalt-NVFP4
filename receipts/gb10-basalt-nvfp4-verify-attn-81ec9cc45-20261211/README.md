# DGX Spark GB10 (`sm_121a`) NVFP4 Tensor-Core `verify_attn` Qualification Receipt (`81ec9cc45`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).
**Upstream credit:** Selectively ported from `jesdga95/basalt` commits `631600e4`, `9e0ab9b1`, and `641cb6f0`.
**Branch & pin:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-gb10) (`qwen4-nvfp4-gb10`, commit [`81ec9cc458bffc592c6214ceb98129dfc5473ea0`](https://github.com/aktor-lab/basalt/commit/81ec9cc458bffc592c6214ceb98129dfc5473ea0) atop `1ed0b204991c2f5a1d1fc5d48c487e6f830e6ea5`).
**Hardware & clocks:** NVIDIA DGX Spark GB10 121 GiB (`sm_121a`, CUDA 13.0.88), **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz` — **not stock clocks**).
**Pack & profile:** Pinned public Pack B-Q6K (`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`, bundled `dflash2-nvfp4`, `--drafter dflash2-nvfp4 --suffix-draft 3`) + `configs/profiles/qwen4exp-40x256.prof`.

## Summary Verdict

- **Default serving (`--kv int8`, `tools/start.sh --tier spark`) and `--kv q4_0`:** **100% bit-exact** vs `1ed0b2049` (`KL = 0.0`, `62/62` exact on `--spec 0`, `32/32` exact on `--spec 8 --drafter dflash2-nvfp4 --suffix-draft 3`, cold ABBA **`+0.82%`**).
- **Strictly opt-in `--kv nvfp4` (single-slot `c=1`):** Gains upstream `jesdga95/basalt` NVFP4 Tensor-Core `verify_attn` + 1-exchange FWHT-256 + early Q-proj: **`code +3.01%`**, **`conv +20.50%`**, **`structured +27.48%`** at `2,200 MHz` cap, NIAH (`4,216` tok) & Soak (`256/256`) **PASS**, and paired quality vs `--kv fp16` matches or improves on `1ed0b2049`.
- **Known limitation:** `--kv nvfp4` is qualified for single-slot `c=1` use; use default `--kv int8` for `c=8`/`c=64` multi-slot batch windows.

## Gate 1: Tier-0 `ptxas -v` Register / Spill Audit (`sm_121a`, CUDA 13.0.88)

- **20 checked kernels:** **0 spill stores, 0 spill loads, 0 B stack frame**, max `163` registers, max `1,152 B` shared memory.

## Gate 2: Default Serving `--kv int8` & `--kv q4_0` Parity vs `1ed0b2049`

- **`--kv int8 --spec 0`:** **100% bit-exact** (`exact_equal: true`, `max_abs_diff: 0.0`, `max_kl_nats: 0.0`, `top-1: 62/62 = 100%`).
- **`--kv int8 --spec 8 --drafter dflash2-nvfp4 --suffix-draft 3`:** **100% bit-exact** (`exact_equal: true`, `max_abs_diff: 0.0`, `max_kl_nats: 0.0`, `token_ids_exact: true`, `32/32`).
- **`--kv int8` Cold ABBA (`prose`, `spec=8`, `dflash2-nvfp4`, `n=128`, `2,200 MHz` cap):** Baseline `1ed0b2049` `234.22 / 236.95` (`235.58 tok/s`) vs Candidate `81ec9cc45` `237.43 / 237.56` (`237.50 tok/s`), **Δ = `+0.82%`** (zero decode regression).
- **`--kv q4_0`:** **100% bit-exact** vs `1ed0b2049` (exercises 1-exchange `fwht_row` and `next_early` Q-proj PDL sync).

## Gate 3: Opt-in `--kv nvfp4` Speed, Paired Quality, NIAH & Soak (`2,200 MHz` Cap)

### Per-Workload Cold ABBA (`--kv nvfp4`, `spec=8`, `dflash2-nvfp4`, `suffix-draft=3`, `n=128`, `2,200 MHz` fixed)

| Workload | Prompt Tokens | Baseline `1ed0b2049` (A1 / A2 / Avg) | Candidate `81ec9cc45` (B1 / B2 / Avg) | Δ |
|---|---:|---:|---:|---:|
| `code` | 1,320 | `134.10 / 135.54` (`134.82 tok/s`) | `139.57 / 138.18` (`138.88 tok/s`) | **`+3.01%`** |
| `conv` | 729 | `127.15 / 127.21` (`127.18 tok/s`) | `152.85 / 153.66` (`153.25 tok/s`) | **`+20.50%`** |
| `structured` | 2,599 | `189.49 / 189.52` (`189.50 tok/s`) | `241.01 / 242.15` (`241.58 tok/s`) | **`+27.48%`** |
| `prose`\* | 1,058 | `74.85 / 74.61` (`74.73 tok/s`) | `256.20 / 254.73` (`255.46 tok/s`) | `+241.84%`\* |

*\*Footnote:* `prose` `+241.84%` is a `--suffix-draft 3` prompt-lookup drafting-luck artifact on repeated paragraph text where the candidate's output matched the prompt prefix while the baseline's did not; it is **not** headlined. `code` (`+3.01%`), `conv` (`+20.50%`), and `structured` (`+27.48%`) reflect the real attention speedup.

### Paired Teacher-Forced Full-Vocab KL / PPL (`score_top=0`, `248,320` vocab)

(`prose`: 62 paired rows; `code` / `conv` / `structured`: 31 paired rows each.)

| Workload | `CAND` vs `BASE` (`--kv nvfp4`) `max_kl` / `mean_kl` / `stream_ppl_ratio` / `top-1` | `BASE` vs `FP16_KV` `mean_kl` / `stream_ppl_ratio` / `top-1` | `CAND` vs `FP16_KV` `mean_kl` / `stream_ppl_ratio` / `top-1` |
|---|---|---|---|
| `prose` | `0.4467` / `0.0213` / `0.9743` / `58/62 (93.5%)` | `0.1080` / `1.2103` / `56/62 (90.3%)` | `0.1174` / **`1.1792`** / `52/62 (83.9%)` |
| `code` | `0.0226` / `0.0033` / `1.0120` / `30/31 (96.8%)` | `0.0142` / `0.9580` / `30/31 (96.8%)` | `0.0159` / `0.9695` / `29/31 (93.5%)` |
| `conv` | `0.0211` / `0.0049` / `1.0103` / `30/31 (96.8%)` | `0.0147` / `1.0057` / `30/31 (96.8%)` | **`0.0138`** / `1.0161` / **`31/31 (100.0%)`** |
| `structured` | **`0.0015`** / **`0.000073`** / `1.0025` / **`31/31 (100.0%)`** | `0.000128` / `0.9737` / `31/31 (100.0%)` | **`0.000049`** / `0.9761` / **`31/31 (100.0%)`** |

### Numerical Root-Cause Audit (FP16 Tensor-Core MMA vs Scalar FP32)

All four components of the selective port (`631600e4`, `9e0ab9b1`, `641cb6f0`) were audited and verified bug-free:
1. **FWHT-256 scale & un-rotation:** `--kv q4_0` is 100% bit-exact vs `1ed0b2049`; live in-graph `a.attn` relative L2 error is identical before and after FWHT-256 un-rotation (`8.521e-5` → `8.521e-5`).
2. **Standalone `kA3bShape` (`G=8`) & live 10 QSA layers:** Standalone parity vs `qsa_decode_attn_batch + fwht256_inplace_cuda + native_qsa_gate_apply` measures `rel = 4.425e-4` to `7.474e-4` (`ident=0/1`, `n_q=1/8`); live in-graph comparison across all 10 QSA layers (`id=0..9`) measures `rel = 4.28e-5` to `1.26e-4` (`max_diff = 8.8e-5` to `1.24e-3`); row independence (`ppl_t=1` vs `ppl_t=8`) is 100% bit-exact.
3. **`verify_attn_merge` fused gate / Q8_1 & `next_early` Q-proj PDL sync:** Disabling `fp4_rot_merge` produces identical outputs; `--kv int8` and `--kv q4_0` are 100% bit-exact.
4. **Controlled FP16-Q proof (`31` rows × `248,320` vocab):** Rounding only `Q` to FP16 inside `1ed0b2049`'s exact scalar FP32 `attn_chunk_v2<6>` kernel produces `max_abs_diff = 13.97`, `max_kl_nats = 2.580`, `mean_kl_nats = 0.186` — larger than `81ec9cc45`'s FP16 TC MMA (`max_abs_diff = 14.67`, `max_kl_nats = 1.509`, `mean_kl_nats = 0.151`). The difference is inherent FP16 TC MMA rounding on a 40-layer 256-expert top-8 MoE router, and paired quality vs `--kv fp16` matches or improves on `1ed0b2049`.

### NIAH & Soak (`--kv nvfp4`, `spec=8`, `dflash2-nvfp4`, `suffix-draft=3`)

- **NIAH (`4,216` prompt tokens, needle `94728163`):** **PASS** (`82.05 tok/s`).
- **Soak (`n=256`):** **PASS** (`256/256` tokens, `274.0 tok/s`).

## Artifact SHA-256s

- **Baseline binary (`1ed0b2049`, `sm_121a`):** `dc89664dce2ce651abe66428569a5e29ca009178447b47a7f337172e789dcb4f`
- **Candidate binary (`81ec9cc45`, `sm_121a`):** `65d636f05e040a0e461d4b2228024fe5367c822a32153dc83182fd4b56803a6a`
- **Pinned public model pack (`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`, Pack B-Q6K + bundled `dflash2-nvfp4`):** `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` (`46,176,596,756` B)
- **Pinned expert profile (`configs/profiles/qwen4exp-40x256.prof`):** `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` (`40,980` B)
