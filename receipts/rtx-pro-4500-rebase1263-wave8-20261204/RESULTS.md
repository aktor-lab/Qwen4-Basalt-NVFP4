# RTX PRO 4500 `#1263` + Wave-8 (`6bd4e414`) DFlash2 Qualification Receipt

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- **Host & GPU:** `RTX PRO 4500 box`, NVIDIA **RTX PRO 4500 Blackwell** (`sm_120`, 32,623 MiB GDDR7, driver `620.73.04`, max clocks `3090 MHz` SM / `14001 MHz` mem), AMD Ryzen 9 5900X 12-Core (`31,984.8` MiB RAM), kernel `7.3.6-5-rtxpro4500`.
- **Serving Flags & Guardrails:** `--kv int8 --ple-io direct --expert-cache 10240 --max-running 4` (`--vram-reserve-mib 5600` on `32k-c4` due to ~3.1–3.3 GiB desktop Wayland compositor VRAM; hard board VRAM cap `27,648` MiB polled every `40 ms` via NVML; quiet CPU `pgrep` check before every timed bracket; factory automatic clocks with no manual OC or power cap).
- **Evaluated Binaries (`sm_120`, SHA256-verified in [`binaries.sha256`](binaries.sha256)):**
  - `base-af7153c7` (`af7153c7a74427d1bcf4e1987166cdaafa551a76`): sha256 `af251082c4149c894c0deb313d417af01a8e1b8eeb06db2045e3654f396cc93a`
  - `lane2-wave6-stack` (`3f500648`, prior PRO 4500 champion): sha256 `8dce29c4efb173cff10a790c936c2235cc09bc8b5bff4df6167721b13156dc1f`
  - `rebase1263-40b56029` (`40b560297b5a9730c86497d266a8801aacdb2d17`, Priority `000` `rebase/qwen4-1263-dflash2-champions`): sha256 `71268e7c1699703c7a219037306ca3ef7fd82397d43a3535e3583e77e5f92a85`
  - `wave8-6bd4e414` (`6bd4e4148035c62dc48501e44976f39dec952ab3`, Priority `002` `rebase/qwen4-1263-wave8-kbt16-hc-a3b`): sha256 `e240953eef2f84bdde9db2feb3a1993f631fb20886c696c040331ec1340f99b2`

## Executive Verdicts & Recommended PRO 4500 Recipe

1. **Priority `000` (`40b56029` vs prior champion `3f500648`) — `KEEP`:**
   - `df2_max_t=8, df2_solo_policy=0, q80p_2048=1`: **`356.94 tok/s`** at `8k-c1` (`+29.09%`, `1.909` acc/rnd), **`517.58 tok/s`** aggregate (`108.45 tok/s` total) at `8k-c4` (`+22.26%`), and **`350.53 tok/s`** at `32k-c1` (`+18.88%`, `2.046` acc/rnd).
   - `df2_max_t=8, df2_solo_policy=0, q80p_2048=0`: **`477.92 tok/s`** aggregate (`35.54 tok/s` total) at `32k-c4` (`+19.14%`), decisively beating `df2_max_t=40` (`431.09 tok/s` at `32k-c4`, `475.16 tok/s` at `8k-c4`).
2. **Priority `002` (`6bd4e414` Wave-8 kBT=16/64 + A3B `hc_fused` router + `zero_slot` vs `40b56029`) — `KEEP` (already promoted on RTX 5090 at `private control repo @ 9e5f8d8` / `private recipe repo @ 888445a`):**
   - **Unit gates:** `3/3` PASS (`fp4_dense_tma_test`, `hc_fused_parity`, `hc_fused_parity --a3b`, `0 stuck reads`).
   - **CUDA Graph PDLs:** Cut `209 -> 129` (`-80` router kernel launches per verification step).
   - **Correctness / multi-request race fix:** Reproduces and eliminates `40b56029`'s `--deterministic-parity` multi-request `zero_slot` async-commit race on Request #2 (`struct`) via `QfnEngine::zero_slot` settle (`qfn_slots.cpp:35-39`).
   - **Pooled `A1 -> B -> A2` speed (`14` brackets, `t=8, df2_solo_policy=0`):** `355.54 tok/s` (`+2.95%`, peak `356.69`) at `32k-c1` (`q80p=1`), `480.60 tok/s` (`+2.16%`, peak **`491.33`** / `tot=35.43`) at `32k-c4` (`q80p=0`), **`523.00 tok/s`** (`+0.78%` mean / `+0.61%` max, `0.34%` drift, `tot=110.48`) at `8k-c4` (`q80p=1`), and `354.73 tok/s` (`+0.65%`, peak **`358.30`**) at `8k-c1` (`q80p=1`).
   - **`--profile` GPU stage breakdown (`8k-c1`):** Total GPU window drops **`7.66 -> 7.50 ms/window`** (`-2.09%`), led by `GDN VRAM hits` (`1.53 -> 1.44 ms/window`).

| Workload Cell | Recommended Binary | `--spec` | `--exp` Flags | Extra Flags | Observed Peak / Pooled B |
|---|---|---:|---|---|---|
| `8k-c1` | `wave8-6bd4e414` (`6bd4e414`) | `8` | `df2_max_t=8,df2_solo_policy=0,q80p_2048=1` | `--kv int8 --ple-io direct --expert-cache 10240 --max-running 4` | **`358.30 tok/s`** (`354.73` pooled) |
| `8k-c4` | `wave8-6bd4e414` (`6bd4e414`) | `8` | `df2_max_t=8,df2_solo_policy=0,q80p_2048=1` | `--kv int8 --ple-io direct --expert-cache 10240 --max-running 4` | **`523.00 tok/s`** agg (`110.48` tot) |
| `32k-c1` | `wave8-6bd4e414` (`6bd4e414`) | `8` | `df2_max_t=8,df2_solo_policy=0,q80p_2048=1` | `--kv int8 --ple-io direct --expert-cache 10240 --max-running 4` | **`356.69 tok/s`** (`355.54` pooled) |
| `32k-c4` | `wave8-6bd4e414` (`6bd4e414`) | `8` | `df2_max_t=8,df2_solo_policy=0` (`q80p_2048=0`) | `+ --vram-reserve-mib 5600` | **`491.33 tok/s`** agg (`480.60` pooled, `35.43` tot) |

---

## 1. Unit Parity Gates on `6bd4e414` (`3/3` PASS)

| Test Binary / Command | Result | Observed Highlights |
|---|---|---|
| `fp4_dense_tma_test` (`trials/unit-tests/fp4_dense_tma_test_6bd4.log`) | **PASS** | `fp4 dense small-M (8/16/48/64/300) + product3 bitwise matches kBT=256: yes`; `[512 x 1280] x 1100`: `plain max err 5.26e-08, add 5.78e-08, swiglu 0.000508, rows bitwise at 1, 1000, 1100 tokens: yes` |
| `hc_fused_parity` (`trials/unit-tests/hc_fused_parity_6bd4.log`) | **PASS** | `0` diffs across T=1..8, reversed tokens, counting reads, fused router logits/ids/weights, mixed_tap/inline xq, TW=16, shared expert; `T 1 read+router hot: old 19.9 us fused 13.2 us (728 GB/s)`; `T 8 read+router hot: old 48.2 us fused 24.4 us (394 GB/s)`; `0 stuck reads` |
| `hc_fused_parity --a3b` (`trials/unit-tests/hc_fused_parity_a3b_6bd4.log`) | **PASS** | `0` diffs across all A3B parity checks & TW=16; `T 1 read+router hot: old 15.2 us fused 10.2 us (546 GB/s)`; `T 8 read+router hot: old 38.3 us fused 19.7 us (281 GB/s)`; `0 stuck reads` |

---

## 2. Full-Model Greedy Parity Matrix & `zero_slot` Race Adjudication

### Key Correctness Findings (Full Disclosure)

1. **Upstream `af7153c7` non-deterministic baseline divergence & `batch` `spec=0` vs `spec=8`:**
   - Under non-deterministic execution (`short` `c=1`), all 10 cells (`ref1263-plain-short`, `diag-af7153c7-mtp8-short`, `40b56029` & `6bd4e414` across `{plain, t8, t40, t8+q80p}`) match **`512/512` IDs (`100%`)**.
   - Under non-deterministic `batch` (`c=4`), `ref1263-plain-batch`, `rebase1263-p-plain-batch`, and `wave8-p-plain-batch` match `512/512`. Upstream `af7153c7 --spec 8` MTP (`diag-af7153c7-mtp8-batch`, peak `24,731.75 MiB`) diverges from `ref1263-plain-batch` at `conv@47 (4757 -> 795)`. All **8** DFlash2 batch cells (`40b56029` `t=8`, `t=8-r2`, `t=8-mr8`, `t=40`, `t=8+q80p`; `6bd4e414` `t=8`, `t=40`, `t=8+q80p`) are **`512/512` identical to each other** (differing from non-det `spec=0` only at `conv@66: 58001 -> 50260`), and on `8k-c4` / `32k-c4` brackets all `spec=8` runs match `512/512` cross-arm.
2. **Reproduction of `40b56029` Multi-Request `--deterministic-parity` `zero_slot` Race and Verification of `6bd4e414` Fix:**
   - Running `--deterministic-parity` (`LANE2_DETERMINISTIC=1`, empty `bslot_ss`) on `40b56029` caused `prefill_chunk(r.pos == 0) -> zero_slot()` on Request #2 (`struct`) to overwrite KV/state before Request #1 (`conv`) finished async commit: both `rebase1263-p-det-plain-short` and `rebase1263-p-det-t8-short` corrupted `struct` at token 0 (`58 -> 760`) and diverged from each other at `struct@13 (353 -> 23378)`.
   - `6bd4e414` fixes `QfnEngine::zero_slot` (`qfn_slots.cpp:35-39`) to settle active async commits cleanly: `wave8-p-det-plain-short` matches `wave8-p-det-t8-short` **`512/512` (`100%`)**, and matches `ref1263-plain-short` `384/384` across `conv`, `struct` (`[58, 4754, ...]`), and `prose` (`code@4: 947 -> 5128` reflects non-det vs deterministic tie-break).

| Trial Key & Variant | Kind | Peak MiB | Slots | Comparison Target & Exact Result |
|---|---|---:|---:|---|
| `ref1263-plain-short` (`af7153c7`, non-det `spec=0`) | `short` | 23,797.19 | 10,240 | Reference baseline (`4` prompts, `512` tokens) |
| `rebase1263-p-plain-short` (`40b56029`, non-det `spec=0`) | `short` | 23,895.56 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `rebase1263-p-t8-pol0-short` (`40b56029`, `t=8 pol=0`) | `short` | 24,842.12 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `rebase1263-p-t40-pol0-short` (`40b56029`, `t=40 pol=0`) | `short` | 24,922.94 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `rebase1263-p-t8-pol0-q80p-short` (`40b56029`, `t=8 pol=0 q80p=1`) | `short` | 24,946.38 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `wave8-p-plain-short` (`6bd4e414`, non-det `spec=0`) | `short` | 24,309.88 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `wave8-p-t8-pol0-short` (`6bd4e414`, `t=8 pol=0`) | `short` | 24,964.31 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `wave8-p-t40-pol0-short` (`6bd4e414`, `t=40 pol=0`) | `short` | 24,889.88 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `wave8-p-t8-pol0-q80p-short` (`6bd4e414`, `t=8 pol=0 q80p=1`) | `short` | 24,747.62 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `diag-af7153c7-mtp8-short` (`af7153c7 --spec 8` MTP) | `short` | 24,527.31 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-short` |
| `rebase1263-p-det-plain-short` (`40b56029`, `--deterministic-parity spec=0`) | `short` | 24,056.00 | 10,240 | vs `ref1263-plain-short`: `code@4: 947->5128`; `struct@0: 58->760` |
| `rebase1263-p-det-t8-short` (`40b56029`, `--deterministic-parity t=8`) | `short` | 24,883.06 | 10,240 | vs `rebase1263-p-det-plain-short`: `struct@13: 353->23378` |
| `wave8-p-det-plain-short` (`6bd4e414`, `--deterministic-parity spec=0`) | `short` | 23,795.75 | 10,240 | vs `ref1263-plain-short`: `code@4: 947->5128` |
| `wave8-p-det-t8-short` (`6bd4e414`, `--deterministic-parity t=8`) | `short` | 24,651.62 | 10,240 | **`512/512` exact (`100%`)** vs `wave8-p-det-plain-short` |
| `ref1263-plain-batch` (`af7153c7`, non-det `c=4 spec=0`) | `batch` | 24,318.88 | 10,240 | Reference baseline (`4` prompts, `512` tokens) |
| `rebase1263-p-plain-batch` (`40b56029`, non-det `c=4 spec=0`) | `batch` | 24,241.06 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-batch` |
| `wave8-p-plain-batch` (`6bd4e414`, non-det `c=4 spec=0`) | `batch` | 24,299.62 | 10,240 | **`512/512` exact (`100%`)** vs `ref1263-plain-batch` |
| `diag-af7153c7-mtp8-batch` (`af7153c7 --spec 8` MTP, `c=4`) | `batch` | 24,731.75 | 10,240 | vs `ref1263-plain-batch`: `conv@47: 4757->795` |
| `rebase1263-p-t8-pol0-batch` (`40b56029`, `c=4 t=8 pol=0`) | `batch` | 25,667.81 | 10,240 | vs `ref1263-plain-batch`: `conv@66: 58001->50260` |
| `diag-40b5-t8-pol0-batch-r2` (`40b56029`, `c=4 t=8` repeat) | `batch` | 25,155.94 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |
| `diag-40b5-t8-pol0-batch-mr8` (`40b56029`, `c=4 t=8 mr=8`) | `batch` | 25,358.50 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |
| `rebase1263-p-t40-pol0-batch` (`40b56029`, `c=4 t=40 pol=0`) | `batch` | 25,244.94 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |
| `rebase1263-p-t8-pol0-q80p-batch` (`40b56029`, `c=4 t=8 q80p=1`) | `batch` | 25,217.00 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |
| `wave8-p-t8-pol0-batch` (`6bd4e414`, `c=4 t=8 pol=0`) | `batch` | 25,280.00 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |
| `wave8-p-t40-pol0-batch` (`6bd4e414`, `c=4 t=40 pol=0`) | `batch` | 25,205.62 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |
| `wave8-p-t8-pol0-q80p-batch` (`6bd4e414`, `c=4 t=8 q80p=1`) | `batch` | 25,041.62 | 10,240 | **`512/512` exact (`100%`)** vs `rebase1263-p-t8-pol0-batch` |

### Deep `ref1263` (`af7153c7 --spec 0`) Plain Baselines (`8K` & `32K`)

| Trial Key | Kind | Decode (tok/s) | Total (tok/s) | Peak MiB | Slots | Notes |
|---|---|---:|---:|---:|---:|---|
| `ref1263-plain-depth8192` | `deep` | 185.02 | — | 24,099.44 | 10,240 | `8k-c1` plain ref (`384` IDs) |
| `ref1263-plain-c4-depth8192` | `deep-batch` | 403.64 | 105.11 | 24,445.31 | 10,240 | `8k-c4` plain ref (`512` IDs) |
| `ref1263-plain-depth32768` | `deep` | 187.25 | — | 24,977.62 | 10,240 | `32k-c1` plain ref (`384` IDs) |
| `ref1263-plain-c4-depth32768` | `deep-batch` | 383.26 | 35.14 | 25,689.56 | 10,240 | `32k-c4` plain ref (`512` IDs, `--vram-reserve-mib 5600`) |

---

## 3. Priority `000`: `#1263` (`40b56029`) vs Prior PRO 4500 Champion (`3f500648`)

Every cell runs symmetric `A1 -> B (t=8/40 x q80p=0/1) -> A2` brackets with `--exp df2_solo_policy=0`. Cross-arm greedy checks compare same-width `q80p=0` vs `q80p=1` at `c=4` and match `ref1263` plain `100%` (`384/384`) at `c=1`.

| Cell | Width `t` | `q80p` | `A1` (`3f500648`) | `B` (`40b56029`) | `A2` (`3f500648`) | `A` Mean | `Drift` | vs `A` Mean | vs `max(A)` | `B` tot | `B` acc/rnd | Peak MiB | Slots | Parity / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `8k-c1` | 8 | 0 | 276.78 | **353.04** | 276.24 | 276.51 | 0.20% | **+27.68%** | +27.55% | — | 1.844 (249/135) | 24,976.69 | 10,240 | 100% (384/384) |
| `8k-c1` | 40 | 0 | 276.78 | **354.63** | 276.24 | 276.51 | 0.20% | **+28.25%** | +28.13% | — | 1.866 (250/134) | 24,996.00 | 10,240 | 100% (384/384) |
| `8k-c1` | 8 | 1 | 276.78 | **356.94** | 276.24 | 276.51 | 0.20% | **+29.09%** | +28.96% | — | 1.909 (252/132) | 24,799.94 | 10,240 | 100% (384/384) |
| `8k-c1` | 40 | 1 | 276.78 | **356.43** | 276.24 | 276.51 | 0.20% | **+28.90%** | +28.78% | — | 1.866 (250/134) | 24,941.94 | 10,240 | 100% (384/384) |
| `8k-c4` | 8 | 0 | 423.87 | **512.22** | 422.84 | 423.36 | 0.24% | **+20.99%** | +20.84% | 108.67 | 0.794 (228/287) | 25,305.94 | 10,240 | 512/512 vs q80p; vs plain: 8192-code-0@77: 271->198 |
| `8k-c4` | 40 | 0 | 423.87 | **475.16** | 422.84 | 423.36 | 0.24% | **+12.24%** | +12.10% | 106.54 | 1.739 (327/188) | 25,718.50 | 10,240 | 512/512 vs q80p; vs plain: 8192-code-0@77: 271->198 |
| `8k-c4` | 8 | 1 | 423.87 | **517.58** | 422.84 | 423.36 | 0.24% | **+22.26%** | +22.11% | 108.45 | 0.794 (228/287) | 25,307.44 | 10,240 | 512/512 vs t8; vs plain: 8192-code-0@77: 271->198 |
| `8k-c4` | 40 | 1 | 423.87 | **468.72** | 422.84 | 423.36 | 0.24% | **+10.71%** | +10.58% | 105.76 | 1.739 (327/188) | 25,691.88 | 10,240 | 512/512 vs t40; vs plain: 8192-code-0@77: 271->198 |
| `32k-c1` | 8 | 0 | 291.73 | **316.98** | 297.96 | 294.85 | 2.11% | **+7.51%** | +6.38% | — | 2.008 (263/131) | 25,382.25 | 10,240 | 100% (384/384) |
| `32k-c1` | 40 | 0 | 291.73 | **337.43** | 297.96 | 294.85 | 2.11% | **+14.44%** | +13.25% | — | 1.970 (262/133) | 25,291.31 | 10,240 | 100% (384/384) |
| `32k-c1` | 8 | 1 | 291.73 | **350.53** | 297.96 | 294.85 | 2.11% | **+18.88%** | +17.64% | — | 2.046 (266/130) | 25,269.69 | 10,240 | 100% (384/384) |
| `32k-c1` | 40 | 1 | 291.73 | **348.39** | 297.96 | 294.85 | 2.11% | **+18.16%** | +16.93% | — | 1.940 (260/134) | 25,495.06 | 10,240 | 100% (384/384) |
| `32k-c4` | 8 | 0 | 397.08 | **477.92** | 405.20 | 401.14 | 2.02% | **+19.14%** | +17.95% | 35.54 | 0.772 (224/290) | 26,534.75 | 10,240 | 512/512 vs q80p; spec0 diff: 32768-code-0@54: 2444->23735, 32768-code-3@125: 550->4277 |
| `32k-c4` | 40 | 0 | 397.08 | **431.09** | 405.20 | 401.14 | 2.02% | **+7.46%** | +6.39% | 35.19 | 1.583 (315/199) | 26,879.06 | 10,240 | 512/512 vs q80p; vs plain: 32768-code-0@54: 2444->23735, 32768-code-3@122: 37574->32149 |
| `32k-c4` | 8 | 1 | 397.08 | **442.83** | 405.20 | 401.14 | 2.02% | **+10.39%** | +9.29% | 35.13 | 0.772 (224/290) | 26,631.56 | 10,240 | 512/512 vs t8; vs plain: 32768-code-0@54: 2444->23735, 32768-code-3@125: 550->4277 |
| `32k-c4` | 40 | 1 | 397.08 | **455.19** | 405.20 | 401.14 | 2.02% | **+13.48%** | +12.34% | 35.36 | 1.583 (315/199) | 26,791.31 | 10,240 | 512/512 vs t40; vs plain: 32768-code-0@54: 2444->23735, 32768-code-3@122: 37574->32149 |

- **Per-prompt `c=1` rates (`40b56029 t=8, q80p=1`):** 8K `code=343.44`, `prose=286.61`, `structured=440.77`; 32K `code=332.99`, `prose=289.07`, `structured=429.53`.
- **Why `t=8` beats `t=40` at `c=4` on PRO 4500:** Draft tree width `t=40` pays higher verification matrix/KV traffic across 4 concurrent requests on 82 SMs (`468.72–475.16` at `8k-c4` vs `512.22–517.58` for `t=8`, and `431.09` at `32k-c4` vs `477.92` for `t=8`).

---

## 4. Priority `002`: Wave-8 (`6bd4e414`) vs `#1263` (`40b56029`) — All 14 `A1 -> B -> A2` Brackets

All brackets run at `t=8`, `df2_solo_policy=0` across two `q80p_2048` policies (`0` and `1`) with quiet `-r2` repeats (`A=40b56029`, `B=6bd4e414`). CUDA graph capture drops **`209 -> 129` PDLs (`-80` router kernel launches/step)** across every run.

| Bracket Prefix | Cell | `q80p` | `A1` (`40b56029`) | `B` (`6bd4e414`) | `A2` (`40b56029`) | `A` Mean | `Drift` | vs `A` Mean | vs `max(A)` | `B` tot | `B` acc/rnd | Peak MiB | Slots | Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `w8-vs40` | `8k-c1` | 0 | 352.10 | **357.59** | 361.62 | 356.86 | 2.67% | **+0.20%** | -1.11% | — | 1.887 (251/133) | 24,784.38 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40-r2` | `8k-c1` | 0 | 350.16 | **353.54** | 357.64 | 353.90 | 2.11% | **-0.10%** | -1.15% | — | 1.844 (249/135) | 24,937.81 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40` | `8k-c4` | 0 | 521.41 | **520.43** | 511.52 | 516.46 | 1.92% | **+0.77%** | -0.19% | 108.47 | 0.794 (228/287) | 25,384.12 | 10,240 | 512/512 vs 40b56029 (A1&A2); vs spec=0: 8192-code-0@77: 271->198 |
| `w8-vs40` | `32k-c1` | 0 | 351.73 | **346.24** | 358.34 | 355.03 | 1.86% | **-2.48%** | -3.38% | — | 1.897 (258/136) | 25,171.31 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40-r2` | `32k-c1` | 0 | 360.65 | **355.54** | 341.72 | 351.18 | 5.39% | **+1.24%** | -1.42% | — | 1.985 (262/132) | 25,083.12 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40` | `32k-c4` | 0 | 454.73 | **469.88** | 478.75 | 466.74 | 5.14% | **+0.67%** | -1.85% | 35.40 | 0.772 (224/290) | 26,471.06 | 10,240 | 512/512 vs 40b56029 (A1&A2); vs spec=0: 32768-code-0@54: 2444->23735, 32768-code-3@125: 550->4277 |
| `w8-vs40-r2` | `32k-c4` | 0 | 465.72 | **491.33** | 482.55 | 474.14 | 3.55% | **+3.62%** | +1.82% | 35.43 | 0.772 (224/290) | 26,455.19 | 10,240 | 512/512 vs 40b56029 (A1&A2); vs spec=0: 32768-code-0@54: 2444->23735, 32768-code-3@125: 550->4277 |
| `w8-vs40-q80p` | `8k-c1` | 1 | 345.81 | **351.16** | 359.17 | 352.49 | 3.79% | **-0.38%** | -2.23% | — | 1.844 (249/135) | 24,777.31 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40-q80p-r2` | `8k-c1` | 1 | 357.74 | **358.30** | 347.05 | 352.40 | 3.03% | **+1.68%** | +0.16% | — | 1.887 (251/133) | 24,777.19 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40-q80p` | `8k-c4` | 1 | 518.05 | **523.00** | 519.81 | 518.93 | 0.34% | **+0.78%** | +0.61% | 110.48 | 0.794 (228/287) | 25,285.31 | 10,240 | 512/512 vs 40b56029 (A1&A2); vs spec=0: 8192-code-0@77: 271->198 |
| `w8-vs40-q80p` | `32k-c1` | 1 | 354.57 | **356.69** | 337.04 | 345.81 | 5.07% | **+3.15%** | +0.60% | — | 1.940 (260/134) | 25,390.31 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40-q80p-r2` | `32k-c1` | 1 | 338.55 | **354.39** | 351.24 | 344.90 | 3.68% | **+2.75%** | +0.90% | — | 2.062 (266/129) | 25,083.19 | 10,240 | 384/384 (==plain & ==40b5) |
| `w8-vs40-q80p` | `32k-c4` | 1 | 464.56 | **461.39** | 486.05 | 475.31 | 4.52% | **-2.93%** | -5.07% | 35.45 | 0.772 (224/290) | 26,528.62 | 10,240 | 512/512 vs 40b56029 (A1&A2); vs spec=0: 32768-code-0@54: 2444->23735, 32768-code-3@125: 550->4277 |
| `w8-vs40-q80p-r2` | `32k-c4` | 1 | 477.63 | **466.79** | 475.16 | 476.39 | 0.52% | **-2.01%** | -2.27% | 35.45 | 0.772 (224/290) | 26,573.62 | 10,240 | 512/512 vs 40b56029 (A1&A2); vs spec=0: 32768-code-0@54: 2444->23735, 32768-code-3@125: 550->4277 |

### Pooled `6bd4e414` vs `40b56029` Summary (`r1 + r2` per Policy)

| `q80p_2048` | Cell | Brackets (`N`) | Pooled `40b56029` (`2N` arms) | Pooled `6bd4e414` (`N` arms) | Pooled Delta | Peak `6bd4e414` Run | Mean `c=4` Tot (`B` vs `A`) | Mean `acc/rnd` | Max Peak MiB | Policy Verdict |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `0` | `8k-c1` | 2 | 355.38 | **355.56** | **+0.05%** | **357.59** | — | 1.866 | 24,937.81 | Neutral baseline (`q80p=0`) |
| `0` | `8k-c4` | 1 | 516.46 | **520.43** | **+0.77%** | **520.43** | 108.47 vs 108.75 | 0.794 | 25,384.12 | Neutral baseline (`q80p=0`) |
| `0` | `32k-c1` | 2 | 353.11 | **350.89** | **-0.63%** | **355.54** | — | 1.941 | 25,171.31 | Neutral baseline (`q80p=0`) |
| `0` | `32k-c4` | 2 | 470.44 | **480.60** | **+2.16%** | **491.33** | 35.41 vs 35.39 | 0.772 | 26,471.06 | Recommended (`q80p=0`) |
| `1` | `8k-c1` | 2 | 352.45 | **354.73** | **+0.65%** | **358.30** | — | 1.866 | 24,777.31 | Recommended (`q80p=1`) |
| `1` | `8k-c4` | 1 | 518.93 | **523.00** | **+0.78%** | **523.00** | 110.48 vs 110.11 | 0.794 | 25,285.31 | Recommended (`q80p=1`) |
| `1` | `32k-c1` | 2 | 345.35 | **355.54** | **+2.95%** | **356.69** | — | 2.001 | 25,390.31 | Recommended (`q80p=1`) |
| `1` | `32k-c4` | 2 | 475.85 | **464.09** | **-2.47%** | **466.79** | 35.45 vs 35.47 | 0.772 | 26,573.62 | Avoid `q80p=1` at 32K c=4 (`-2.47%`) |

---

## 5. `#1263` / Wave-8 GPU Stage Profile Summary (`--profile`)

Full per-stage tables and verbatim logs are in [`STAGE_PROFILE.md`](STAGE_PROFILE.md).

- **`8k-c1` (`--profile --decode-timing`, 128 windows, `PDL=0` under `--profile`):** `40b56029` **`7.66 ms/window`** vs `6bd4e414` **`7.50 ms/window`** (`-0.16 ms`, **`-2.09%`**; `GDN VRAM hits` `1.53 -> 1.44 ms/win`, `GDN out-proj` `0.36 -> 0.34`, `stage+ple` `0.096 -> 0.072`).
- **`8k-c4` (`--profile --decode-timing`, 79 batch steps):** Aggregate profiled throughput `477.13` (`40b56029`, `tot=107.29`) -> **`484.23 tok/s`** (`6bd4e414`, `tot=108.05`, `+1.49%`). Note: 4-request `8k-c4` (79 batch steps `< 128` threshold) does not emit `basalt batch GPU stages (ms/window)`.
- **Unprofiled `--decode-timing` (`stage-profile-1263-*`, `PDL=129` on `6bd4e414`):** `8k-c1 = 357.82 tok/s`, `8k-c4 = 520.62 tok/s` (`tot=108.60`).

---

## 6. Factory Stock Clock & Power Telemetry (`#1263` & Wave-8 Cohort)

NVML polled every `40 ms` across cold launch, model load, prompt prefill, and decode windows under stock automatic P0/P1 switching (no manual overclock, clock lock, or power limit override). Full per-trial metrics across all `RTX PRO 4500 box` trials are in [`TELEMETRY.md`](TELEMETRY.md) and [`telemetry.json`](telemetry.json).

- **Cohort summary (`104` `#1263` / `Wave-8` / `stage` / `ref1263` trials):** P0=`1,231` samples, P1=`43,967` samples, non-P0/P1 init/idle samples=`{'8': 157, '3': 69, '5': 54}`, SM MHz range `232–2835 MHz`, memory P-state steps `[405, 810, 7001, 13365, 14001] MHz`, per-trial mean power `64.76–126.70 W`, peak power `204.73 W`.

---

## 7. Artifact Index & Attribution

- [`README.md`](README.md) — Receipt overview & quickstart recipe for RTX PRO 4500 (`sm_120`)
- [`RESULTS.md`](RESULTS.md) — Complete `#1263` (`40b56029`) and Wave-8 (`6bd4e414`) qualification report
- [`STAGE_PROFILE.md`](STAGE_PROFILE.md) — Side-by-side `--profile --decode-timing` solo GPU stage breakdown (`40b56029` vs `6bd4e414`)
- [`TELEMETRY.md`](TELEMETRY.md) & [`telemetry.json`](telemetry.json) — Per-trial NVML clock, P-state, and power telemetry
- [`trials.json`](trials.json), [`cells.json`](cells.json), [`inputs.json`](inputs.json), [`manifest.json`](manifest.json), [`binaries.sha256`](binaries.sha256) — Full machine-readable trial logs, CLI parameters, checksums, and binary hashes

Equal co-authors: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.
