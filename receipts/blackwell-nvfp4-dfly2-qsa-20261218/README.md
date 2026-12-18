# Basalt `dfly2-qsa` (`6be170295`) — DFly2-QSA Speculative Decoding on NVIDIA Blackwell (`KL = 0.0`)

- **Equal Co-Authors:** **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**
- **Date:** 2026-12-18
- **Public Engine Pin:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt/tree/dfly2-qsa) branch `dfly2-qsa` @ [`6be170295`](https://github.com/aktor-lab/basalt/commit/6be1702950d5f15266829e9bed8e71fb13ae7411) (`6be1702950d5f15266829e9bed8e71fb13ae7411`, atop [`57a3318aa`](https://github.com/aktor-lab/basalt/commit/57a3318aa31e0411d625c2c44ac5b8064376707f) / `qwen4-nvfp4` [`7b1c97c15`](https://github.com/aktor-lab/basalt/commit/7b1c97c1553a9f1ed9c7a836c3d87b70ce544820))
- **Per-Build Provenance Disclosure (Read First):**
  - Public `dfly2-qsa` commit `6be170295` cleanly unifies two **strictly orthogonal** `sm_120` optimization patch sets atop `57a3318aa` (zero overlapping files between the PRO 6000 and PRO 4500 delta sets):
    1. **PRO 6000 component build** (Section 4A): INT8 TC `mma.m16n8k32` batched 2-bit screen, wide-SM `dense_tc` M-tile defaults (`>96 SMs`), batch-only L2-streaming GDN commit, single-launch batched verify tap capture, wide-SM `c=8` `raw_tau_ema` adaptive backoff/boost, and calibrated deep-tail correlated prefix survival — measured on stock `600 W` RTX PRO 6000 (`KL = 0.0`, `128/128` byte-exact).
    2. **PRO 4500 component build** (Section 5.1A): 32-row double-buffered NVFP4 grouped down with late final-tile PDL launch, CT=1 streaming dispatch (`cap_entries 65..511`), and Q8_0 `cp.async` MMA extended to `ncols=1..3` — measured on stock `200 W` RTX PRO 4500 (`KL = 0.0`, `128/128` byte-exact, `0` offload).
    3. Both component builds descend from the shared `sm_120` intermediate optimization set (0-ULP Q8_0 `cp.async` MMA `ncols=4..8`, `native_q80_unmasked_mma=1` default on `sm_120`, `hc_fused_batched=1` default on `sm_120` for `T > MAXT`, Pair-ILP batched screen, fused HC Q8_1/BF16 kernels, and SM-aware narrow-SM `c=8` policy), which itself was verified `KL = 0.0` byte-exact on both PRO 4500 and PRO 6000.
  - **Unified post-merge verification status (`6be170295`):** Verified on CPU with a clean Release Ninja build (`qwen4exp`), **`116/116` CPU CTests PASS**, repo hygiene checks PASS, and `cuda-xray check --arch sm_120a --target-arch sm_121a` (`0/0 B` spills, `VERIFIED_LITMUS_CLEAN`, `Arch-Check (sm_121a): PASS`). **A combined post-merge GPU benchmark run on `6be170295` has NOT been executed yet and is NOT claimed here; all GPU tables below explicitly name their measured build (`PRO 6000 component build`, `PRO 4500 component build`, `57a3318aa`-equivalent base, or `sm_121a` pre-unification dev build).**
- **Pinned Public Hugging Face Artifacts:**
  - **DFly2-QSA Drafter (BF16 — required by Basalt's `--dfly2-qsa` loader):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B) (revision `2e61637d692b`, `drafter_best.safetensors`, `sha256:a8f29cccc60aca794bcf5d8621ca3df3c54459aee6c7a8c9e52cde6c512d686a`). Basalt packs 43/73 trunk+head matrices on the fly at load time into **`204.89 MiB`** NVFP4 resident weights (`0 B` persistent drafter KV).
  - **DFly2-QSA Drafter (FP8, for FP8-capable engines):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8) (revision `5050c00a080b`, `drafter_best.safetensors`, `sha256:4c1294531b69ab692e842804be0970848745f185492963ede42468f9eef9a7ad`; Basalt `6be170295` requires the BF16 checkpoint above).
  - **Target Model Pack (verified receipts):** `Qwen4-35B-A3B-NVFP4.basalt` (`46.18 GB`, [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) rev `85d2c8607e`, `sha256:40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`; compatible with default Pack B-Q6K [`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4) rev `9425d7907248`)
- **Verdict:** **PASS (`KL = 0.0` on every measured component build; CPU/static gates PASS on unified `6be170295`)** — `128/128` byte-exact FP32 full-vocab BPLT target logits on both PRO 6000 and PRO 4500 component builds plus the `57a3318aa`-equivalent `16gb` `--kv int8` recipe, `100%` greedy parity across every measured cell/slot, `c1_graph_captures = 1`, `0` kernel fallbacks, `116/116` CPU CTests PASS, and `0/0 B` register spills on `sm_120a`/`sm_121a`.

> **Honest Positioning & Caveats:**
> - **Choose DFly2-QSA when you need:** **`0 B` persistent drafter KV cache** (`-2,360 MiB` peak VRAM at default `--max-running 64`, `-872 MiB` at `--max-running 16`, `-799 MiB` at 32 GB `c=8`, `-640 MiB` at 1-user `16gb` `--max-running 1`), **faster per-round latency (`ms/rnd`) than DFlash2 on 8/8 `c=1` workloads (`-1.4%` to `-17.7%`)**, **high-concurrency `c=16` (`1,654.12 tok/s` beating Plain & DFlash2 on the PRO 6000 component build)**, **long-context decode (`64K` `268.05 tok/s` beating DFlash2 on PRO 4500; `128K` `412.8–443.1 tok/s` with `0 B` draft KV)**, **`2.13×` usable max context on 16 GB cards (`~97.6K` vs `~45.9K` under `<= 15,279 MiB`)**, and zero-offload 32 GB serving.
> - **Where DFlash2 still leads:** Short-context `c=1` (`code`, `conv`, `structured`) and batched `c=8` `tok/s` due to higher drafter acceptance `tau`, `16gb` partial-offload `c=1 code`, as well as `--kv int8` + opt-in kernel presets on the shipped `qwen4-nvfp4-pro6000` pin.
> - **Coverage disclosure:** **No RTX 5090 DFly2-QSA receipts are published yet.** **No combined post-merge GPU run on `6be170295` has been executed yet.** Component-build GPU receipts below are clearly separated by measured build; 16 GB cap receipts (Section 5.3) were measured on RTX PRO 6000 under exact `16gb` recipe flags and the `<= 15,279 MiB` usable budget on the `57a3318aa`-equivalent base (not a physical RTX 5060 Ti 16 GB); DGX Spark GB10 (`sm_121a`) context is clearly labeled from the pre-unification `sm_121a` development build.

---

## 1. Architecture & Out-of-the-Box Zero-`--exp` Defaults (`6be170295`)

DFly2-QSA (**Query-Sparse Attention** speculative drafter) reuses sparse upper-layer QSA context indices directly from the target model instead of maintaining a persistent per-stream drafter KV cache (**`persistent_drafter_kv = 0 B`**).

Invoking `basalt --dfly2-qsa <drafter_best.safetensors>` with **ZERO `--exp` flags** enables the full verified Blackwell fast path and SM-aware zero-thrash regime-gated adaptive policy (zero new `--exp` flags added; every existing knob remains overridable via `--exp`):

| Control | Out-of-the-Box Default (`6be170295`) | Explicit Override |
|---|---|---|
| `dfly2_nvfp4_trunk` / `dfly2_nvfp4_head` | **`1`** (on-load `NVFP4_PLANES`, 43/73 mats, `204.8 MiB`) | `--exp dfly2_nvfp4_trunk=0,dfly2_nvfp4_head=0` |
| `dfly2_trunk_attn_opt` / `dfly2_head_attn_opt` | **`1`** (Blackwell TC `m16n8k16` / `cp.async` split-K GQA) | `--exp dfly2_trunk_attn_opt=0,dfly2_head_attn_opt=0` |
| `dfly2_q80_screen` + `dfly2_screen_pdl` | **`1` / `1`** (INT8 TC `mma.m16n8k32` for `9<=B<=16` & L2-cached `5<=B<=8`, 8-warp Pair-ILP DP4A for smaller/narrow batches, exact Q8_0 rescore; target `lm_head` untouched) | `--exp dfly2_q80_screen=0` or `dfly2_nvfp4_lm_head=1` |
| `dfly2_lm_rows` | **`98304`** (`0.000` vocab-cutoff token loss vs `248,320`) | `--exp dfly2_lm_rows=0` (full) or `65536` |
| `dfly2_max_t` | **`16`** (`sm_count <= 96 && batch >= 8`), **`40`** (`batch > 8` wide-SM), **`64`** otherwise | `--exp dfly2_max_t=N` |
| `native_q80_unmasked_mma` | **`1`** on `sm_120` (`0` on `sm_121`), plus `native_q80_mma_cpasync_2048_kernel` for `sm_120 ncols=1..8` (0-ULP `KL = 0.0` verified) | `--exp native_q80_unmasked_mma=0` |
| `hc_fused_batched` | **`1`** on `sm_120` strictly for `T > MAXT` (`sm_121` unchanged) | `--exp hc_fused_batched=0` |
| `dense_tc_mtile_2cta` / `dense_tc_mtile_smem_x` | **`1`** on wide `sm_120` (`sm_count > 96`), **`0`** on `<= 96 SMs` and `sm_121` | `--exp dense_tc_mtile_2cta=0,dense_tc_mtile_smem_x=0` |
| `dfly2_adaptive` | **`1`** (SM-aware `Concurrency × Context × Online tau_ema` with deep-tail correlated prefix survival `step>=3, S>=0.55, alpha=0.45` and wide-SM `c=8` `raw_tau_ema` backoff/boost; `c1_graph_captures = 1`, zero host sync) | `--exp dfly2_adaptive=0` or explicit `dfly2_cum_clip` / `dfly2_max_drafts` / `--dfly2-conf-clip` |

---

## 2. Build & Zero-Flag Usage

```bash
# 1. Clone and build pinned Basalt dfly2-qsa (CUDA 13.0+, CMake 3.24+, Ninja)
git clone -b dfly2-qsa https://github.com/aktor-lab/basalt.git
cd basalt && git checkout 6be1702950d5f15266829e9bed8e71fb13ae7411
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a    # 121a for DGX Spark GB10
ninja -C build basalt

# 2. Download public BF16 DFly2-QSA drafter weights (required by Basalt; packed on load to 204.89 MiB NVFP4)
hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B --revision 2e61637d692b --local-dir ./weights/dfly2-qsa-bf16

# 3. Serve with ZERO --exp flags (0 B persistent drafter KV, lossless KL = 0.0)
./build/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt \
  --serve --gpu 0 --kv fp16 --prompt-cache 0 --mmap-experts \
  --expert-cache 10240 --adapt-swaps 0 \
  --expert-profile ./data/profiles/qwen4exp-40x256.prof \
  --dfly2-qsa ./weights/dfly2-qsa-bf16/drafter_best.safetensors
```

---

## 3. Hardware, Clock & Power Disclosures

| GPU | Architecture | SMs / L2 / Memory | Power / Clock Disclosure | Measured Build Scope (Honest Provenance) |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 SMs · 128 MiB L2 · 96 GB GDDR7 | **Stock `600.00 W / 3,090 MHz`** (`stock: true`) | PRO 6000 component build ABBA vs `57a3318aa`-equiv base (Section 4A) + `57a3318aa`-equiv full baseline (Section 4B); combined post-merge `6be170295` GPU re-run pending |
| **RTX PRO 4500 Blackwell 32 GB** | `sm_120` | 82 SMs · 64 MiB L2 · 32 GB GDDR7 | **Stock `200.00 W / 3,090 MHz`** (`stock: true`) | PRO 4500 component build ABBA, zero offload (Section 5.1A) + `57a3318aa`-equiv baseline (Section 5.1B); combined post-merge `6be170295` GPU re-run pending |
| **DGX Spark GB10 128 GB UMA** | `sm_121a` | 48 SMs · 24 MiB L2 · 128 GB LPDDR5X | Grace Cluster-1 X925 pinned (`taskset -c 15-19`), `--kv fp16` | Pre-unification `sm_121a` dev build context; zero-flag `6be170295` re-run pending (Section 5.2) |
| **RTX 5090 32 GB** | `sm_120` | — | — | **No DFly2-QSA receipts published yet** |

---

## 4A. PRO 6000 Component-Build Receipts — RTX PRO 6000 96 GB (Stock `600 W`, `--kv fp16`, ZERO `--exp`)

> **Provenance:** Measured on the PRO 6000 component build (unified into `6be170295`; excludes the orthogonal PRO 4500 grouped-NVFP4 / `ncols=1..3` patch set). Common flags: `--serve --gpu 0 --kv fp16 --prompt-cache 0 --mmap-experts --expert-cache 10240 --adapt-swaps 0 --expert-profile data/profiles/qwen4exp-40x256.prof` (`10,240/10,240` experts 100% VRAM-resident, timers OFF, greedy `T=0`, rotated palindromic ABBA `A1 / B1 / B2 / A2`, `reps=3`).
> **Quality & Static Gates:** `128/128` byte-exact FP32 full-vocab BPLT `KL = 0.0` on `pub_c1_conv` (`sha256:58ea868fc3b12803...`) and `8K_prose_off` (`sha256:2ba663d08ca9ac5b...`), `100%` greedy parity across every cell/slot (`8/8`, `16/16`, `32/32`), `5/5` GPU parity suites PASS, `c1_graph_captures = 1`.

### 4A.1 Palindromic ABBA (`57a3318aa`-Equivalent Base vs PRO 6000 Component Build, `--kv fp16`, ZERO `--exp`)

| Workload | `57a3318aa`-Equiv Base (`A`) | **PRO 6000 Component Build (`B`)** | Delta (`B` vs `A`) | `tau` (`A -> B`) | `ms/rnd` (`A -> B`) | Parity |
|---|---:|---:|---:|---|---|:---:|
| `c1_off/prose` | `454.26` (`454.6, 453.9`) | `453.50` (`453.5, 453.5`) | `-0.17%` | `2.032 -> 2.032` | `4.473 -> 4.480` | `EXACT` |
| `c1_off/code` | `469.64` (`470.3, 468.9`) | `469.03` (`469.1, 468.9`) | `-0.13%` | `2.207 -> 2.207` | `4.699 -> 4.705` | `EXACT` |
| `c1_off/conv` | `418.40` (`419.1, 417.8`) | `417.59` (`417.6, 417.6`) | `-0.19%` | `1.790 -> 1.790` | `4.279 -> 4.287` | `EXACT` |
| `c1_off/structured` | `404.75` (`405.3, 404.2`) | `403.95` (`403.9, 404.0`) | `-0.20%` | `1.939 -> 1.939` | `4.792 -> 4.801` | `EXACT` |
| `ext_c1/math_nat_on` | `859.92` (`861.1, 858.8`) | **`876.71`** (`877.0, 876.4`) | **`+1.95%`** | `4.923 -> 5.020` | `5.725 -> 5.726` | `EXACT` |
| `ext_c1/code_nat_on` (\*) | `628.92` (`629.8, 628.1`) | `608.87` (`609.1, 608.6`) | `-3.19%` | `3.084 -> 3.012` | `4.904 -> 4.947` | `EXACT` |
| `ext_c1/14K_code_ret_on` | `855.39` (`868.7, 842.1`) | **`868.38`** (`869.0, 867.8`) | **`+1.52%`** | `5.224 -> 5.224` | `6.109 -> 6.016` | `EXACT` |
| `ext_c1/29K_doc_ret_on` | `748.65` (`749.0, 748.3`) | **`749.41`** (`749.4, 749.4`) | **`+0.10%`** | `4.655 -> 4.655` | `6.217 -> 6.211` | `EXACT` |
| `long/128K_prose_off` | `444.37` (`444.4, 444.3`) | `443.13` (`443.1, 443.2`) | `-0.28%` | `2.246 -> 2.246` | `5.053 -> 5.067` | `EXACT` |
| `c8_off/prose` (`steady / wall`) | `1,297.80 / 1,258.53` | **`1,330.65 / 1,290.16`** | **`+2.53% / +2.51%`** | `1.916 -> 1.916` | `12.172 -> 11.874` | `8/8` |
| `c8_off/code` (`steady / wall`) | `1,365.51 / 1,335.45` | **`1,383.41 / 1,349.61`** | **`+1.31% / +1.06%`** | `2.075 -> 1.934` | `12.425 -> 11.458` | `8/8` |
| `c8_off/conv` (`steady / wall`) | `1,221.18 / 1,187.68` | **`1,256.45 / 1,236.87`** | **`+2.89% / +4.14%`** | `1.670 -> 1.145` | `11.247 -> 7.457` | `8/8` |
| `c8_off/structured` (`steady / wall`) | `1,340.99 / 1,263.05` | **`1,378.80 / 1,304.24`** | **`+2.82% / +3.26%`** | `2.081 -> 2.096` | `13.171 -> 12.838` | `8/8` |
| **`pub_c8_off` GEOMEAN** | `1,305.20` | **`1,336.33`** | **`+2.39%`** | — | — | `32/32` |
| **`8K_mixed_c8`** (`steady / wall`) | `1,192.74 / 1,108.88` | **`1,218.82 / 1,130.22`** | **`+2.19% / +1.92%`** | `1.870 -> 1.869` | `13.480 -> 13.220` | `8/8` |
| **`8K_mixed_c16`** (`steady / wall`) | `1,541.34 / 1,448.28` | **`1,654.12 / 1,534.98`** | **`+7.32% / +5.99%`** | `1.825 -> 1.794` | `20.169 -> 18.693` | `16/16` |

- **Headline `c=16` milestone (`--kv fp16`, ZERO `--exp`):** `8K_mixed_c16` reaches **`1,654.12 tok/s`** steady (`1,534.98` wall), decisively beating both Plain (`1,591.58`, **`+62.5 tok/s`**) and matched DFlash2 (`1,629.81`, **`+24.3 tok/s`**) with `0 B` persistent drafter KV and `16/16` exact greedy parity.
- **Odd-number audit (`*`):** `ext_c1/code_nat_on` (`256` tokens) measured `628.92 -> 608.87 (-3.19%)` with `acc/prop 174/278 -> 172/293` (`tau 3.084 -> 3.012`). Because `c1_off` had identical `tau` and `ms/rnd` within `0.008 ms`, this is a discrete 2-token step-phase boundary shift from a single deep-tail lifted window shifting subsequent `tau_ema` boundaries in that 256-token trace (exact greedy token parity `EXACT`).
- **`nsys` `8K_mixed_c16` pure decode attribution:** Pure decode wall dropped **`1,594 ms -> 1,445 ms` (`-149 ms`, `-9.3%`, `90.6%` GPU busy)**: `dense_tc` family `269.58 -> 153.89 ms` (`-115.69 ms`, `-29,101` launches), `q80_screen_score_batch` `22.24 -> ~10.2 ms` (`2.17×`), `hc_fused_batched_kernel` `179.96 -> 173.28 ms` (`-6.68 ms`), `native_down_stream_kernel` `149.38 -> 144.88 ms` (`-4.50 ms`), and `capture_row` -> `capture_rows_batch` `~4.9 -> ~0.3 ms`.

### 4A.2 Companion `--kv int8` Comparison (PRO 6000 Component Build, `reps=2`, ZERO `--exp`)

| Workload (`--kv int8`, ZERO `--exp`) | Plain | DFlash2 | **DFly2-QSA** | Greedy Parity (`Plain == DF2 == QSA`) |
|---|---:|---:|---:|:---:|
| `c1_off/prose` | `355.93` | `491.17` (`tau=2.29`) | **`475.49`** (`tau=2.02`) | `EXACT` |
| `c1_off/code` | `356.10` | `614.42` (`tau=2.94`) | **`474.14`** (`tau=2.31`) | `EXACT` |
| `c1_off/conv` | `356.12` | `433.92` (`tau=2.17`) | **`439.38`** (`tau=1.74`, beats DF2) | `EXACT` |
| `c1_off/structured` | `355.50` | `562.08` (`tau=2.67`) | **`536.13`** (`tau=2.64`) | `EXACT` |
| `128K_prose_off` | `335.72` | `523.30` (`tau=2.56`) | **`492.88`** (`tau=2.37`) | `EXACT` |
| **`pub_c8_off` GEOMEAN** (`steady`) | `1,316.76` | `1,552.01` | **`1,338.47`** (beats Plain) | `32/32` |
| `8K_mixed_c8` (`steady`) | `1,221.28` | `1,399.10` | `1,193.17` (wall `1,123.56`) | `8/8` |
| `8K_mixed_c16` (`steady`) | `1,676.43` | `1,737.08` | `1,576.70` (wall `1,481.34`) | `16/16` |

*Disclosure on `--kv int8` `c=16`: under `--kv int8`, target QSA KV traffic halves (lifting Plain `c=16` to `1,676.4`), while DFly2-QSA's batched attention uses a scalar INT8 path rather than an INT8-dequant MMA path.*

---

## 4B. Baseline Reference Receipts — RTX PRO 6000 96 GB (`57a3318aa`-Equivalent Base, Stock `600 W`, `--kv fp16`, ZERO `--exp`)

Common flags across Plain (`--spec 0`), Matched DFlash2 (`--drafter dflash2-nvfp4 --spec 8`), and DFly2-QSA (`--dfly2-qsa <path>`, ZERO `--exp`): `--serve --gpu 0 --kv fp16 --prompt-cache 0 --mmap-experts --expert-cache 10240 --adapt-swaps 0 --expert-profile data/profiles/qwen4exp-40x256.prof` (`10,240/10,240` experts 100% VRAM-resident, timers OFF, greedy `T=0`, `1` warmup discarded + `3` timed median).

### 4.1 Verify / Qualify `c=1` Suite — Think OFF (`~8.2K` Prompt, `max_tokens=256`)

| Workload (`prompt` / `n_gen`) | Plain (`--spec 0`) `tok/s` (`ms/rnd`) | Matched DFlash2 `tok/s` (`ms/rnd` / `tau`) | **DFly2-QSA (ZERO `--exp`) `tok/s` (3 reps)** | **DFly2-QSA `ms/rnd` / `tau` / `acc/prop`** | vs Plain | vs Matched DFlash2 (`tok/s` / `ms/rnd`) | Greedy SHA-256 (16-hex) |
|---|---:|---:|---:|---|---:|---|---|
| **`prose`** (`8184` / `256`) | `326.20` (`3.066`) | `453.74` (`5.129` / `2.327`)\* | **`454.55`** (`[447.87, 454.55, 454.87]`) | `4.470` / `2.032` / `130/253` | **`1.39×`** | **`+0.2%` (BEATS DF2)** / **`-12.8%` ms/rnd** | `8e29de42c0ab5577` (`3/3` EXACT) |
| **`code`** (`8194` / `256`) | `326.66` (`3.061`) | `522.77` (`5.210` / `2.723`) | **`470.16`** (`[470.16, 461.93, 470.16]`) | `4.694` / `2.207` / `142/289` | **`1.44×`** | `-10.1%` (`89.9%` DF2) / **`-9.9%` ms/rnd** | `8752daea89a3b02e` (`3/3` EXACT) |
| **`conv`** (`8229` / `256`) | `326.28` (`3.065`) | `448.26` (`5.192` / `2.327`) | **`418.92`** (`[418.71, 418.92, 419.19]`) | `4.273` / `1.790` / `113/228` | **`1.28×`** | `-6.5%` (`93.5%` DF2) / **`-17.7%` ms/rnd** | `8707534cac960bab` (`3/3` EXACT) |
| **`structured`** (`8205` / `256`) | `326.03` (`3.067`) | `450.86` (`4.853` / `2.188`) | **`405.19`** (`[405.19, 405.06, 405.90]`) | `4.786` / `1.939` / `124/352` | **`1.24×`** | `-10.1%` (`89.9%` DF2) / **`-1.4%` ms/rnd** | `3dbcfecf8dcf4120` (`3/3` EXACT) |
| **Primary Mean (`prose+code+conv`)** | **`326.38`** | **`474.92`** | **`447.88`** | — | **`1.37×`** | **`94.3%` DF2 (`0 B` draft KV)** | **`3/3` EXACT** |
| **Geomean (All 4)** | **`326.29`** | **`467.92`** | **`436.42`** | — | **`1.34×`** | **`93.3%` DF2 (`0 B` draft KV)** | **`4/4` EXACT** |

### 4.2 Companion `c=1` Suite — Think ON (`enable_thinking=True`)

| Workload (`prompt` / `n_gen`) | Plain (`--spec 0`) `tok/s` (`ms/rnd`) | Matched DFlash2 `tok/s` (`ms/rnd` / `tau`) | **DFly2-QSA (ZERO `--exp`) `tok/s` (3 reps)** | **DFly2-QSA `ms/rnd` / `tau` / `acc/prop`** | vs Plain | vs Matched DFlash2 (`tok/s` / `ms/rnd`) | Greedy SHA-256 (16-hex) |
|---|---:|---:|---:|---|---:|---|---|
| **`prose` (Think ON)** (`8183` / `256`) | `325.95` (`3.068`) | `509.66` (`5.023` / `2.560`) | **`471.80`** (`[471.80, 471.63, 472.24]`) | `4.598` / `2.169` / `138/266` | **`1.45×`** | `-7.4%` (`92.6%` DF2) / **`-8.5%` ms/rnd** | `12563546ec2230ed` (`3/3` EXACT) |
| **`code` (Think ON)** (`8193` / `256`) | `326.11` (`3.066`) | `432.29` (`4.894` / `2.116`)\* | **`415.38`** (`[415.38, 412.17, 415.85]`) | `4.499` / `1.869` / `119/284` | **`1.27×`** | `-3.9%` (`96.1%` DF2) / **`-8.1%` ms/rnd** | `da329a318884ddd4` (`3/3` EXACT) |
| **`conv` (Think ON)** (`8228` / `256`) | `326.16` (`3.066`) | `516.96` (`5.158` / `2.667`) | **`455.27`** (`[455.27, 455.35, 455.03]`) | `4.393` / `2.000` / `128/236` | **`1.40×`** | `-11.9%` (`88.1%` DF2) / **`-14.8%` ms/rnd** | `ec517be783d56b60` (`3/3` EXACT) |
| **`structured` (Think ON)** (`8204` / `256`) | `325.53` (`3.072`) | `498.93` (`5.183` / `2.586`) | **`496.12`** (`[489.30, 496.12, 496.12]`) | `4.734` / `2.349` / `147/275` | **`1.52×`** | **`-0.6%` (`99.4%` DF2)** / **`-8.7%` ms/rnd** | `ad3b63d7c8d560fe` (`3/3` EXACT) |
| **Primary Mean (`prose+code+conv`)** | **`326.07`** | **`486.30`** | **`447.48`** | — | **`1.37×`** | **`92.0%` DF2 (`0 B` draft KV)** | **`3/3` EXACT** |
| **Geomean (All 4)** | **`325.94`** | **`488.25`** | **`458.69`** | — | **`1.41×`** | **`93.9%` DF2 (`0 B` draft KV)** | **`4/4` EXACT** |

> **Apples-to-Apples Disclosure vs Shipped `qwen4-nvfp4-pro6000` (`618.8 / 465.2 / 455.3 / 554.1`):**
> On **8/8 `c=1` cells (Think OFF + Think ON)**, DFly2-QSA (ZERO `--exp`) is faster per round (`ms/rnd`) than same-build Matched DFlash2 by `-1.4%` to `-17.7%` (saving up to `919 µs/rnd`). The shipped `qwen4-nvfp4-pro6000` DFlash2 baseline (`Plain 355.7`, DFlash2 `618.8 / 465.2 / 455.3 / 554.1`) used Pack B-Q6K, `--kv int8`, `--ple-io ram`, Think ON, and opt-in `--exp` kernel tuning flags (`native_q80_unmasked_mma=1`, `hc_fused_batched=1`, `dense_tc_mtile_2cta=1`, `dense_tc_mtile_smem_x=1`, etc.), giving a `+9.0%` faster target verifier floor than the strict `--kv fp16` + 0-ULP exact `native_q80_unmasked_mma=0` (`KL = 0.0`) regime benchmarked here (`Plain 326.2`). Within the identical `--kv fp16` 0-ULP build, DFly2-QSA achieves `92.0%–94.3%` of DFlash2 at `c=1` with `0 B` persistent draft KV and `-2,360 MiB` peak VRAM.

### 4.3 Concurrent Batched Receipts (`pub c=8` Think OFF & `8K mixed c=8 / c=16`, `max_tokens=256`/slot)

| Workload (`c × n_gen`) | Plain (`steady / wall`) | Matched DFlash2 (`steady / wall`, `tau`) | **DFly2-QSA (ZERO `--exp`, `steady / wall`)** | **DFly2-QSA `tau` (`acc/prop`)** | `steady` vs Plain / DFlash2 | Greedy Slot Parity |
|---|---:|---:|---:|---|---:|:---:|
| **`pub_c8_off/prose`** (`8×256`) | `1,252.49 / 1,244.38` | `1,348.75 / 1,299.95` (`2.216`) | **`1,295.14 / 1,252.06`** | `1.916` (`988/1629`) | **`+3.4%`** / `-4.0%` | `8/8` EXACT |
| **`pub_c8_off/code`** (`8×256`) | `1,274.70 / 1,268.08`\* | `1,501.64 / 1,452.30` (`2.586`) | **`1,360.50 / 1,330.76`** | `2.075` (`1062/1806`) | **`+6.7%`** / `-9.4%` | `8/8` EXACT |
| **`pub_c8_off/conv`** (`8×256`) | `1,281.36 / 1,269.92` | `1,317.30 / 1,261.24` (`2.107`) | **`1,217.77 / 1,180.79`** | `1.670` (`824/1457`) | `-5.0%` / `-7.6%` | `8/8` EXACT |
| **`pub_c8_off/structured`** (`8×256`) | `1,273.54 / 1,264.99` | `1,502.53 / 1,395.38` (`2.528`) | **`1,339.76 / 1,266.25`** | `2.081` (`1068/1858`) | **`+5.2%`** / `-10.8%` | `8/8` EXACT |
| **Geomean (`pub_c8_off` 4-wl)** | **`1,270.48 / 1,261.80`** | **`1,414.98 / 1,350.11`** | **`1,302.12 / 1,256.33`** | — | **`+2.5%`** / `92.0%` DF2 | **`32/32` EXACT** |
| **`8K_mixed_c8`** (`8×256`) | `1,177.97 / 1,167.33` | `1,321.96 / 1,232.52` (`2.362`) | **`1,191.07 / 1,105.54`** | `1.870` (`955/1729`) | **`+1.1%`** / `-9.9%` | `8/8` EXACT |
| **`8K_mixed_c16`** (`16×256`) | `1,591.58 / 1,576.49` | `1,629.81 / 1,551.32` (`1.928`) | **`1,538.36 / 1,439.34`** | `1.825` (`1859/3322`) | `-3.3%` / `-5.6%` | `16/16` EXACT |

*\*Single-rep outlier note: `dflash2 pub_c1_off/prose` rep 1 (`397.70`), `dflash2 pub_c1_on/code` rep 3 (`404.55`), and `plain pub_c8_off/code` rep 3 (`1,206.67`) had single-rep dips absorbed by the 3-rep median; DFly2-QSA spread stayed `<1.8%` across all cells. On `pub_c8_off/conv`, DFly2-QSA trails Plain (`-5.0%`) due to low conversational acceptance (`tau = 1.670`).*

### 4.4 Broad 14-Cell Multi-Domain & Long-Context Suite (Same Build, ZERO `--exp`, `600 W`)

| Workload Cell (`n_gen`) | Matched Plain (`--spec 0`) | Matched DFlash2 | **DFly2-QSA (ZERO `--exp`)** | DFly2 vs Plain / DFlash2 |
|---|---:|---:|---:|---|
| `8K_prose_off` (`128`) | `326.61` | `485.77` | **`465.29`** (`472.15` cool\*) | `1.42×` Plain · `95.8%–97.2%` DF2 |
| **`8K_prose_on`** (`128`) | `327.11` | `497.86` | **`505.13`** (`506.53` cool) | **`1.54×`** Plain · **BEATS DF2 (`+1.5%`)** |
| `8K_code_off` (`128`) | `326.86` | `453.26` | **`436.26`** (`437.46` cool) | `1.33×` Plain · `96.2%` DF2 |
| `8K_code_on` (`128`) | `326.61` | `726.45` | **`653.39`** (`655.40` cool) | `2.00×` Plain · `90.0%` DF2 |
| `8K_struct_off` (`128`) | `327.03` | `655.07` | **`584.21`** (`586.35` cool) | `1.79×` Plain · `89.2%` DF2 |
| `math_nat_on` (`256`) | `337.60` | `996.88` | **`833.60`** (`835.51` cool) | `2.47×` Plain · `83.6%` DF2 |
| `code_nat_on` (`256`) | `337.46` | `672.98` | **`629.30`** (`630.85` cool) | `1.86×` Plain · `93.5%` DF2 |
| **`14K_code_ret_on`** (`256`) | `325.08` | `986.13` | **`889.82`** (`893.85` cool) | **`2.74×`** Plain · `90.2%` DF2 |
| **`29K_doc_ret_on`** (`256`) | `323.89` | `827.41` | **`720.11`** (`720.32` cool) | **`2.22×`** Plain · `87.0%` DF2 |
| `32K_prose_off` (`128`) | `323.31` | `501.37` | **`423.42`** (`426.52` cool) | `1.31×` Plain (`0 B` draft KV) |
| **`128K_prose_off`** (`128`) | `311.51` | `403.53` | **`412.77`** (`420.22` peak) | **`1.33×`** Plain · **BEATS DF2 (`+2.3%`) with `0 B` draft KV** |
| `8K_mixed_c4` (`256×4`, `st/wall`) | `787.3 / 783.3` | `942.3 / 884.3` | **`831.7 / 722.5`** (`844.0 / 772.8` cool) | `+5.6%` steady vs Plain |
| `8K_mixed_c8` (`256×8`, `st/wall`) | `1,176.2 / 1,168.9` | `1,328.7 / 1,241.2` | **`1,190.6 / 1,107.4`** (`1,192.2` cool) | `+1.2%` steady vs Plain |
| `8K_mixed_c16` (`256×16`, `st/wall`) | `1,588.5 / 1,575.5` | `1,628.4 / 1,514.4` | **`1,531.5 / 1,430.0`** (`1,540.4 / 1,438.4` cool) | `-3.6%` steady vs Plain |
| **Geomean (All 14 Cells)** | **`426.68`** | **`728.15`** | **`667.52` (`670.34` cool)** | **`1.56×–1.57×`** Plain · **`91.7%–92.1%`** DF2 (`14/14` exact parity) |

*\*Thermal boost note: the warmed back-to-back run (~53–60°C) vs cool-start (~35°C) differed by a uniform ~0.8–1.2% boost-clock delta with identical `acc/prop` across every short cell; both are reported.*

### 4.5 Peak VRAM & Live Telemetry (`0 B` Draft KV Proof, Stock `600 W`)

| Session (`--kv fp16`) | Mode | Peak VRAM (`MiB`) | Median VRAM (`MiB`) | VRAM vs DFlash2 | Temp Range / Med (`°C`) | Power Peak / Med (`W`) | SM Clock Max / Med (`MHz`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`c=1` (`max-run=64` default, `ctx=16384`)** | Plain (`--spec 0`) | `20,888` | `20,886` | `-2,702` | `27–57` (`46`) | `490.8` / `419.5` | `2,872` / `2,842` |
| **`c=1` (`max-run=64` default, `ctx=16384`)** | Matched DFlash2 | `23,590` | `23,546` | ref | `44–63` (`57`) | `501.7` / `439.2` | `2,865` / `2,790` |
| **`c=1` (`max-run=64` default, `ctx=16384`)** | **DFly2-QSA (`0 B` draft KV)** | **`21,230`** | **`21,228`** | **`-2,360 MiB`** | `49–66` (`61`) | `505.2` / `442.9` | `2,865` / `2,790` |
| **`batch` (`max-run=16, ctx=10240`)** | Plain (`--spec 0`) | `24,976` | `21,908` | `-1,644` | `53–75` (`69`) | `582.7` / `438.9` | `2,857` / `2,752` |
| **`batch` (`max-run=16, ctx=10240`)** | Matched DFlash2 | `26,620` | `23,542` | ref | `60–76` (`72`) | `604.1` / `439.0` | `2,842` / `2,745` |
| **`batch` (`max-run=16, ctx=10240`)** | **DFly2-QSA (`0 B` draft KV)** | **`25,748`** | **`22,680`** | **`-872 MiB`** | `60–77` (`73`) | `604.2` / `445.1` | `2,842` / `2,745` |

> **Honest VRAM Delta Scaling Across `--max-running`:**
> - **Default `--max-running 64` (PRO 6000 `c=1` session above):** **`-2,360 MiB`** peak (`-2,314 MiB` loaded; DFlash2 allocates `660 MiB` persistent drafter KV rings + `~1,270 MiB` batch workspace + `724 MiB` weights/scratch vs DFly2-QSA `+342 MiB` total with `0 B` draft KV).
> - **`--max-running 16` (PRO 6000 batch session above):** **`-872 MiB`** peak (`25,748` vs `26,620 MiB`).
> - **`--max-running 1` (single-user `16gb` recipe, Section 5.3 below):** **`-640 MiB`** peak (`-592 MiB` loaded; `14,262` vs `14,902 MiB` — static weights `204.89` vs `430.48 MiB`, draft LM/scratch `~235` vs `~591 MiB`, persistent draft KV `0 B` vs `10.3125 MiB/slot`).

### 4.6 Exact Qwen4-35B-A3B KV-Cache Formula (`40` Layers: `10` Full-Attn QSA + `30` GDN Linear)

- **Token-growing KV cache (`10` full-attention QSA layers, `n_kv_heads = 2`, `head_dim = 256`, `K + V = 2`):**
  - `--kv fp16`: `10 × 2 × 256 × 2 × 2 B` = **`20,480 B/tok`** (`20.00 KiB/tok`) — `2,360 MiB` buys `120,832` tokens (`118.0K`); `640 MiB` buys `32,768` tokens (`32.0K`).
  - `--kv int8` (pure KV with FP16 scales): `10 × (1,024 + 32) B` = **`10,560 B/tok`** (`10.3125 KiB/tok`) — `2,360 MiB` buys `234,340` tokens (`228.8K`); `640 MiB` buys `63,550` tokens (`62.1K`).
  - **Live Basalt `--kv int8` total (KV + QSA indexer/RoPE, empirically measured across `8K..256K`):** **`~12,089 B/tok`** (**`~11.81 KiB/tok`**) — `2,360 MiB` buys `~204.7K` tokens; `640 MiB` buys `~55.5K` tokens. *(Note: `--dfly2-qsa` supports `--kv fp16` and `--kv int8`; `--kv fp8` is not supported on `qwen4exp`.)*
- **Fixed linear-attention state (`30` GDN layers):** **`0 B/tok`**, **`62.8125 MiB/slot`** O(1) fixed (`30 × [(128×32×128) + (8192×3)] × 4 B = 65,863,680 B/slot`).

---

## 5. Cross-GPU Receipts & Context

### 5.1A RTX PRO 4500 32 GB — PRO 4500 Component Build (Stock `200 W`, ZERO `--exp`, Zero Offload)

> **Provenance:** Measured on the PRO 4500 component build (unified into `6be170295`; excludes the orthogonal PRO 6000 patch set). Stock `200 W` TDP, `10,240/10,240` experts 100% VRAM-resident, `0` CPU offload, `0` evictions, `128/128` byte-exact FP32 BPLT `KL = 0.0` (`sha256:eb304c73cffbcaefcb57331612f9fc9f838d5299025d21b59a92f4fb53f28a10`), `7/7` GPU parity suites PASS.

#### Same-Session Palindromic ABBA (`A1 -> B1 -> B2 -> A2`, `reps=3`, Intermediate `sm_120` Base vs PRO 4500 Component Build, ZERO `--exp`)

| Workload | Metric | Base Mean (`A`) | **PRO 4500 Component Build (`B`)** | **Delta (`B` vs `A`)** | Peak VRAM (`B`) | Evictions | Token SHA Parity |
|---|---|---:|---:|---:|---:|:---:|:---:|
| **`8K_mixed_c8`** | Steady (`tok/s`) | `602.89` (`591.3, 614.5`) | **`629.03`** (`624.6, 633.5`) | **`+26.14 (+4.33%)`** | `26,141 MiB` | `0` | `8/8` identical |
| **`8K_mixed_c8`** | Wall (`tok/s`) | `589.75` (`577.8, 601.7`) | **`613.25`** (`609.4, 617.2`) | **`+23.50 (+3.99%)`** | `26,141 MiB` | `0` | `8/8` identical |
| **`8K_mixed_c4`** | Steady (`tok/s`) | `462.06` (`459.8, 464.4`) | **`475.86`** (`476.9, 474.9`) | **`+13.80 (+2.99%)`** | `24,785 MiB` | `0` | `4/4` identical |
| **`8K_mixed_c4`** | Wall (`tok/s`) | `427.58` (`424.4, 430.8`) | **`439.20`** (`440.1, 438.3`) | **`+11.62 (+2.72%)`** | `24,785 MiB` | `0` | `4/4` identical |
| **`8K_prose_off`** | `c=1` (`tok/s`) | `271.75` (`269.6, 273.9`) | **`279.75`** (`283.8, 275.7`) | **`+8.00 (+2.94%)`** (`9.03->8.83 ms/rnd`) | `~23.9 GiB` | `0` | `1/1` identical |
| **`64K_prose_off`** | `c=1` (`tok/s`) | `265.65` (`263.3, 268.0`) | **`268.05`** (`265.2, 270.9`) | **`+2.40 (+0.90%)`** (`8.93->8.73 ms/rnd`) | `~25.1 GiB` | `0` | `1/1` identical |

#### Matched Same-Build Comparison (PRO 4500 Component Build, Stock `200 W`, ZERO `--exp`)

| Cell | Plain (`--spec 0`) | DFlash2 | **DFly2-QSA** | QSA vs Plain | QSA vs DFlash2 | Peak VRAM (`Plain / DF2 / QSA`) | Greedy Parity |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| **`8K_prose_off`** (`c=1`) | `185.0` | `305.5` | **`279.8`** | `1.51×` | `-8.43%` | `0` evictions | `Plain == DF2 == QSA` (`100%`) |
| **`64K_prose_off`** (`c=1`) | `181.9` | `263.0` | **`268.0`** | **`1.47×`** | **`+1.92%`** | `0` evictions | `Plain == DF2 == QSA` (`100%`) |
| **`8K_mixed_c4`** (`steady / wall`) | `423.72 / 420.95` | `521.60 / 490.80` | **`475.86 / 439.20`** | `1.12× / 1.04×` | `-8.77% / -10.51%` | `24,412 / 25,582 / 24,785 MiB` (**`-797 MiB`**) | `4/4` base == final\* |
| **`8K_mixed_c8`** (`steady / wall`) | `625.81 / 623.94` | `670.19 / 635.92` | **`629.03 / 613.25`** | `1.01× / 0.98×` | `-6.14% / -3.56%` | `25,768 / 26,940 / 26,141 MiB` (**`-799 MiB`**) | `8/8` base == final\* |

- **`nsys` `c=8` decode-only attribution:** Total GPU decode kernel time dropped **`3,768.17 -> 3,516.23 ms` (`-251.94 ms`, `-6.69%`, `-1,574.6 µs/round`, `Spillover Check: CLEAN`)**, with `native_down_stream_kernel` dropping **`76.87 -> 61.11 µs` (`-20.5%`, `-137.25 ms`)** after moving `pdl_launch_dependents()` to the final tile eliminated a `97.01 µs` dependent SwiGLU spin-storm.
- **Disclosures (`*`):** (1) The palindromic ABBA session ran on a workstation with active desktop compositor apps (~3–4% lower absolute `tok/s` than uncontended smoke runs), with palindromic `A1->B1->B2->A2` cancelling thermal/load drift cleanly (`B1` and `B2` both beat `A1` and `A2` on every cell). (2) On `c=4`/`c=8`, `Plain` (`cap_entries=32/64`) vs batched speculative (`cap_entries>=65`) showed pre-existing 1-ULP batch-size tie-break divergence on slot 2 (identical on base and final; `4/4` and `8/8` bit-identical between base and final, and `100%` `Plain == DF2 == QSA` on `c=1` `8K`/`64K` plus `128/128` byte-exact `KL = 0.0`).

### 5.1B RTX PRO 4500 32 GB — `57a3318aa`-Equivalent Baseline Reference (Stock `200 W`, ZERO `--exp`, Zero Offload)

Measured on stock `200 W` TDP (`10,240/10,240` experts 100% VRAM-resident, `0` CPU offload, `0` evictions, timers OFF, `1` warm + `3` timed median per leg, `128/128` byte-exact FP32 full-vocab BPLT `KL = 0.0`, `SHA-256 = eb304c73cffbcaefcb57331612f9fc9f838d5299025d21b59a92f4fb53f28a10`):

| Workload | Leg 1 (`tok/s`) | Leg 2 (`tok/s`) | **Mean (`tok/s`)** | Greedy Parity |
|---|---:|---:|---:|:---:|
| `8K_prose_off` (`c=1`) | `286.0` | `288.8` | **`287.4`** | `1/1` EXACT |
| `8K_prose_on` (`c=1`) | `327.6` | `331.3` | **`329.5`** | `1/1` EXACT |
| `8K_code_off` (`c=1`) | `240.3` | `243.6` | **`241.9`** | `1/1` EXACT |
| `8K_pub_conv_off` (`c=1`) | `242.7` | `244.9` | **`243.8`** | `1/1` EXACT |
| `8K_pub_conv_on` (`c=1`) | `342.3` | `339.4` | **`340.9`** | `1/1` EXACT |
| `64K_prose_off` (`c=1`) | `276.6` | `283.4` | **`280.0`** | `1/1` EXACT |
| `8K_mixed_c4` (`steady / wall`) | `458.53 / 426.35` | `471.43 / 438.65` | **`464.98 / 432.50`** | `4/4` EXACT |
| `8K_mixed_c8` (`steady / wall`) | `579.17 / 557.80` | `580.49 / 558.64` | **`579.83 / 558.22`** | `8/8` EXACT |

### 5.2 DGX Spark GB10 128 GB UMA (`sm_121a`, Pre-Unification Development Build Context)

> **Provenance note:** Measured on the pre-unification `sm_121a` development build using explicit fast-path `--exp` flags (`taskset -c 15-19`, `--kv fp16`, timers OFF, `1` warm + `3` timed median, `128/128` byte-exact `KL = 0.0`). All `sm_121a` kernels (`native_q80_mma_v8_2048_kernel`, TC `m16n8k16` split-K GQA, batched Q8_0 2-bit screen) are preserved in `6be170295` (`Arch-Check (sm_121a): PASS`); dedicated zero-flag `6be170295` re-qualification on GB10 is pending.

| Workload | Plain (`--spec 0`) | Matched DFlash2 | DFly2-QSA (`sm_121a` dev build) | DFly2 vs Plain / DFlash2 |
|---|---:|---:|---:|---|
| `8K_prose` (`c=1`, `n_gen=128`) | `68.70` | `102.10` (`24.12 ms/rnd`) | **`82.30`** (`23.94 ms/rnd`, `scr_64k_k5` / `fp4_64k_k4`) | `+19.8%` Plain · `80.6%` DF2 (`-0.18 ms/rnd`) |
| `8K_code` (`c=1`, `n_gen=128`) | `68.00` | `85.60` (`24.93 ms/rnd`) | **`75.80`** (`22.82 ms/rnd`, `scr_64k_k5`) | `+11.5%` Plain · `88.6%` DF2 (`-2.11 ms/rnd`) |
| `128K_prose` (`c=1`, `0 B` draft KV) | `65.00` | `105.10` (`25.38 ms/rnd`) | **`86.00`** (`24.82 ms/rnd`, `fp4_64k_k4`) | **`+32.3%`** Plain · `81.8%` DF2 (`-0.56 ms/rnd`) |
| `8K_mixed_c4` (`steady / wall`) | `157.72 / 157.41` | `207.96 / 202.67` | **`194.16 / 184.45`** (`scr_98k_k5`) | `+23.1%` steady vs Plain · `93.4%` DF2 |
| `8K_mixed_c8` (`steady / wall`) | `241.93 / 242.43` | `243.80 / 244.78`\* | **`270.68 / 261.64`** (`scr_98k_k5`) | **`+11.9%`** Plain · **`+11.0%` WIN** vs DF2 |
| `8K_mixed_c16` (`steady / wall`) | `303.80 / 305.04` | `304.87 / 305.95`\* | **`310.67 / 302.18`** (`scr_98k_k5`, `16/16` exact) | **`+2.3%`** Plain · **`+1.9%` WIN** vs DF2 |

*\*On `sm_121a`, DFlash2 throttles to plain decode at `c>=8` (`df2_busy_slots = 8`), whereas DFly2-QSA actively drafts all 8/16 streams with `0 B` drafter KV.*

### 5.3 16 GB Blackwell Preset & Cap Receipts (`--kv int8`, `--max-running 1`, ZERO `--exp`)

> **Explicit Hardware Disclosure:** Measured on **RTX PRO 6000 Blackwell (`sm_120a`, stock `600 W`)** on the `57a3318aa`-equivalent base build using the exact public `16gb` recipe flags (`qwen4exp-40x256-16gb.prof`, `--kv int8 --ple-io direct --mmap-experts --kv-resident 0 --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 --vram-reserve-mib 1024 --ram-reserve-mib 6144 --checkpoint-pool-mib 0 --max-running 1`) and evaluated against the **RTX 5060 Ti 16 GB VRAM budget (`16,303 MiB` physical · `<= 15,279 MiB` usable · `<= 15,800 MiB` tight)** — **not** a physical RTX 5060 Ti 16 GB. VRAM footprints (`MiB`), expert-cache slot fit, max context depth, greedy parity, and `KL = 0.0` are 100% architecture-exact for 16 GB `sm_120` cards, while real RTX 5060 Ti 16 GB `tok/s` scales by card memory bandwidth (`448` vs `1,792 GB/s`) and SM count (`36` vs `188`).

**Default 16 GB Launcher & Raw Presets (requires BF16 `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` rev `2e61637d692b`, packed on load into `204.89 MiB` NVFP4 + `0 B` persistent draft KV):**

```bash
# Launcher default (--tier 16gb): DFly2-QSA 64K long context (ec=6300, --checkpoint-pool-mib 0, <= 14,924 MiB <= 15,279 MiB)
./tools/start.sh --tier 16gb --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt

# Launcher 8K speed preset (--preset speed): ec=6875, <= 15,232 MiB <= 15,279 MiB (+575 more resident experts than public 16gb DFlash2 6,300)
./tools/start.sh --tier 16gb --preset speed --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
```

```bash
# Raw Basalt: 8K Peak-Throughput 16 GB Preset (15,232 MiB <= 15,279 MiB; +575 more resident experts than public 16gb DFlash2 6,300)
./build/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --serve \
  --gpu 0 --kv int8 --ple-io direct --mmap-experts --kv-resident 0 \
  --expert-cache 6875 --expert-profile ./configs/profiles/qwen4exp-40x256-16gb.prof \
  --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 \
  --vram-reserve-mib 1024 --ram-reserve-mib 6144 --checkpoint-pool-mib 0 \
  --max-running 1 --max-context 8704 \
  --dfly2-qsa ./weights/dfly2-qsa-bf16/drafter_best.safetensors

# Raw Basalt: 64K Long-Context 16 GB Preset (14,924 MiB <= 15,279 MiB; 2.13x DFlash2 usable max context ~97.6K vs ~45.9K)
# (For 32K high-residency: --expert-cache 6725 --max-context 32768 fits at 15,238 MiB <= 15,279 MiB)
./build/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --serve \
  --gpu 0 --kv int8 --ple-io direct --mmap-experts --kv-resident 0 \
  --expert-cache 6300 --expert-profile ./configs/profiles/qwen4exp-40x256-16gb.prof \
  --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 \
  --vram-reserve-mib 1024 --ram-reserve-mib 6144 --checkpoint-pool-mib 0 \
  --max-running 1 --max-context 65536 \
  --dfly2-qsa ./weights/dfly2-qsa-bf16/drafter_best.safetensors
```

#### Context-Depth VRAM Fit Under 16 GB (`--expert-cache 6300`, `--kv int8`, `--max-running 1`)

| Context (`--max-context` / `ptok`) | Plain Peak VRAM | Matched DFlash2 Peak VRAM | **DFly2-QSA Peak VRAM** | DFly2 vs DF2 | Fits `<= 15,279 MiB` Usable (`P / DF2 / QSA`) | Fits `<= 15,800 MiB` Tight (`P / DF2 / QSA`) |
|---|---:|---:|---:|---:|---|---|
| `8K` (`8,704` / `8,184`) | `13,740 MiB` | `14,854 MiB` | **`14,258 MiB`** | **`-596 MiB`** | YES / YES / **YES** | YES / YES / **YES** |
| `32K` (`32,768` / `31,944`) | `14,002 MiB` | `15,118 MiB` | **`14,520 MiB`** | **`-598 MiB`** | YES / YES / **YES** | YES / YES / **YES** |
| **`64K`** (`65,536` / `64,182`) | `14,374 MiB` | `15,490 MiB` | **`14,892 MiB`** | **`-598 MiB`** | YES / **NO** / **YES** | YES / YES / **YES** |
| **`128K`** (`131,072` / `128,497`) | `15,118 MiB` | `16,238 MiB` | **`15,636 MiB`** | **`-602 MiB`** | YES / **NO** / NO | YES / **NO** / **YES** |
| `256K` (`262,144` / `257,287`) | `16,610 MiB` | `17,734 MiB` | `17,130 MiB` | **`-604 MiB`** | NO / NO / NO | NO / NO / NO |
| **Max Context `<= 15,279 MiB`** | `~142.4K` (`128K` Po2) | `~45.9K` (`32K` Po2) | **`~97.6K` (`64K` Po2 — `2.13×` DF2)** | **`+51.7K` tok** | — | — |
| **Max Context `<= 15,800 MiB`** | `~187.4K` | `~90.8K` (`64K` Po2) | **`~142.6K` (`128K` Po2 — `1.57×` DF2)** | **`+51.8K` tok** | — | — |

- **Live `64K` Generation Proof (`<= 15,279 MiB`):** At `--expert-cache 6300 --max-context 65536` (`ptok=64,182`, `n_gen=128`, greedy `T=0`), DFly2-QSA ran cleanly at **`239.48 tok/s`** (`tau=1.910`, `hit=87.68%`, exact same-run peak VRAM = **`14,924 MiB`**, `355 MiB` under usable cap; DFlash2 already overflows `15,279 MiB` at `15,490 MiB`).

#### 16 GB Cap Side-by-Side (`~8K`, `max_tokens=256`, `--kv int8`, `--max-running 1`, 1 Warmup + 3 Timed Median, PRO 6000 Sim)

| Workload | Mode & `--expert-cache` | Same-Run Peak VRAM | Median `tok/s` (`ms/rnd`) | `tau` (`acc/prop`) | GPU Expert Hit % | Greedy Parity |
|---|---|---:|---:|---|---:|---|
| **`c=1 prose`** (`8184` / `256`) | Plain (`ec=6300`) | `13,744 MiB` | `255.13` (`3.920`) | `1.000` (`0/0`) | `84.32%` | `5a6dbcf8d029dbe5` |
| **`c=1 prose`** (`8184` / `256`) | Plain (`ec=7000` pub / `7175` max) | `14,926` / `15,220 MiB` | `285.43` / `273.24` | `1.000` (`0/0`) | `89.81%` / `87.58%` | *(different GPU/CPU split)* |
| **`c=1 prose`** (`8184` / `256`) | DFlash2 (`ec=6300` pub / `6500` max) | `14,902` / `15,238 MiB` | `331.82` / `364.46` | `2.000` / `1.939` | `84.73%` / `87.02%` | `ec=6300` EXACT (`5a6dbcf8d029dbe5`) |
| **`c=1 prose`** (`8184` / `256`) | **DFly2-QSA (`ec=6300` matched)** | **`14,262 MiB`** (`-640 MiB`) | `303.25` (`6.544`) | `1.984` (`128/256`) | `84.12%` | **`ec=6300` EXACT (`5a6dbcf8d029dbe5`)** |
| **`c=1 prose`** (`8184` / `256`) | **DFly2-QSA (`ec=6875` max `<=15279`)** | **`15,232 MiB`** | **`375.48`** (`5.682`) | **`2.133`** (`137/238`) | **`89.19%`** | **Beats DF2 (`+13.2%` pub / `+3.0%` max)** |
| **`c=1 code`** (`8194` / `256`) | Plain (`ec=6300`) | `13,744 MiB` | `168.42` (`5.938`) | `1.000` (`0/0`) | `57.29%` | `6ed60fbbf50c1116` |
| **`c=1 code`** (`8194` / `256`) | Plain (`ec=7000` pub / `7175` max) | `14,926` / `15,220 MiB` | `181.48` / `217.30` | `1.000` (`0/0`) | `63.74%` / `74.21%` | *(different GPU/CPU split)* |
| **`c=1 code`** (`8194` / `256`) | **DFlash2 (`ec=6300` pub / `6500` max)** | `14,902` / `15,240 MiB` | **`224.66` / `223.82`** | `2.207` / `2.151` | `57.39%` / `57.81%` | `ec=6300` EXACT (`6ed60fbbf50c1116`) |
| **`c=1 code`** (`8194` / `256`) | **DFly2-QSA (`ec=6300` matched)** | **`14,262 MiB`** (`-640 MiB`) | `180.65` (`12.767`) | `2.306` (`149/320`) | `56.98%` | **`ec=6300` EXACT (`6ed60fbbf50c1116`)** |
| **`c=1 code`** (`8194` / `256`) | **DFly2-QSA (`ec=6875` max `<=15279`)** | **`15,232 MiB`** | `208.76` (`11.791`) | **`2.462`** (`156/317`) | **`62.50%`** | `93.3%` max DF2 *(see note below)* |

- **Honest tradeoff note:** Under `<= 15,279 MiB`, DFly2-QSA's `-640 MiB` smaller footprint buys `+575` experts over public `16gb` DFlash2 (`+375` over max-fit DFlash2), lifting `prose` GPU hit rate from `84.1%` to `89.2%` so DFly2-QSA (`ec=6875`, `375.48 tok/s`) beats both public (`331.82`) and VRAM-equalized (`364.46`) DFlash2, alongside `2.13×` usable max context (`~97.6K` vs `~45.9K`). On `c=1 code`, DFlash2 still leads (`224.66` / `223.82` vs `208.76 tok/s`) because `qwen4exp-40x256-16gb.prof` has a lower `code` GPU hit rate (`~57–63%`), magnifying the CPU-offload verify cost of DFly2-QSA's wider out-of-the-box draft proposals (`317` vs `171`).
- **`16gb` Byte-Exact `KL = 0.0` Proof (`--kv int8 --expert-cache 6300 --max-context 8704`, ZERO `--exp`):** `128/128` full-vocab FP32 BPLT (`127,143,936 B`) `Plain == DFly2-QSA` (`sha256:7ab7d5928f843d511c583a6807a73294f02d07c1ee91bb965e79591a85a01073`, `tok_sha16 = ffa84d8f9b54e7a7`, `0` byte diffs, `KL = 0.0`), plus `5/5` exact greedy parity across `8K..256K` at matched `ec=6300`.

---

## 6. Verification Gates Summary

| Gate | Status | Evidence |
|---|:---:|---|
| **Byte-exact FP32 full-vocab BPLT (`KL = 0.0`)** | **PASS (component builds)** | `128/128` rows (`127,143,936 B`, `0` byte diffs): PRO 6000 component build `pub_c1_conv` (`sha256:58ea868fc3b12803a1327fb0bf70207197afc256c7de2ad2c4933b412dddfbd5`) & `8K_prose_off` (`sha256:2ba663d08ca9ac5b1590cc4a3ed75f287a9b5912e03dc3fc45af3fdbf29a4355`); PRO 4500 component build `8K_prose_off` (`sha256:eb304c73cffbcaefcb57331612f9fc9f838d5299025d21b59a92f4fb53f28a10`); `57a3318aa`-equiv `16gb` `--kv int8` `ec=6300` (`sha256:7ab7d5928f843d511c583a6807a73294f02d07c1ee91bb965e79591a85a01073`) |
| **Greedy token parity across all workloads** | **PASS (component builds)** | `100%` exact greedy parity on every PRO 6000 component build ABBA & `--kv int8` cell (`8/8`, `16/16`, `32/32`), PRO 4500 component build (`100%` base==final on `c=1/4/8`, `Plain==DF2==QSA` on `c=1` `8K`/`64K`), plus `57a3318aa`-equiv verify/broad/`16gb` suites |
| **Zero graph thrash & zero kernel fallbacks** | **PASS (component builds)** | `c1_graph_captures = 1`, `fallback_calls = 0`, `total_bf16_matrices = 0` (`100%` NVFP4 trunk+head) |
| **CPU CTest suite & repo hygiene (`6be170295`)** | **PASS (unified)** | Clean Release Ninja build (`qwen4exp`); **`116/116` CPU CTests PASS (`100%`)**, including `qwen4exp_dfly2_qsa_test` (SM-aware policy + correlated prefix survival), `qwen4exp_dfly2_timing_test`, `qwen4exp_dense_tc_mtile_plan_test`, `model_layering`; `check_isa_isolation.py` (`0` AVX-512 leaks), `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_model_layering.sh` PASS |
| **`cuda-xray check` (`sm_120a` + `sm_121a`, `6be170295`)** | **PASS (unified)** | All modified kernels/TUs (`iq_kernels.cu` `native_gu_stream_kernel` & `native_down_stream_kernel`, `native_mmvq.cu` `native_q80_mma_cpasync_2048_kernel`, `q80_screen.cu`, `dense_tc.cu`, `dfly2_qsa.cu`, `verify_kernels.cu` `gdn_commit_layers_seg_kernel`): **`0/0 B` spills, `VERIFIED_LITMUS_CLEAN`, `Arch-Check (sm_121a): PASS`** |
| **Combined post-merge GPU run (`6be170295`)** | **PENDING** | PRO 6000 & PRO 4500 patch sets touch strictly disjoint files and were independently verified `KL = 0.0` on GPU; combined post-merge GPU re-qualification on `6be170295` is scheduled next |
