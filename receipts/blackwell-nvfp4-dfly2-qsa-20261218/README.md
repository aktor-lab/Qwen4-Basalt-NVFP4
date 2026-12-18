# Basalt `dfly2-qsa` (`57a3318aa`) — DFly2-QSA Speculative Decoding on NVIDIA Blackwell (`KL = 0.0`)

- **Equal Co-Authors:** **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** under **[@AktorLab](https://x.com/AktorLab)**
- **Date:** 2026-12-18
- **Public Engine Pin:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt/tree/dfly2-qsa) branch `dfly2-qsa` @ [`57a3318aa`](https://github.com/aktor-lab/basalt/commit/57a3318aa31e0411d625c2c44ac5b8064376707f) (`57a3318aa31e0411d625c2c44ac5b8064376707f`, atop `qwen4-nvfp4` [`7b1c97c15`](https://github.com/aktor-lab/basalt/commit/7b1c97c1553a9f1ed9c7a836c3d87b70ce544820))
- **Runtime Equivalence Disclosure:** Public `dfly2-qsa` commit `57a3318aa` has 100% functionally identical C++ and CUDA runtime/kernel code to the measured RTX PRO 6000 and RTX PRO 4500 verification build (only comment scrubs and optional env-var test fixture path lookups were applied for public release; `116/116` CPU CTests pass with `0` failures).
- **Pinned Public Hugging Face Artifacts:**
  - **DFly2-QSA Drafter (BF16, measured in all receipts below):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B) (revision `2e61637d692b`, `drafter_best.safetensors`, `sha256:a8f29cccc60aca794bcf5d8621ca3df3c54459aee6c7a8c9e52cde6c512d686a`)
  - **DFly2-QSA Drafter (FP8):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8) (revision `5050c00a080b`, `drafter_best.safetensors`, `sha256:4c1294531b69ab692e842804be0970848745f185492963ede42468f9eef9a7ad`)
  - **Target Model Pack (verified receipts):** `Qwen4-35B-A3B-NVFP4.basalt` (`46.18 GB`, [`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) rev `85d2c8607e`, `sha256:40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`; compatible with default Pack B-Q6K [`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4) rev `9425d7907248`)
- **Verdict:** **PASS (`KL = 0.0`)** — `128/128` byte-exact FP32 full-vocab BPLT target logits on both `pub_c1_conv` and `8K_prose_off`, `64/64` exact greedy slot parity across the verify suite + `14/14` across the broad multi-domain suite, `c1_graph_captures = 1`, `0` kernel fallbacks, `0/0 B` register spills on `sm_120a`/`sm_121a`.

> **Honest Positioning & Caveats:**
> - **Choose DFly2-QSA when you need:** **`0 B` persistent drafter KV cache** (`-2,360 MiB` peak VRAM at `c=1` and `-872 MiB` at `c=16` vs matched DFlash2), **faster per-round latency (`ms/rnd`) than DFlash2 on 8/8 `c=1` workloads (`-1.4%` to `-17.7%`)**, **long-context 128K decode (`412.8` vs `403.5 tok/s` beating DFlash2 with `0 B` draft KV)**, and zero-offload 32 GB serving.
> - **Where DFlash2 still leads:** Short-context `c=1` (`code`, `conv`, `structured`) and batched `c=8`/`c=16` `tok/s` due to higher drafter acceptance `tau`, as well as `--kv int8` + opt-in kernel presets on the shipped `qwen4-nvfp4-pro6000` pin.
> - **Coverage disclosure:** **No RTX 5090 DFly2-QSA receipts are published yet.** Primary zero-`--exp` receipts below are measured on stock RTX PRO 6000 (`600 W`) and stock RTX PRO 4500 (`200 W`, zero offload) on the exact `57a3318aa`-equivalent build; DGX Spark GB10 (`sm_121a`) context is clearly labeled from the pre-unification `sm_121a` development build whose kernels are unified in `57a3318aa`.

---

## 1. Architecture & Out-of-the-Box Zero-`--exp` Defaults (`57a3318aa`)

DFly2-QSA (**Query-Sparse Attention** speculative drafter) reuses sparse upper-layer QSA context indices directly from the target model instead of maintaining a persistent per-stream drafter KV cache (**`persistent_drafter_kv = 0 B`**).

Invoking `basalt --dfly2-qsa <drafter_best.safetensors>` with **ZERO `--exp` flags** enables the full verified Blackwell fast path and zero-thrash regime-gated adaptive policy (every knob remains overridable via `--exp`):

| Control | Out-of-the-Box Default (`57a3318aa`) | Explicit Override |
|---|---|---|
| `dfly2_nvfp4_trunk` / `dfly2_nvfp4_head` | **`1`** (on-load `NVFP4_PLANES`, 43/73 mats, `204.8 MiB`) | `--exp dfly2_nvfp4_trunk=0,dfly2_nvfp4_head=0` |
| `dfly2_trunk_attn_opt` / `dfly2_head_attn_opt` | **`1`** (Blackwell TC `m16n8k16` / `cp.async` split-K GQA) | `--exp dfly2_trunk_attn_opt=0,dfly2_head_attn_opt=0` |
| `dfly2_q80_screen` + `dfly2_screen_pdl` | **`1` / `1`** (L2-aware Q8_0 2-bit screen + exact Q8_0 rescore; target `lm_head` untouched) | `--exp dfly2_q80_screen=0` or `dfly2_nvfp4_lm_head=1` |
| `dfly2_lm_rows` | **`98304`** (`0.000` vocab-cutoff token loss vs `248,320`) | `--exp dfly2_lm_rows=0` (full) or `65536` |
| `dfly2_max_t` | **`40`** (`batch > 8`), **`64`** (`batch <= 8`) | `--exp dfly2_max_t=N` |
| `native_q80_unmasked_mma` | **`0`** (strictly preserved for 0-ULP `KL = 0.0`) | `--exp native_q80_unmasked_mma=1` |
| `dfly2_adaptive` | **`1`** (Concurrency × Context × online saturation-aware `tau_ema`, passed via 36 B device `DraftMetaBuf`; `c1_graph_captures = 1`, zero host sync) | `--exp dfly2_adaptive=0` or explicit `dfly2_cum_clip` / `dfly2_max_drafts` / `--dfly2-conf-clip` |

---

## 2. Build & Zero-Flag Usage

```bash
# 1. Clone and build pinned Basalt dfly2-qsa (CUDA 13.0+, CMake 3.24+, Ninja)
git clone -b dfly2-qsa https://github.com/aktor-lab/basalt.git
cd basalt && git checkout 57a3318aa31e0411d625c2c44ac5b8064376707f
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a    # 121a for DGX Spark GB10
ninja -C build basalt

# 2. Download public DFly2-QSA drafter weights (BF16 measured below; FP8 also available)
hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B --revision 2e61637d692b --local-dir ./weights/dfly2-qsa-bf16
# Optional FP8 drafter:
# hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8 --revision 5050c00a080b --local-dir ./weights/dfly2-qsa-fp8

# 3. Serve with ZERO --exp flags (0 B persistent drafter KV, lossless KL = 0.0)
./build/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt \
  --serve --gpu 0 --kv fp16 --prompt-cache 0 --mmap-experts \
  --expert-cache 10240 --adapt-swaps 0 \
  --expert-profile ./data/profiles/qwen4exp-40x256.prof \
  --dfly2-qsa ./weights/dfly2-qsa-bf16/drafter_best.safetensors
```

---

## 3. Hardware, Clock & Power Disclosures

| GPU | Architecture | SMs / L2 / Memory | Power / Clock Disclosure | Build Scope |
|---|---|---|---|---|
| **RTX PRO 6000 Blackwell 96 GB** | `sm_120a` | 188 SMs · 128 MiB L2 · 96 GB GDDR7 | **Stock `600.00 W / 3,090 MHz`** (`stock: true`) | Exact `57a3318aa`-equivalent build, ZERO `--exp`, `--kv fp16` (Section 4) |
| **RTX PRO 4500 Blackwell 32 GB** | `sm_120` | 82 SMs · 64 MiB L2 · 32 GB GDDR7 | **Stock `200.00 W / 3,090 MHz`** (`stock: true`) | Exact `57a3318aa`-equivalent build, ZERO `--exp`, zero offload (Section 5.1) |
| **DGX Spark GB10 128 GB UMA** | `sm_121a` | 48 SMs · 24 MiB L2 · 128 GB LPDDR5X | Grace Cluster-1 X925 pinned (`taskset -c 15-19`), `--kv fp16` | Pre-unification `sm_121a` dev build context; zero-flag `57a3318aa` re-run pending (Section 5.2) |
| **RTX 5090 32 GB** | `sm_120` | — | — | **No DFly2-QSA receipts published yet** |

---

## 4. Primary Receipts — RTX PRO 6000 96 GB (Stock `600 W`, `--kv fp16`, ZERO `--exp`, Same-Build Matched)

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
| **`c=1` (`ctx=16384`)** | Plain (`--spec 0`) | `20,888` | `20,886` | `-2,702` | `27–57` (`46`) | `490.8` / `419.5` | `2,872` / `2,842` |
| **`c=1` (`ctx=16384`)** | Matched DFlash2 | `23,590` | `23,546` | ref | `44–63` (`57`) | `501.7` / `439.2` | `2,865` / `2,790` |
| **`c=1` (`ctx=16384`)** | **DFly2-QSA (`0 B` draft KV)** | **`21,230`** | **`21,228`** | **`-2,360 MiB`** | `49–66` (`61`) | `505.2` / `442.9` | `2,865` / `2,790` |
| **`batch` (`max-run=16, ctx=10240`)** | Plain (`--spec 0`) | `24,976` | `21,908` | `-1,644` | `53–75` (`69`) | `582.7` / `438.9` | `2,857` / `2,752` |
| **`batch` (`max-run=16, ctx=10240`)** | Matched DFlash2 | `26,620` | `23,542` | ref | `60–76` (`72`) | `604.1` / `439.0` | `2,842` / `2,745` |
| **`batch` (`max-run=16, ctx=10240`)** | **DFly2-QSA (`0 B` draft KV)** | **`25,748`** | **`22,680`** | **`-872 MiB`** | `60–77` (`73`) | `604.2` / `445.1` | `2,842` / `2,745` |

---

## 5. Cross-GPU Receipts & Context

### 5.1 RTX PRO 4500 32 GB (`sm_120`, 82 SMs, Stock `200 W`, Exact `57a3318aa`-Equivalent Build, ZERO `--exp`, Zero Offload)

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

> **Provenance note:** Measured on the pre-unification `sm_121a` development build using explicit fast-path `--exp` flags (`taskset -c 15-19`, `--kv fp16`, timers OFF, `1` warm + `3` timed median, `128/128` byte-exact `KL = 0.0`). All `sm_121a` kernels (`native_q80_mma_v8_2048_kernel`, TC `m16n8k16` split-K GQA, batched Q8_0 2-bit screen) are unified in `57a3318aa`; dedicated zero-flag `57a3318aa` re-qualification on GB10 is pending.

| Workload | Plain (`--spec 0`) | Matched DFlash2 | DFly2-QSA (`sm_121a` dev build) | DFly2 vs Plain / DFlash2 |
|---|---:|---:|---:|---|
| `8K_prose` (`c=1`, `n_gen=128`) | `68.70` | `102.10` (`24.12 ms/rnd`) | **`82.30`** (`23.94 ms/rnd`, `scr_64k_k5` / `fp4_64k_k4`) | `+19.8%` Plain · `80.6%` DF2 (`-0.18 ms/rnd`) |
| `8K_code` (`c=1`, `n_gen=128`) | `68.00` | `85.60` (`24.93 ms/rnd`) | **`75.80`** (`22.82 ms/rnd`, `scr_64k_k5`) | `+11.5%` Plain · `88.6%` DF2 (`-2.11 ms/rnd`) |
| `128K_prose` (`c=1`, `0 B` draft KV) | `65.00` | `105.10` (`25.38 ms/rnd`) | **`86.00`** (`24.82 ms/rnd`, `fp4_64k_k4`) | **`+32.3%`** Plain · `81.8%` DF2 (`-0.56 ms/rnd`) |
| `8K_mixed_c4` (`steady / wall`) | `157.72 / 157.41` | `207.96 / 202.67` | **`194.16 / 184.45`** (`scr_98k_k5`) | `+23.1%` steady vs Plain · `93.4%` DF2 |
| `8K_mixed_c8` (`steady / wall`) | `241.93 / 242.43` | `243.80 / 244.78`\* | **`270.68 / 261.64`** (`scr_98k_k5`) | **`+11.9%`** Plain · **`+11.0%` WIN** vs DF2 |
| `8K_mixed_c16` (`steady / wall`) | `303.80 / 305.04` | `304.87 / 305.95`\* | **`310.67 / 302.18`** (`scr_98k_k5`, `16/16` exact) | **`+2.3%`** Plain · **`+1.9%` WIN** vs DF2 |

*\*On `sm_121a`, DFlash2 throttles to plain decode at `c>=8` (`df2_busy_slots = 8`), whereas DFly2-QSA actively drafts all 8/16 streams with `0 B` drafter KV.*

---

## 6. Verification Gates Summary

| Gate | Status | Evidence |
|---|:---:|---|
| **Byte-exact FP32 full-vocab BPLT (`KL = 0.0`)** | **PASS** | `128/128` rows (`127,143,936 B`, `0` byte diffs): PRO 6000 `pub_c1_conv` (`sha256:58ea868fc3b12803a1327fb0bf70207197afc256c7de2ad2c4933b412dddfbd5`) & `8K_prose_off` (`sha256:2ba663d08ca9ac5b1590cc4a3ed75f287a9b5912e03dc3fc45af3fdbf29a4355`); PRO 4500 `8K_prose_off` (`sha256:eb304c73cffbcaefcb57331612f9fc9f838d5299025d21b59a92f4fb53f28a10`) |
| **Greedy token parity across all workloads** | **PASS** | `14/14` verify cells (`64/64` total slots) + `14/14` broad multi-domain cells exact across Plain == DFlash2 == DFly2-QSA |
| **Zero graph thrash & zero kernel fallbacks** | **PASS** | `c1_graph_captures = 1` across 32 `c=1` runs, `fallback_calls = 0`, `total_bf16_matrices = 0` (`100%` NVFP4 trunk+head) |
| **CPU CTest suite (`57a3318aa`)** | **PASS** | `116/116` CPU CTests PASS (`100%`), including `qwen4exp_dfly2_qsa_test`, `qwen4exp_dfly2_timing_test`, `qwen4exp_dense_tc_mtile_plan_test`, `model_layering` |
| **GPU parity suites & kernel static gates** | **PASS** | `qwen4exp_dfly2_qsa_parity` & `qwen4exp_dfly2_qsa_nvfp4_parity` PASS; `0/0 B` register spills on `sm_120a`/`sm_121a`; `sm_121a` portability clean |
