<div align="center">
  <img src="assets/preview-banner.png" alt="Qwen4-35B-A3B NVFP4 on Basalt — Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai)" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4"><img src="https://img.shields.io/badge/Hugging_Face-Pack_B--Q6K-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Pack B-Q6K" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

*Verified lossless defaults (`T=0`, 8K, `c=1` DFlash2): PRO 6000 `618.8` prose (`7b4773dbe`, `600 W`, `+10.8%..+16.4%` PF); RTX 5090 `585.3` prose (`eee32b19b`, `450 W`); PRO 4000–5000 (`7b1c97c15`, stock, `+7.8% c=4 / +6.3% c=8` decode); 16 GB `155.2 / 124.2` (`33fbafcc4`, `180 W`); DGX Spark `105.6 / 123.3 / 100.1` decode (`2,200 MHz` `stock: false`) + `+2.0%..+3.7%` 8K PF (`98c56e3f8`, `stock: true`, `12/12` sep UP). All 5 pins enable `--suffix-draft 3` (`--suffix-draft 0` opt-out, `KL=0.0`, [receipt](receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md)), plus opt-in `--looped`/`--loopcd-mode wrap` ([Track B](receipts/blackwell-basalt-track-b-looped-qwen4-loopcd-20261213/README.md)), cancel-sync ([receipt](receipts/blackwell-basalt-prefill-cancel-sync-20261212/README.md)), and `--lora` (`OFF`).*

# Qwen4-35B-A3B NVFP4 on Basalt (`dfly2-qsa` Branch)

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / [@lasse_ai](https://x.com/lasse_ai))** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**

Run **Qwen4-35B-A3B NVFP4** locally on **NVIDIA Blackwell (`sm_120` / `sm_121`)** — from 16 GB (`RTX 5060 Ti`, `5070 Ti`, `5080`) and 24–48 GB (`RTX 5090`, `RTX PRO 4000/4500/5000`) to `RTX PRO 6000 96 GB` and `DGX Spark GB10` — now with pinned **[`aktor-lab/basalt`](https://github.com/aktor-lab/basalt/tree/dfly2-qsa)** (`dfly2-qsa` @ [`6be170295`](https://github.com/aktor-lab/basalt/commit/6be1702950d5f15266829e9bed8e71fb13ae7411)) supporting **DFly2-QSA** (`0 B` persistent drafter KV, zero-`--exp` adaptive `RegimePolicy`, lossless `KL = 0.0`) alongside bundled **DFlash2**.

Ships as a **single `.basalt` file** (**Pack B-Q6K**, `46.2 GB`, NVFP4 experts + `Q6_K` dense spine + bundled `dflash2-nvfp4`) with pinned, parity-verified [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) builds — no conversion or extra drafter download on 32 GB, 96 GB, or Spark. See [DFly2-QSA Speculative Decoding](#dfly2-qsa-speculative-decoding-0-b-persistent-drafter-kv-lossless-kl--00) and [Experimental Features](#experimental-features).

> [!IMPORTANT]
> **Hardware:** Requires **NVIDIA Blackwell (`sm_120` / `sm_121`) + CUDA 13.0+** (CMake 3.24+, Ninja, GCC 13+ / VS 2022, Python 3.10+). Pre-Blackwell GPUs are unsupported.

---

## DFly2-QSA Speculative Decoding (`0 B` Persistent Drafter KV, Lossless `KL = 0.0`)

> **Honest Positioning — When to Pick DFly2-QSA vs DFlash2:**
> - **Choose DFly2-QSA when you want:** **`0 B` persistent drafter KV cache** (**`-2,360 MiB`** peak VRAM at default `--max-running 64`, **`-872 MiB`** at `--max-running 16`, **`-799 MiB`** at 32 GB `c=8`, **`-640 MiB`** at 1-user `16gb` `--max-running 1`), **faster per-round latency (`ms/rnd`) on 8/8 `c=1` workloads (`-1.4%` to `-17.7%`)**, **high-concurrency `c=16` (`1,654.1 tok/s`, beating Plain & matched DFlash2 on the PRO 6000 component build)**, **long-context decode (`64K` `268.05 tok/s` beating DFlash2 on PRO 4500; `128K` `412.8–443.1 tok/s` with `0 B` draft KV)**, **`2.13×` usable max context on 16 GB cards (`~97.6K` vs `~45.9K` under `<= 15,279 MiB`)**, and zero-offload 32 GB Blackwell serving.
> - **Where DFlash2 still leads:** Short-context `c=1` `code`/`conv`/`structured` and batched `c=8` `tok/s` on higher drafter acceptance `tau`, `16gb` partial-offload `c=1 code`, plus `--kv int8` + opt-in kernel presets on the shipped `qwen4-nvfp4-pro6000` pin.
> - **Per-build provenance & coverage disclosure:** `6be170295` unifies two orthogonal `sm_120` optimization series (PRO 6000 & PRO 4500 component builds, zero overlapping files) on top of `57a3318aa`, verified on CPU (`116/116` CTests, `cuda-xray check` `0/0 B` spills / `sm_121a: PASS`). **Each GPU receipt below is labeled with the exact component build it was measured on — no combined post-merge GPU run on `6be170295` is claimed (post-merge GPU re-qualification is pending).** **No RTX 5090 DFly2-QSA receipts are published yet.** 16 GB cap receipts below were measured on RTX PRO 6000 under exact `16gb` recipe flags and the `<= 15,279 MiB` usable budget on the `57a3318aa`-equivalent base (not a physical RTX 5060 Ti 16 GB; see disclosure below).

### Pinned Public Artifacts (`dfly2-qsa`)

- **Engine:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt/tree/dfly2-qsa) branch `dfly2-qsa` @ [`6be170295`](https://github.com/aktor-lab/basalt/commit/6be1702950d5f15266829e9bed8e71fb13ae7411) (`6be1702950d5f15266829e9bed8e71fb13ae7411`, atop [`57a3318aa`](https://github.com/aktor-lab/basalt/commit/57a3318aa31e0411d625c2c44ac5b8064376707f) / `qwen4-nvfp4` @ [`7b1c97c15`](https://github.com/aktor-lab/basalt/commit/7b1c97c1553a9f1ed9c7a836c3d87b70ce544820))
- **DFly2-QSA Drafter (BF16 — required by Basalt's `--dfly2-qsa` loader):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B) (rev `2e61637d692b`, `drafter_best.safetensors`). Basalt packs 43/73 trunk+head matrices on the fly at load time into **`204.89 MiB`** NVFP4 resident weights (`0 B` persistent drafter KV).
- **DFly2-QSA Drafter (FP8, for FP8-capable engines):** [`aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8`](https://huggingface.co/aktor-lab/DFly2-QSA-Qwen4-35B-A3B-FP8) (rev `5050c00a080b`, `drafter_best.safetensors`; Basalt `6be170295` requires the BF16 checkpoint above).
- **Full Receipt:** **[`receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md`](receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md)**

### Zero-Flag Usage (`--dfly2-qsa`, Zero `--exp` Flags Required)

On-load NVFP4 trunk/head packing, Blackwell Tensor Core / `cp.async` split-K GQA, INT8 Tensor Core MMA & L2-aware Q8_0 2-bit draft LM head screening (`98,304` shortlist with exact Q8_0 rescoring), 32-row double-buffered NVFP4 grouped MoE streaming with late PDL launch, Q8_0 `cp.async` MMA (`ncols=1..8`), wide-SM `dense_tc` M-tile & batch-only L2-streaming GDN commit, and the SM-aware zero-sync `Concurrency × Context × Online tau_ema` adaptive policy (with deep-tail correlated prefix survival) are all enabled by default with `0 B` persistent drafter KV and byte-exact `KL = 0.0`:

```bash
git clone -b dfly2-qsa https://github.com/aktor-lab/basalt.git
cd basalt && git checkout 6be1702950d5f15266829e9bed8e71fb13ae7411
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a
ninja -C build basalt     # use -DCMAKE_CUDA_ARCHITECTURES=121a for DGX Spark GB10

hf download aktor-lab/DFly2-QSA-Qwen4-35B-A3B --revision 2e61637d692b --local-dir ./weights/dfly2-qsa-bf16

./build/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt \
  --serve --gpu 0 --kv fp16 --mmap-experts \
  --expert-profile ./data/profiles/qwen4exp-40x256.prof \
  --dfly2-qsa ./weights/dfly2-qsa-bf16/drafter_best.safetensors
```

### Verified Component-Build Receipts (Zero `--exp`, Byte-Exact `KL = 0.0`)

> **Provenance:** Each table below reports the exact component build measured on its target GPU prior to unifying both orthogonal `sm_120` patch sets into `6be170295`. Combined post-merge GPU verification on `6be170295` is pending.

#### RTX PRO 6000 96 GB — Component Build ABBA vs `57a3318aa`-Equivalent Base (Stock `600 W`, `--kv fp16`, Zero `--exp`)

Same-session palindromic ABBA (`A1 / B1 / B2 / A2`, `reps=3`, greedy `T=0`, **`128/128` byte-exact FP32 BPLT `KL = 0.0`**, `100%` greedy parity across every cell/slot, `c1_graph_captures = 1`):

| Workload (`--kv fp16`, ZERO `--exp`) | `57a3318aa`-Equiv Base | **PRO 6000 Component Build** | Delta vs Base | Notes |
|---|---:|---:|---:|---|
| **`8K_mixed_c16`** (`steady / wall`) | `1,541.34 / 1,448.28` | **`1,654.12 / 1,534.98`** | **`+7.32% / +5.99%`** | **Beats Plain (`1,591.6`) by `+62.5 tok/s` & matched DFlash2 (`1,629.8`) by `+24.3 tok/s`** (`16/16` exact) |
| **`pub_c8_off` geomean** (`steady`) | `1,305.20` | **`1,336.33`** | **`+2.39%`** | All 4 cells faster (`32/32` exact); `c8_conv` wall `+4.14%` (`1,187.7 -> 1,236.9`) |
| **`8K_mixed_c8`** (`steady / wall`) | `1,192.74 / 1,108.88` | **`1,218.82 / 1,130.22`** | **`+2.19% / +1.92%`** | `8/8` exact |
| **`math_nat_on` / `14K_code_ret_on`** (`c=1`) | `859.92` / `855.39` | **`876.71`** / **`868.38`** | **`+1.95%`** / **`+1.52%`** | Deep-tail correlated survival (`math_nat_on` `tau 4.923 -> 5.020`) |
| **`pub_c1_off`** (`prose / code / conv / struct`) | `454.3 / 469.6 / 418.4 / 404.8` | **`453.5 / 469.0 / 417.6 / 404.0`** | `-0.13%..-0.20%` (noise) | Identical `tau` on all 4; solo L2-cached GDN preserved |
| **`128K_prose_off`** (`c=1`) | `444.37` | **`443.13`** | `-0.28%` (noise) | `tau 2.246 == 2.246`, `1/1` exact |
| **`code_nat_on`** (`c=1`, flagged\*) | `628.92` | `608.87` | `-3.19%`\* | Discrete 2-token step-phase boundary shift (`acc 174 -> 172`, exact greedy parity) |

*Companion `--kv int8` PRO 6000 component build comparison & `57a3318aa`-equivalent full 14-cell / Think-ON baseline tables (including `-2,360 MiB` peak VRAM at `--max-running 64` and `-872 MiB` at `--max-running 16`) are in [`receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md`](receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md).*

#### RTX PRO 4500 32 GB — Component Build ABBA (Stock `200 W`, Zero `--exp`, Zero Offload)

Same-session palindromic ABBA (`A1 / B1 / B2 / A2`, `reps=3`, `10,240/10,240` experts 100% VRAM-resident, `0` offload, `0` evictions, **`128/128` byte-exact FP32 BPLT `KL = 0.0`**, `100%` token SHA parity):

| Workload (ZERO `--exp`, `0` offload) | Intermediate `sm_120` Base | **PRO 4500 Component Build** | Delta | Notes |
|---|---:|---:|---:|---|
| **`8K_mixed_c8`** (`steady / wall`) | `602.89 / 589.75` | **`629.03 / 613.25`** | **`+4.33% / +3.99%`** | `26,141 MiB` peak (**`-799 MiB`** vs DFlash2 `26,940 MiB`), `8/8` SHA parity |
| **`8K_mixed_c4`** (`steady / wall`) | `462.06 / 427.58` | **`475.86 / 439.20`** | **`+2.99% / +2.72%`** | `24,785 MiB` peak (**`-797 MiB`** vs DFlash2 `25,582 MiB`), `4/4` SHA parity |
| **`8K_prose_off`** (`c=1`) | `271.75` | **`279.75`** | **`+2.94%`** | `ms/rnd 9.03 -> 8.83`, `1.51×` Plain (`185.0`), `Plain == DF2 == QSA` |
| **`64K_prose_off`** (`c=1`) | `265.65` | **`268.05`** | **`+0.90%`** | **Beats same-build DFlash2 (`263.0`) by `+1.92%`** (`1.47×` Plain `181.9`), `Plain == DF2 == QSA` |

**Cross-GPU Context (full tables in [`receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md`](receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md)):**
- **DGX Spark GB10 128 GB UMA (`sm_121a`, pre-unification development build; zero-flag `6be170295` re-run pending):** `8K prose c=1` **`82.3 tok/s`** (`-0.18 ms/rnd` vs DFlash2), `128K prose c=1` **`86.0 tok/s`** (`+32.3%` vs Plain, `0 B` draft KV), `8K mixed c=8` **`270.7 tok/s`** (**`+11.0%`** over DFlash2), `c=16` **`310.7 tok/s`** (**`+1.9%`** over DFlash2, `16/16` exact greedy parity), `128/128` byte-exact `KL = 0.0`.

### 16 GB Blackwell Default (`--tier 16gb` -> DFly2-QSA `64K`, `--kv int8`, `--max-running 1`, Zero `--exp`)

`./tools/start.sh --tier 16gb` defaults to **DFly2-QSA at 64K context** (`--mode dfly2`, `--max-context 65536`, `--expert-cache 6300`, `--checkpoint-pool-mib 0`, `<= 14,924 MiB <= 15,279 MiB`), with **`--preset speed`** (`--max-context 8704`, `--expert-cache 6875`, `<= 15,232 MiB <= 15,279 MiB`) available for 8K peak throughput. `./scripts/install.sh --tier 16gb --download-weights` builds `aktor-lab/basalt` `dfly2-qsa` (`6be170295`) and downloads the required **BF16** drafter (`aktor-lab/DFly2-QSA-Qwen4-35B-A3B`, rev `2e61637d692b`), which Basalt packs on load into **`204.89 MiB`** NVFP4 + **`0 B`** persistent drafter KV. Opt-in fallbacks (`--mode mtp`, `--mode dflash2 --dflash2 <dir>`, `--mode plain`) remain available.

**Exact Qwen4-35B-A3B KV-Cache Formula & VRAM Delta Scaling:**
- **10 full-attention (QSA) layers** (`10 × 2 kv_heads × 256 head_dim × 2 (K+V)`): **`20,480 B/tok`** (`20.00 KiB/tok`) at `--kv fp16`; **`10,560 B/tok`** raw (`10.3125 KiB/tok`) / **`~11.81 KiB/tok`** live Basalt `--kv int8` (incl. QSA indexer/RoPE). **`30` GDN linear layers:** **`0 B/tok`**, **`62.8125 MiB/slot`** O(1) fixed state.
- **DFly2-QSA peak VRAM savings vs matched DFlash2:** **`-2,360 MiB`** at default `--max-running 64` · **`-872 MiB`** at `--max-running 16` · **`-640 MiB`** (`-592 MiB` loaded) at 1-user `16gb` `--max-running 1`.

**16 GB Launcher Commands (`<= 15,279 MiB` usable = `16,303 MiB` physical − `1,024 MiB` reserve):**

```bash
# Default 16 GB launcher: DFly2-QSA 64K long context (ec=6300, --checkpoint-pool-mib 0, <= 14,924 MiB; 2.13x DFlash2 usable max context ~97.6K vs ~45.9K)
./tools/start.sh --tier 16gb --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt

# Optional 8K peak-throughput preset (ec=6875, <= 15,232 MiB <= 15,279 MiB; +575 more VRAM experts than public 16gb DFlash2 6,300)
./tools/start.sh --tier 16gb --preset speed --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt

# Opt-in fallback modes on 16 GB (all preserved):
./tools/start.sh --tier 16gb --mode mtp --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
./tools/start.sh --tier 16gb --mode dflash2 --dflash2 ./weights/RadixArk--Qwen4-35B-A3B-Dflash2 --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
./tools/start.sh --tier 16gb --mode plain --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
```

*(Raw `basalt` flags for both `64K` `ec=6300` and `8K` `ec=6875` presets are also documented in [`receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md`](receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md#53-16-gb-blackwell-preset--cap-receipts---kv-int8---max-running-1-zero---exp).)*

> **16 GB Cap Hardware Disclosure:** The side-by-side 16 GB cap measurements below were run on **RTX PRO 6000 Blackwell (`sm_120a`, stock `600 W`)** on the `57a3318aa`-equivalent base build under the exact `16gb` recipe flags and **`<= 15,279 MiB`** usable budget (**not** a physical RTX 5060 Ti 16 GB). Peak VRAM (MiB), max context depth, expert cache residency, greedy parity, and `KL = 0.0` are exact for 16 GB `sm_120` cards, while real RTX 5060 Ti 16 GB `tok/s` scales by card bandwidth/SMs (`448` vs `1,792 GB/s`, `36` vs `188` SMs).

| Mode (`16gb` recipe, `--kv int8`, `--max-running 1`) | Peak VRAM (`MiB`) | `c=1 prose` (`tok/s`) | `c=1 code` (`tok/s`) | Max Context `<= 15,279 MiB` | Highlight / Honest Tradeoff |
|---|---:|---:|---:|---:|---|
| Plain (`--spec 0`, `ec=6300` / `7000`) | `13,744` / `14,926` | `255.1` / `285.4` | `168.4` / `181.5` | `~142.4K` (`128K` Po2) | Reference baseline (`ec=7175`: `273.2` / `217.3` @ `15,220 MiB`) |
| DFlash2 (`ec=6300` public / `ec=6500` max) | `14,902` / `15,240` | `331.8` / `364.5` | **`224.7` / `223.8`** | `~45.9K` (`32K` Po2) | **Leads `c=1 code`**; `64K` overflows usable cap (`15,490 MiB`) |
| **DFly2-QSA (`ec=6300` matched)** | **`14,262`** (`-640 MiB`) | `303.3` | `180.7` | **`~97.6K` (`64K` Po2)** | **`2.13×`** max context; live `64K` **`239.5 tok/s @ 14,924 MiB`**; `128/128` `KL = 0.0` |
| **DFly2-QSA (`ec=6875` max `<=15,279`)** | **`15,232`** | **`375.5`** | `208.8` | `8K` peak (`32K` @ `ec=6725`) | **`+575` experts** vs pub DF2; **beats DF2 on `prose` (`+13.2%` / `+3.0%`)**; trails DF2 on `code` |

---

## Quick Start (DFlash2 Presets)

### Option 1 — 3-Command Install & Run

```bash
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git && cd Qwen4-Basalt-NVFP4
./scripts/install.sh --download-weights     # builds pinned engine, creates basalt/.venv, downloads & verifies Pack B-Q6K (~46 GB)
./tools/start.sh --tier <tier> --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
```

`install.sh` detects your GPU, checks free disk (`>= 48 GB`), reuses any local `.basalt` pack, and prints the `tools/start.sh` command (`http://127.0.0.1:8080/v1`). Re-running is safe.

**Opt-in experimental flags (default OFF):** see [Experimental Features](#experimental-features) & [`docs/EXPERIMENTAL_FEATURES.md`](docs/EXPERIMENTAL_FEATURES.md).

### Option 2 — Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Set up and run Qwen4-35B-A3B NVFP4 on Basalt locally using https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.
Follow AGENTS.md and ENGINE_PIN.json strictly: check GPU compute_cap (>=12.0), CUDA (>=13.0), and disk (>=48 GB) first;
never modify drivers/CUDA or run sudo without asking; run ./scripts/install.sh --download-weights (reusing any local pack);
start the server with ./tools/start.sh for the detected tier; smoke test /v1/models and /v1/chat/completions;
then run aktor-verify against the live server and report the receipt.png path and verified numbers.
```

*(Need manual step-by-step build commands, safetensors conversion, opt-in `--kv`/`--exp` flags, or per-card launch flags? See **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)**.)*

---

## Experimental Features

All modes are **opt-in / OFF by default** (`KL = 0.0` base). Full guide, flags, caveats, SHA-256 pins & credits: **[`docs/EXPERIMENTAL_FEATURES.md`](docs/EXPERIMENTAL_FEATURES.md)**.

| Feature / Flag | Default | Effect | Enable vs keep OFF |
|---|---|---|---|
| **Looped Qwen4-35B** (`--looped`, `T=2`, `omega=0.0`) | `OFF` | Layers `12..27` x2 (`40->56`); AIME26 `90%` (`-18%` tok), `~0.75x` tok/s | Math/coding; **OFF** w/ `--lora omp`, Cortheon, `omega!=0` |
| **LoopCD** (`--loopcd-mode wrap`) | `OFF` | Emits `</think>` on verbatim loops (`-7k..-18k` tok, `0` false wraps) | Long reasoning/agents; **OFF** for raw base runs |
| **Harness LoRA** (`--lora omp\|hermes`) | `OFF` | Load merge (`0%` decode); `omp` `+16.67pp`/`2.02x` in OMP | `omp` coding, `hermes` Hermes; **OFF** math/ILP/`--looped` |
| **Cortheon v2.11.0** ([repo](https://github.com/Maxrio9/loopcd-cortheon)) | `OFF` | External coding proxy (`60/71`, `84.5%`), auto `direct` fallback | `c4>=400` coding (`T=1`, no LoRA); **OFF** `<400` |
| **GB10/PLE** (`--kv nvfp4`, `--exp`, `--ple-io`) | `int8`/`OFF`/`auto` | GB10 `nvfp4` `c=1`, `prefill_p2`, `fp16/fp8` GDN `c>=8/64`; `ple-io ram` | Workload opt-in; **OFF** for strict parity |

---

## Supported Hardware & Verified Per-Workload Speeds

All flagship numbers are **lossless greedy (`T=0`), cold 8K prompts, `c=1` DFlash2** (per-workload `prose / code / conv`, never composite headlines), verified with bit-exact token-ID parity against `--spec 0`:

| Hardware Tier | Supported GPUs | `--tier` | Active Pin (`aktor-lab/basalt`) | `c=1` Decode (`prose / code / conv`) | Highlight | Receipt |
|---|---|---|---|---|---|---|
| **96 GB Workstation** (`sm_120`) | RTX PRO 6000 Blackwell | `96gb` | `7b4773dbe` (`qwen4-nvfp4-pro6000`) | **`618.8 / 465.2 / 455.3`** | `KL=0.0` · `8K` prefill `+10.8%..+16.4%` · `c=64` `+6.1%..+7.2%` | [P1](receipts/rtxpro6000-basalt-prefill-p1-789312cb4-20261211/README.md) · [RC5](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md) |
| **32 GB Flagship** (`sm_120`) | RTX 5090 32 GB | `32gb-5090` | `eee32b19b` (`qwen4-nvfp4-rtx5090`) | **`585.3 / 505.5 / 493.6`** | `896/896` + `12/12` exact · `c=8` `159.8` / stream | [B-Q6K](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md) |
| **24–48 GB Workstation** (`sm_120`) | RTX PRO 4000 / 4500 / 5000 | `32gb-pro4500` | `7b1c97c15` (`qwen4-nvfp4`) | **`358.3`** (RC1 `8k-c1`) | `+7.8% c=4 / +6.3% c=8` decode · `8K` PF `+2.7%..+2.8%` · `KL=0.0` | [RC](receipts/sm120-pro4500-basalt-rc-train-7b1c97c15-20261213/README.md) · [Suffix](receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md) |
| **16 GB Consumer** (`sm_120`) | RTX 5060 Ti / 5070 Ti / 5080 | `16gb` | `6be170295` (`dfly2-qsa`, default `64K` DFly2-QSA) | **`155.2 / 124.2 / —`** (legacy DF2 gen) | Default `64K` `ec=6300` (`<=14,924 MiB`) · `--preset speed` `8K` `ec=6875` (`<=15,232 MiB`) · `KL=0.0` | [DFly2 16 GB](receipts/blackwell-nvfp4-dfly2-qsa-20261218/README.md) · [Legacy 16 GB](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md) |
| **Unified Arm64** (`sm_121`) | DGX Spark GB10 121 GiB | `spark` | `98c56e3f8` (`qwen4-nvfp4-gb10`) | **`105.6 / 123.3 / 100.1`** (8K ABBA) | `8K` PF `+2.0%..+3.7%` (`12/12` UP) · `c=8` `+1.3%..+2.8%` · `KL=0.0` | [PF](receipts/gb10-basalt-gdn-prefill-pipe-98c56e3f8-20261213/README.md) · [RC](receipts/gb10-basalt-sm121-rc-train-2564611b5f-20261212/README.md) |
| **Multi-GPU** (`sm_120`) | 2+ Blackwell GPUs | `-- --gpu 0,1 --gpu-mode peer` | `qwen4-nvfp4` | Peer expert tiering | Full multi-GPU residency | — |

**Clocks & power disclosure:** PRO 6000 (`stock 600 W`), PRO 4500, and 16 GB (`stock 180 W`) ran without caps; RTX 5090 used **`450 W`** (`600 W` default); DGX Spark decode receipts used a **`2,200 MHz` cap** (`stock: false`), while `98c56e3f8` prefill ran uncapped (`stock: true`, `2,418–2,424 MHz`).

### What Matters at a Glance
- **Quality (Pack B-Q6K vs BF16):** Pooled KL divergence **`0.0686`** (`93.51%` top-1 across `34,884` rows) vs `0.0879` on `85d2c8607e`.
- **Bit-exact defaults:** `dflash2-nvfp4` and kernel opts ship on by default only after bit-exact greedy parity gates. Opt-in modes (`--looped`, `--loopcd-mode`, `--lora`, Spark `--kv nvfp4`/`prefill_p2=1`/`fp16_scaled`/`fp8_scaled`) are OFF by default.
- **Full data & caveats:** Per-workload tables, slower-cell disclosures, SHA-256s, `--lora`/Track B gates, and pin logs live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

---

## Verify Locally (`aktor-verify`)

Check the running engine against your card’s branch in the table first. For example, on a 16 GB card run `python tools/check_engine.py dfly2-qsa` (or `qwen4-nvfp4-opt-candidates` for the legacy 16 GB pin) after the model loads. See [Windows build and short-read diagnostics](docs/MANUAL_INSTALL.md#check-the-running-engine-on-windows).

While the server is running, verify your own machine offline in ~1–2 minutes (`receipt.json` SHA-256 sealed + `receipt.png` card; nothing is uploaded):

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8080/v1 --recipe ./aktor.json \
  --weights ./weights/Qwen4-35B-A3B-NVFP4.basalt \
  --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
```

---

## License & Credits

- **License:** Recipes, configs, scripts, and receipts in this repository are licensed under **[Apache-2.0](LICENSE)**.
- **Weight & component notices:** Pack B-Q6K combines Apache-2.0 NVFP4 experts (`Enntity/Qwen4-35B-A3B-NVFP4`) and Apache-2.0 `Q6_K` dense spine (`Qwen/Qwen4-35B-A3B`) with the bundled `RadixArk/Qwen4-35B-A3B-Dflash2` drafter (publisher omits a licence tag — see **[`NOTICE`](NOTICE)**).
- **Equal co-authors & upstream credits:** Built by equal co-authors **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** and **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)), building directly on [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab).

---

## For Coding Agents & Automation

- **Machine-readable pins & contracts:** **[`ENGINE_PIN.json`](ENGINE_PIN.json)** (branches, 40-char commits, pack SHA-256s, verified receipts) · **[`aktor.json`](aktor.json)** (`aktor-verify` manifest) · **[`AGENTS.md`](AGENTS.md)** (agent checklist).
- **Preflight gates:** Verify `compute_cap >= 12.0`, `nvcc >= 13.0`, free disk `>= 48 GB` (`>= 90 GB` for safetensors conversion), and `>= 24 GB` host RAM on `16gb`. Stop and report if any gate fails.
- **Verification contract:** Run `aktor-verify` after `/v1/models` responds. Exit `0` = pass (report `receipt.png`); exit `2` (sanity fail) or `3` (below range) = fail loudly; exit `1` = tool error. Never edit `receipt.json`. Pass `--answer-room 0` (or `tools/start.sh --bench`) for HTTP benchmarks.
- **Deep references:**
  - **[`BENCHMARKS.md`](BENCHMARKS.md)** — full per-workload tables, SHA-256 checksums, caveats & historical pins
  - **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** — full agent prompt, manual build, `--lora`, opt-in flags & per-card recipes
  - **[`docs/EXPERIMENTAL_FEATURES.md`](docs/EXPERIMENTAL_FEATURES.md)** — opt-in experimental flags, caveats & credits
  - **[`receipts/`](receipts/)** — raw verification artifacts & NVML telemetry
