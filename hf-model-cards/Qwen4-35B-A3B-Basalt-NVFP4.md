---
license: other
base_model: Qwen/Qwen4-35B-A3B
pipeline_tag: text-generation
tags:
  - qwen4
  - nvfp4
  - basalt
  - dflash2
  - moe
  - quantized
---

# Qwen4-35B-A3B-Basalt-NVFP4 (Pack B-Q6K)

**[Recipes, launcher & receipts: aktor-lab/Qwen4-Basalt-NVFP4](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)** · **[All models: huggingface.co/aktor-lab](https://huggingface.co/aktor-lab)**

By **Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))**, equal co-authors. Recipes, receipts, and this model card are Apache-2.0; see [Component licences](#component-licences) for the bundled drafter weights.

Single-file **Basalt** `.basalt` pack (`Qwen4-35B-A3B-NVFP4.basalt`, **Pack B-Q6K**) for NVIDIA Blackwell GPUs (`sm_120` and `sm_121`). It combines GPTQ NVFP4 routed experts from [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) with a `Q6_K` dense spine converted from the official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) BF16 checkpoint, and bundles the [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) speculative drafter as the `dflash2-nvfp4` pack section so no conversion step or separate drafter download is needed.

## Artifact Details

| Field | Value |
|---|---|
| File | `Qwen4-35B-A3B-NVFP4.basalt` |
| Size | `46,176,596,756` bytes (`46.2 GB` / `43.0 GiB`) |
| SHA-256 | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Routed experts source | [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) @ `1b897f6298f069b4c738eed6fb00499cdb82ea90` (Apache-2.0, lossless type-40 NVFP4) |
| Dense spine source | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) BF16 (`--dense-from` converted to `Q6_K`, Apache-2.0) |
| Bundled drafter | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`dflash2-nvfp4` pack section; publisher states no licence — see below) |
| Target hardware | NVIDIA Blackwell `sm_120` (RTX 5060 Ti 16 GB, RTX 5070 Ti, RTX 5080, RTX 5090, RTX PRO 4000/4500/5000/6000) & `sm_121` (DGX Spark GB10 121 GiB) |

### Verify Download

```bash
hf download aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4 Qwen4-35B-A3B-NVFP4.basalt --local-dir ./models
echo "abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48  ./models/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c -
```

## Quick Start

Use the pinned engine installer and per-card launcher in **[`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)**:

```bash
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git && cd Qwen4-Basalt-NVFP4
./scripts/install.sh --download-weights
./tools/start.sh --tier <tier> --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
```

Supported tiers: `16gb`, `32gb-5090`, `32gb-pro4500`, `96gb`, `spark`. On `32gb-*`, `96gb`, and `spark`, the bundled `dflash2-nvfp4` drafter is used automatically without a separate `--dflash2` download. On `16gb` (`ea100a1e`), the default MTP recipe needs no drafter; `--mode dflash2` requires an external `--dflash2` directory.

## Accuracy vs BF16

- **Pooled KL divergence vs BF16** (`34,884` rows across `96` conversations, RC2 `9bb44325`, `fp16` KV, `--spec 0`, `max_context 1024`):
  - **Pack B-Q6K:** **0.0686** KLD, **93.51%** top-1 agreement
  - **Baseline `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e`:** **0.0879** KLD, **92.66%** top-1 agreement
- **Scope note:** pooled KL only — no per-workload KL breakdown was computed.

## Verified Per-Card Results & Caveats

We report per-workload (`prose` / `code` / `conv` / `structured`) results and disclose all slower cells rather than headlining composite averages. Full receipts live in [`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4).

### RTX PRO 6000 Blackwell 96 GB (`sm_120`)

Compared against `85d2c8607e` on RC3 `96d5198d` (note: the `qwen4-nvfp4-pro6000` release pin remains on `d3ddafb4`), stock `600 W` clocks, `speed_receipt.py --profile qualify` (cold ABBA, 8K prompts, 400 tokens, 3 reps):

- **Correctness & stability:** exact greedy parity **896/896 `div=0`** across all modes (`G0` determinism + `G2` `spec 8` / `df2rel` / `df2nvfp4` / auto-default vs `spec 0`), coding **12/12**, long-context retrieval (`16K` / `64K` / `130K`) **18/18** needles, `c=8` 32K 600 s soak **PASS** (`363` ok / `0` err, `1,089/1,089` needles, `0` loops, drift `+0.51%`), plain (`--spec 0`) decode **PASS** (all 12 cells within `±1.6%`, pack-neutral).
- **Bundled DF2 gains:** `prose c=1` **+12.46%** stream (`610.53` vs `542.88` tok/s), `prose c=4` **+2.10%** stream, `code c=1` **+5.94%** stream / **+3.55%** E2E, `conv c=1` **+3.05%** E2E.
- **Slower DF2 cells disclosed:** `structured c=1` **-7.06%** stream / **-4.38%** E2E, `structured c=4` **-1.01%** stream / **-0.64%** E2E, `code c=8` **-0.68%** stream / **-0.90%** E2E, `prose c=8` **-1.08%** stream / **-2.20%** E2E, `conv c=1` **-1.90%** stream, `conv c=4` **-2.01%** stream.

### RTX PRO 4500 Blackwell 32 GB (`sm_120`)

One-session cold ABBA against `85d2c8607e` on RC3 `96d5198d` (binary `1f38a7b0`; `qwen4-nvfp4` remains pinned at `d3ddafb4`), stock `200 W` clocks, speed runs at `--max-running 8 --context 8704`:

- **Pack B-Q6K `>=` baseline in 45/48 cells** (all 24 DF2 cells between `-0.24%` and `+15.17%`; e.g., `c=1` DF2 stream `prose +9.00%`, `code +7.82%`, `conv +2.86%`, `structured +10.76%`).
- **Slower cell disclosed:** `plain prose c=4` **-1.37%** stream / **-0.89%** E2E (not on the default DF2 path, where `prose c=4` is `+7.53%` stream / `+3.52%` E2E).
- **Correctness & soak:** exact greedy parity `896/896`, long-context retrieval `12/12`, `c=4` 31K 300 s soak `91` ok / `0` err (`273/273` needles).

### DGX Spark GB10 121 GiB (`sm_121`)

Verified on `qwen4-nvfp4-gb10` pinned RC3 `cea5baa9` with bundled `dflash2-nvfp4` (`--spec 8 --drafter dflash2-nvfp4 --kv int8 --ple-io mapped`), `speed_receipt.py --profile iterate` (ABBA + reversed retry), **no `2,200 MHz` GPU clock limit configured** (`board.csv` peak `2,190 MHz`):

- **Exact greedy parity:** **560/560 `div=0/14`** (`G0` determinism and `G2` `df2nvfp4` vs `spec 0`).
- **`c=1` stream vs `85d2c8607e`:** `prose` **+11.3%** (`124.60` vs `111.95` tok/s), `code` **+2.21%** (`98.85` vs `96.72` tok/s).
- **`c=4` caveat:** `c=4` cells were order-unstable / low-confidence across ABBA and reversed retry.

### RTX 5060 Ti 16 GB (`sm_120`)

- **Fit check PASS** on pinned engine `ea100a1e`: Pack B-Q6K loads at `14,018 / 16,311 MiB` (`1,833 MiB` free); 1 short greedy MTP request (`--spec 8 --drafter mtp`) returned HTTP 200 (`64` tokens at `31.1 tok/s`).
- **Scope note:** fit check only; no ABBA, soak, or qualify run was performed on Pack B-Q6K on 16 GB.

### RTX 5090 32 GB (`sm_120`)

- Pack B-Q6K has **not yet been re-measured** on RTX 5090; published RTX 5090 RC3 `96d5198d` speed rows in the recipes repo were measured on `85d2c8607e`.

## Component Licences

- **Routed NVFP4 experts:** [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) (`1b897f6298f069b4c738eed6fb00499cdb82ea90`) — **Apache-2.0**.
- **Base model & BF16 dense spine:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) — **Apache-2.0**.
- **Recipes, scripts, receipts, and this model card:** **Apache-2.0** ([`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)).
- **Bundled DFlash2 drafter (`dflash2-nvfp4` section):** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). That repository omits a licence tag and `LICENSE` file (checked 2026-12-06). We do **not** claim it is Apache-2.0, mark this repository `license: other` accordingly, and grant no licence to the drafter weights beyond what RadixArk grants.

## Credits

**Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** are equal co-authors of this pack conversion, qualification, recipes, and receipts.

- Engine & format: [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (Jesus Gulfo / `jesdga`) and [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- NVFP4 experts: [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4).
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
