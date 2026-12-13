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

Supported tiers: `16gb`, `32gb-5090`, `32gb-pro4500`, `96gb`, `spark`. On `32gb-*`, `96gb`, and `spark`, the bundled `dflash2-nvfp4` drafter is used automatically without a separate `--dflash2` download. On `16gb` (`33fbafcc4`), the default MTP recipe needs no drafter; `--mode dflash2` requires an external `--dflash2` directory. All 5 active pins enable the host-only Hybrid Suffix Drafter (`--suffix-draft 3` ON by default alongside DFlash2, `--suffix-draft 0` opt-out, `KL = 0.0`; [hybrid suffix receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md)) and ship Track B opt-in `--looped` / `--loopcd-mode wrap` (default `OFF`, `KL = 0.0` when `OFF`) and the `-Werror=dangling-else` `shared_expert_multi` fix ([Track B receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/blackwell-basalt-track-b-looped-qwen4-loopcd-20261213/README.md)).

### Optional Harness LoRA Adapters (`--lora omp` / `--lora hermes`, Default: Off)

**Default: off** (zero extra download, zero VRAM delta, 100% unchanged base recipe). All 5 pinned `aktor-lab/basalt` branches include load-time PEFT `--lora` merge support (`Q6_K -> Q8_0` dense promotion, `0` `.cu`/`.cuh` diffs, `0` `ptxas` diffs, default-OFF `KL = 0.0`, `GREEDY IDENTICAL` `--spec 0` vs `--spec 8`, `71.26%–72.67%` DFlash2 acceptance; see the [dual-arch empirical gate receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/blackwell-basalt-load-time-lora-20261211/README.md)):

```bash
# Opt-in experimental OMP preset (wolfiesch/Qwen4-35B-A3B-omp-v3-lora, Apache-2.0)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --lora omp

# Opt-in experimental Hermes preset (harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview, Apache-2.0)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt --lora hermes
```

Upstream adapter credits: [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) (**`wolfiesch`**, Apache-2.0) and [`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview) (**`harness-hub`**, Apache-2.0).

## Accuracy vs BF16

- **Pooled KL divergence vs BF16** (`34,884` rows across `96` conversations, RC2 `9bb44325`, `fp16` KV, `--spec 0`, `max_context 1024`):
  - **Pack B-Q6K:** **0.0686** KLD, **93.51%** top-1 agreement
  - **Baseline `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e`:** **0.0879** KLD, **92.66%** top-1 agreement
- **Scope note:** pooled KL only — no per-workload KL breakdown was computed.

## Verified Per-Card Results & Caveats

We report per-workload (`prose` / `code` / `conv` / `structured`) results and disclose all slower cells rather than headlining composite averages. Full receipts live in [`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4).

### RTX PRO 6000 Blackwell 96 GB (`sm_120`)

**Pinned [`7b4773dbe`](https://github.com/aktor-lab/basalt/commit/7b4773dbe46fd244e8a080c5e345c351f8b22711) (`qwen4-nvfp4-pro6000`, `aea81cd94` + Hybrid Suffix Drafter `--suffix-draft 3` ON by default, preserving Prefill P1 `--exp prefill_p1=1` + `Prefill::Run` cancel-path stream-sync fix, exact greedy token-ID identity, [suffix receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md), [P1 receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/rtxpro6000-basalt-prefill-p1-789312cb4-20261211/README.md)).** Decode/concurrency qualify below measured on RC5 `a012d6df` vs RC4 `5cb0ac3f` on Pack B-Q6K, **stock `600 W` clocks (`3,090 MHz` max SM)**, `speed_receipt.py --profile qualify` (cold ABBA, 8K prompts, `max_tokens=256`, `--max-running 64`, `--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1,prefill_p1=1`):

- **Correctness & stability:** `0` ptxas spills, `704/704` (`36/36` rows) bit-exact greedy parity (`spec 0`, `spec 8`, `G2`), `18/18` long-context retrieval (`16K` / `64K` / `127K`, `6/6` exact parity), `218/218` 32K `c=8` 360 s soak (`654/654` needles, `0` err, drift `-2.86%`), plus inherited 8-slot `131K` multi-image fixes (`26/26` HTTP 200).
- **Bundled DFlash2 per-workload stream decode (`prose` / `code` / `conv` / `structured`):**
  - `c=1`: **`618.81`** (`+0.23%`) / `465.16` (`-0.10%`) / `455.32` (`-4.42%`, overlap) / **`554.06 (+0.39%)`**
  - `c=8`: **`156.80 (+7.05%)`** / **`167.19 (+5.06%)`** / `170.50 (+5.76%)` / **`177.67 (+5.72%)`**
  - `c=16`: `105.34 (+3.13%)` / **`111.63 (+5.56%)`** / **`114.16 (+5.92%)`** / **`118.50 (+5.72%)`**
  - `c=32`: **`75.17 (+4.88%)`** / **`74.56 (+5.06%)`** / **`74.58 (+6.24%)`** / **`74.31 (+8.01%)`**
  - `c=64`: **`45.73 (+6.13%)`** / **`46.45 (+6.15%)`** / **`46.41 (+6.40%)`** / **`45.39 (+7.23%)`**
- **Plain (`--spec 0`):** `+0.15%..+0.82%` (`c=1`), `+0.70%..+1.08%` (`c=16`), `+1.15%..+4.46%` (`c=32`), **`+6.14%..+10.18%`** (`c=64`); `n=4` cold `c=8` ABBA follow-up cleared the initial single-sample dip (`sep=overlap` across all 4 workloads).

Earlier Pack B-Q6K vs `85d2c8607e` comparison on RC3 `96d5198d` (stock `600 W` clocks, 8K prompts, 400 tokens):

- **Correctness & stability:** exact greedy parity **896/896 `div=0`** across all modes (`G0` determinism + `G2` `spec 8` / `df2rel` / `df2nvfp4` / auto-default vs `spec 0`), coding **12/12**, long-context retrieval (`16K` / `64K` / `130K`) **18/18** needles, `c=8` 32K 600 s soak **PASS** (`363` ok / `0` err, `1,089/1,089` needles, `0` loops, drift `+0.51%`), plain (`--spec 0`) decode **PASS** (all 12 cells within `±1.6%`, pack-neutral).
- **Bundled DF2 gains:** `prose c=1` **+12.46%** stream (`610.53` vs `542.88` tok/s), `prose c=4` **+2.10%** stream, `code c=1` **+5.94%** stream / **+3.55%** E2E, `conv c=1` **+3.05%** E2E.
- **Slower DF2 cells disclosed:** `structured c=1` **-7.06%** stream / **-4.38%** E2E, `structured c=4` **-1.01%** stream / **-0.64%** E2E, `code c=8` **-0.68%** stream / **-0.90%** E2E, `prose c=8` **-1.08%** stream / **-2.20%** E2E, `conv c=1` **-1.90%** stream, `conv c=4` **-2.01%** stream.

### RTX PRO 4500 Blackwell 32 GB (`sm_120`)

Pinned to [`7b1c97c15`](https://github.com/aktor-lab/basalt/commit/7b1c97c1553a9f1ed9c7a836c3d87b70ce544820) (`qwen4-nvfp4`: `fa5665091` + wide-tile 2-CTA/1-CTA `hc_fused` + spill-free fused GDN prefill; `71/71` `ptxas` `0` spills, `KL = 0.0`, stock `200 W` cold 8K ABBA `+7.78%` `c=4` / `+6.25%` `c=8` primary 3w per-stream decode, `+2.83%`/`+2.69%` `c=4`/`c=8` 8K prefill, `c=1` neutral, `6,070`-tok NIAH & `32/32` `4x8` soak PASS; higher-SM RTX PRO 6000 `7b4773dbe` and RTX 5090 `eee32b19b` unchanged pending higher-SM verification; preserves Hybrid Suffix Drafter `--suffix-draft 3` ON by default, `27d7d9038` Unified RC2 + 5 M-RoPE / `slot_read` fixes + Windows `fseek64` + load-time `--lora` + `Prefill::Run` cancel-sync fix + Track B opt-in). Earlier one-session cold ABBA against `85d2c8607e` on RC3 `96d5198d` (binary `1f38a7b0`), stock `200 W` clocks, speed runs at `--max-running 8 --context 8704`:

- **Pack B-Q6K `>=` baseline in 45/48 cells** (all 24 DF2 cells between `-0.24%` and `+15.17%`; e.g., `c=1` DF2 stream `prose +9.00%`, `code +7.82%`, `conv +2.86%`, `structured +10.76%`).
- **Slower cell disclosed:** `plain prose c=4` **-1.37%** stream / **-0.89%** E2E (not on the default DF2 path, where `prose c=4` is `+7.53%` stream / `+3.52%` E2E).
- **Correctness & soak:** exact greedy parity `896/896`, long-context retrieval `12/12`, `c=4` 31K 300 s soak `91` ok / `0` err (`273/273` needles).

### DGX Spark GB10 121 GiB (`sm_121`)

Pinned to [`98c56e3f8`](https://github.com/aktor-lab/basalt/commit/98c56e3f8bf091884ffe7dd903c984fb54993669) (`qwen4-nvfp4-gb10`: exact FP32 fused GDN conv+chunk prefill atop `fe4aa1ed8`, `0 B` `ptxas` spills/stack on `sm_121a`, `KL = 0.0`, uncapped `stock: true` `2,418–2,424 MHz` median, 8K prefill `+1.97%..+3.66%` `12/12` `sep_up=true`, `c=8` decode `+1.31%..+2.80%` `4/4` `sep_up=true`, `32K`/`60K` NIAH + `16/16` soak PASS; preserving `fe4aa1ed8` Track B opt-in `--looped`/`--loopcd-mode wrap` + `-Werror=dangling-else` atop `2564611b5`, the 5-commit `sm_121` RC train `f40aadb42`..`2564611b5` atop `642ef8f63`, 12/12 exact greedy token-ID identity, `stock: false` live `2,184 MHz` median / `2,190 MHz` max vs `3,003 MHz` max, `4K c=1` `+9.73% / +6.57% / +9.55% / +3.16%` and `8K c=1` `+14.91% / +1.31% / +10.26% / +0.05%` across `prose`/`code`/`conv`/`structured`, `c=4` non-separated jitter disclosed, `32K`/`60K` NIAH + `20/20` soak + `prefill_cancel_sync_test`/`--lora`/`--kv nvfp4` PASS; preserving `642ef8f63` cancel-sync fix, `81ec9cc45` opt-in `--kv nvfp4` TC `verify_attn`, `1ed0b204` load-time PEFT `--lora` default OFF, `5095a549d` opt-in Tier-B1 prefill flags, `278683867` hybrid suffix drafter `--suffix-draft 3` ON by default, RC5 [`48f559942`](https://github.com/aktor-lab/basalt/commit/48f559942b375eec1e38e03e17e989fce727be60) + Windows `fseek64` + opt-in `fp16_scaled`/`fp8_scaled`) with explicit bundled `--spec 8 --drafter dflash2-nvfp4 --kv int8 --ple-io mapped`, by **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

#### Active Pin `98c56e3f8` Highlights (`KL = 0.0`, Uncapped `stock: true` Prefill + `2,200 MHz` Cap Decode History)

Verified at a **`2,200 MHz` GPU clock limit** (`stock: false`, live `2,184 MHz` median / `2,190 MHz` max vs `3,003 MHz` rated max; [RC ABBA receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-basalt-sm121-rc-train-2564611b5f-20261212/README.md) · [Fresh-clone receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-basalt-2564611b5f-fresh-clone-20261213/README.md)):

- **Calibrated cold ABBA vs `642ef8f63e` (`prose` / `code` / `conv` / `structured`):** `8K c=1` **`105.64 (+14.91%)` / `123.28 (+1.31%)` / `100.09 (+10.26%)` / `158.96 (+0.05%)`** tok/s (prefill `+1.48%..+2.89%`, `4/4` separated); `4K c=1` **`109.31 (+9.73%)` / `139.28 (+6.57%)` / `104.28 (+9.55%)` / `116.63 (+3.16%)`** tok/s (`4/4` separated); `4K c=4` non-separated jitter disclosed; `4K c=8` decode flat, prefill `+1.41%..+2.34%` (`4/4` separated).
- **Fresh-clone public user-path verification (`2026-12-13`, `HF_TOKEN` unset, separate cold `c=1` prompt set, `9/9` HTTP 200, `prose` / `code` / `conv`):** short `142.6 / 122.5 / 129.7`, `~4K` `140.3 / 147.0 / 135.9`, `~8K+` `124.9 / 127.0 / 135.9` client tok/s (`120.0 / 124.1 / 130.9` server).
- **Parity & stability:** `12/12` exact greedy token-ID identity across `--spec 0` and `--spec 8 --drafter dflash2-nvfp4` (greedy token-ID comparison only; logits/KL not measured), `32K`/`60K` NIAH, `20/20` soak, `prefill_cancel_sync_test`, `--lora`, and opt-in `--kv nvfp4` all PASS.

#### RC `5095a549d` Highlights (Default Exact `OFF=0` Parity — `2,200 MHz` Cap Disclosed)

Qualified vs previous pin `278683867` at a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz`; [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)):

- **Default `OFF=0` exact parity & stability:** `8/8` cells (`256/256` tokens) 100% bit-exact `KL = 0.0` vs `278683867`, `0` `ptxas` spills/stack, `4/4` 8K/16K soak+retrieval PASS (`0` crashes, `0` OOMs), and `--deterministic-parity` refuses both `--exp prefill_p2=1` and `--exp prefill_l2_strip=1` with `rc=2`.

#### Previous Pin RC `278683867` Highlights (Default Exact Parity — `2,200 MHz` Cap Disclosed)

Qualified vs `a771a29d0` at a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz`; [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-basalt-rc-278683867-20261209/README.md)):

- **Exact parity & stability:** `736/736` exact `KL = 0.0` (`325/325` plain + `411/411` DFlash2+suffix), `0` new `ptxas` spills/stack, NIAH `3/3 PASS` (`4K/8K/13K`), mixed-workload soak `12/12 PASS`.
- **Cold ABBA prefill:** **4K `+2.181%`** (`3/3` primary above: `prose +1.798%` `4,018.39`, `code +2.166%` `4,014.21`, `conv +2.590%` `3,943.22`; `structured +1.656%` `4,114.04 tok/s`), **8K `+0.896%`** (`2/3` primary above, `0` regressions: `prose +1.220%` `4,305.10`, `code +0.016%` `4,358.50`, `conv +1.478%` `4,282.16`; `structured +1.283%` `4,349.95 tok/s`).
- **Hybrid suffix drafter (`--suffix-draft 3` ON by default in `basalt --serve` and `basalt-bench`, explicit `--suffix-draft 0` opt-out):** `basalt-bench -t struct --seed 1` `246.2 tok/s` (`92.5%` acc, `6.94` draft len) vs `--suffix-draft 0` `245.7 tok/s` (exact `7,630`-tok `KL = 0.0`); matched copy-paste/edit gains (measured on unified candidate `a95b82821` integrated into `278683867`): `code_edit +13.24%` (`323.01 tok/s`), `copypaste_code +12.12%` (`334.12 tok/s`), `copypaste_json +6.15%` (`324.17 tok/s`), `1,792/1,792` `KL = 0.0`, `0/251` cold false hits, `0%` OFF-path overhead.

#### Historical RC5 `48f559942` / `a771a29d0` Baseline (Dec 7 Prompt Corpus — Not Directly Comparable to `2564611b5` ABBA)

Tier-3 qualified vs RC4 `7847797f0` with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, active-median `2,184.0 MHz`, max SM `3,003 MHz`; not stock clocks):

- **Correctness & stability:** `0` new `ptxas` violations / `0` spills on all `310` new/modified kernels, `576/576` exact greedy parity (`638/638` flag-off exact parity on `a771a29d0` vs `95ece74e7` / `48f559942`), `12/12` 32K/128K retrieval, `110/110` 900 s `c=8` 32K soak (`330/330` needles, `0` err, drift `+5.01%`), `26/26` HTTP 200 on 8-slot `131K` multi-image repro (`--vision dynamic` and `--vision cpu`).
- **Bundled DF2 per-workload stream decode (`prose` / `code` / `conv` / `structured`, all 16/16 cells positive):**
  - `c=1` (8K): **`128.18 (+2.24%)`** / **`107.53 (+2.18%)`** / **`108.06 (+2.27%)`** / **`115.47 (+2.17%)`**
  - `c=4` (8K): **`59.84 (+10.85%)`** / **`51.87 (+14.66%)`** / **`54.78 (+7.42%)`** / `56.05` (`+3.38%`)
  - `c=8` (8K): **`34.09 (+2.96%)`** / **`35.85 (+2.56%)`** / **`35.96 (+2.32%)`** / **`34.34 (+3.57%)`**
  - `c=64` (2K): **`8.81 (+23.48%)`** / **`9.21 (+24.97%)`** / **`9.02 (+24.09%)`** / **`8.44 (+21.61%)`** (E2E `+5.51%..+6.08%`)

#### Optional Flagged Fast (Measured KL — Default `OFF=0`, Never Default)

All opt-in flags below were qualified at a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, max SM `3,003 MHz`; **not stock clocks**). None are enabled by default in `tools/start.sh --tier spark`:

- **`--exp prefill_p2=1` (Tier-B1 fast-lossy W8A8 INT8 TC + BF16 `m.Rb`/`m.Dm`/GDN prefill, default `OFF=0`, refused under `--deterministic-parity` with `rc=2`, [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)):**
  - Cold prefill vs `278683867`: `4K` `3,365.2 -> 4,500.4 tok/s` (**`+33.73%`**), `8K` `3,763.2 -> 4,900.9 tok/s` (**`+30.23%`**), `32K` `3,902.0 -> 4,484.5 tok/s` (**`+14.93%`**).
  - Measured B1 KL (full vocab `V = 248,320`, 2,000-draw bootstrap): primary `upper95_kl = 0.000020 nats <= 0.01`, `PPL = 1.00001 <= 1.015`, `100.00%` top-1 match.
- **`--exp prefill_l2_strip=1` (Tier-B1 fast-lossy `Tc=128` L2-resident HC strip prefill, default `OFF=0`, refused under `--deterministic-parity` with `rc=2`, [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)):**
  - Cold prefill vs `278683867`: `4K` `3,365.2 -> 3,466.2 tok/s` (**`+3.00%`**), `8K` `3,763.2 -> 3,836.7 tok/s` (**`+1.95%`**).
  - Measured B1 KL (full vocab `V = 248,320`): `max_kl = 0.005784 <= 0.01`, `max_ppl = 1.001027 <= 1.015`, `100.00%` top-1 match.

- **`--exp gdn_state_dtype=fp16_scaled` (B2, `c>=8` batched serving only; active-median `2,177.0 MHz`, [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)):**
  - `c=8` 8K stream vs exact FP32 default: `prose +5.27%` (`34.74`), `code +8.17%` (`36.80`), `conv +11.43%` (`36.51`), `structured +10.29%` (`34.52`); E2E `+1.97%` (`pcc` mean).
  - `c=64` 2K stream vs exact FP32 default: `prose +21.76%` (`10.30`), `code +23.66%` (`10.87`), `conv +23.90%` (`10.66`), `structured +21.94%` (`9.98`); E2E `+4.77%` (`151.7–155.7 tok/s`).
  - Measured B2 KL (full panel, 2,000-draw bootstrap): primary `mean KL 0.0160 / upper95 0.0212 <= 0.03`, `PPL 1.0110 / upper95 1.0204 <= 1.05`, worst slice `prose KL up95 0.0279` / `conv PPL up95 1.0316`, `structured 0.00007` B1 (`100%` top-1); `12/12` 32K/128K retrieval and `111/111` 900 s `c=8` 32K soak (`333/333` needles, `+2.42%` drift).
  - `c=1` caveat: regresses `c=1` DF2 `code` by **`-5.96%`** — use for `c>=8` batched serving only.
- **`--exp gdn_state_dtype=fp8_scaled` (B2_EXT, high-concurrency `c>=64` fast-lossy only; active-median `2,171.0–2,177.0 MHz`, [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)):**
  - `c=64` 2K stream vs exact FP32 default (target regime): `prose +31.73%` (`11.21`), `code +33.71%` (`11.86`), `conv +33.20%` (`11.26`), `structured +31.83%` (`10.79`); `pcc` mean **`+32.88%`** stream / **`+7.60%`** E2E (`153.8–157.9` vs `142.6–146.7 tok/s`; vs `fp16_scaled`: `+7.91%` stream / `+2.39%` E2E / `-900 MiB`). Context `c=32` 2K: `+26.58%` stream / `+7.30%` E2E.
  - Measured B2_EXT KL (full panel, 2,000-draw bootstrap): primary `mean KL 0.026234 / upper95 0.036774 <= 0.05`, `PPL 1.030196 / upper95 1.045043 <= 1.05` (`95.70%` top-1); `conv` (`upper95 PPL 1.049255`), `code` (`upper95 PPL 1.005653`), and `structured` (`100.00%` top-1) PASS; **`prose_long` caveat: `prose_long` stream PPL is `1.0580` (`upper95 PPL 1.057969 > 1.05`)**.
  - Long-context & soak: `12/12` 32K/128K retrieval (`0` loops) and `384/384` 300 s `c=64` 2K soak (`1,152/1,152` needles, `+1.54%` drift).
  - `c>=64` scope caveat: trails `fp16_scaled` at `c=8` (`-0.84%`) and regresses `c=1` `prose` by **`-20.84%`** vs `fp32` — use for high-concurrency `c>=64` only; never enabled by default.

### RTX 5060 Ti 16 GB (`sm_120`)

- **Fit check PASS** on `ea100a1e` (current pin [`33fbafcc4`](https://github.com/aktor-lab/basalt/commit/33fbafcc47b419dd5ea040cf99401f1a10eee284) = `794160923` + Hybrid Suffix Drafter `--suffix-draft 3` ON by default, exact greedy token-ID identity, preserving `60af88c0` batched-to-short loan fix, Windows `fseek64`, `Prefill::Run` cancel-sync fix, and load-time `--lora` default OFF): Pack B-Q6K loads at `14,018 / 16,311 MiB` (`1,833 MiB` free); 1 short greedy MTP request (`--spec 8 --drafter mtp`) returned HTTP 200 (`64` tokens at `31.1 tok/s`).
- **Scope note:** fit check only; no ABBA, soak, or qualify run was performed on Pack B-Q6K on 16 GB.

### RTX 5090 32 GB (`sm_120`)

Pinned [`eee32b19b`](https://github.com/aktor-lab/basalt/commit/eee32b19b11c135a3a3687c8ab41937014dd3650) (`qwen4-nvfp4-rtx5090`, atop `9b6605bad` + Hybrid Suffix Drafter `--suffix-draft 3` ON by default, exact greedy token-ID identity). Speed qualify below measured on `63b439c9` on Pack B-Q6K (`abb82cb5`) vs `85d2c8607e`, **`450.00 W` power limit (stock default `600.00 W`)**, `speed_receipt.py --profile qualify` (cold ABBA, 8K prompts, `max_tokens=256`, `32gb-5090` flags; [receipt](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/blob/main/receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md)):

- **Exact greedy parity:** **`896/896` wire (`0/14` diverged)** (`--spec 8 --drafter dflash2-nvfp4` vs `--spec 0`, plus `896/896` repeatability) and **`12/12` HTTP exact** across `prose` / `code` / `conv` / `structured` at `c=1, 4, 8`.
- **Bundled DFlash2 per-workload stream decode (`prose` / `code` / `conv` / `structured`, Pack B-Q6K vs `85d2c8607e`):**
  - `c=1`: **`585.25 (+8.21%)`** / **`505.45 (+3.69%)`** / `493.63 (-4.24%)` / `566.07 (-1.62%)`
  - `c=4`: `238.94 (-2.42%)` / `216.97 (-0.39%)` / `226.12 (-3.71%)` / **`233.09 (+1.57%)`**
  - `c=8`: **`159.81 (+2.53%)`** / **`154.83 (+0.46%)`** / **`157.64 (+0.71%)`** / **`154.59 (+1.62%)`**
- **Faster cells:** `prose c=1` `+8.21%` stream, `prose c=8` `+2.53%` stream, `code c=1` `+3.69%` stream / `+1.44%` E2E, `code c=8` `+0.46%` stream / `+0.47%` E2E, `conv c=8` `+0.71%` stream, `structured c=4` `+1.57%` stream / `+0.70%` E2E, `structured c=8` `+1.62%` stream.
- **Slower cells disclosed:** `conv c=1` **`-4.24%`** stream / **`-2.34%`** E2E (`493.63` / `259.78`), `conv c=4` **`-3.71%`** stream (`226.12`, E2E `-0.43%`), `prose c=4` **`-2.42%`** stream (`238.94`, E2E `+0.01%`), `prose c=1` E2E **`-1.53%`** (`270.56` despite `+8.21%` stream), and `structured c=1` **`-1.62%`** stream (`566.07`, E2E `-0.95%`).

## Component Licences

- **Routed NVFP4 experts:** [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) (`1b897f6298f069b4c738eed6fb00499cdb82ea90`) — **Apache-2.0**.
- **Base model & BF16 dense spine:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) — **Apache-2.0**.
- **Recipes, scripts, receipts, and this model card:** **Apache-2.0** ([`aktor-lab/Qwen4-Basalt-NVFP4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4)).
- **Bundled DFlash2 drafter (`dflash2-nvfp4` section):** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2). That repository omits a licence tag and `LICENSE` file (checked 2026-12-06). We do **not** claim it is Apache-2.0, mark this repository `license: other` accordingly, and grant no licence to the drafter weights beyond what RadixArk grants.

## Credits

**Lasse (`Maxrio9` / [@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz (`Nipale-ai` / [@niklaslenz_ai](https://x.com/niklaslenz_ai))** are equal co-authors of this pack conversion, qualification, recipes, and receipts.

- Engine & format: [`jesdga95/basalt`](https://github.com/jesdga95/basalt) (Jesus Gulfo / `jesdga`) and [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt).
- Base model: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- NVFP4 experts: [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4).
- DFlash2 drafter: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
