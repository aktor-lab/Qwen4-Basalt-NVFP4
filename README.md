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

# Qwen4-35B-A3B NVFP4 on Basalt

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)**

Run **Qwen4-35B-A3B NVFP4** locally on **NVIDIA Blackwell (`sm_120` / `sm_121`)** — from 16 GB (`RTX 5060 Ti`, `5070 Ti`, `5080`) and 24–48 GB (`RTX 5090`, `RTX PRO 4000/4500/5000`) to `RTX PRO 6000 96 GB` and `DGX Spark GB10`.

Ships as a **single `.basalt` file** (**Pack B-Q6K**, `46.2 GB`, NVFP4 experts + `Q6_K` dense spine + bundled `dflash2-nvfp4`) with pinned, parity-verified [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) builds — no conversion or extra drafter download on 32 GB, 96 GB, or Spark. See [Experimental Features](#experimental-features).

> [!IMPORTANT]
> **Hardware:** Requires **NVIDIA Blackwell (`sm_120` / `sm_121`) + CUDA 13.0+** (CMake 3.24+, Ninja, GCC 13+ / VS 2022, Python 3.10+). Pre-Blackwell GPUs are unsupported.

---

## Quick Start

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

### Check your speed

*Optional.* With the server running, this measures your own machine in 1–2 minutes and writes a card you can keep or share. It runs locally and uploads nothing.

Engine check first, e.g. on a 16 GB card `python tools/check_engine.py qwen4-nvfp4-opt-candidates` ([Windows notes](docs/MANUAL_INSTALL.md#check-the-running-engine-on-windows)).

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.7 aktor-verify \
  --url http://127.0.0.1:8080/v1 --recipe ./aktor.json \
  --weights ./weights/Qwen4-35B-A3B-NVFP4.basalt \
  --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
```

On RTX 5090, RTX 5060 Ti and DGX Spark it also compares with our numbers.

<img src="https://raw.githubusercontent.com/aktor-lab/aktor-verify/v0.1.7/docs/sample-card.png" alt="Sample card" width="300">

*Sample card, to show the layout. More: [aktor-verify](https://github.com/aktor-lab/aktor-verify).*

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
| **16 GB Consumer** (`sm_120`) | RTX 5060 Ti / 5070 Ti / 5080 | `16gb` | `33fbafcc4` (`qwen4-nvfp4-opt-candidates`) | **`155.2 / 124.2 / —`** gen | `41.6 / 38.8` HTTP E2E · `48/48` · MTP `128K` | [16 GB](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md) · [Loan](receipts/sm120-16gb-loan-backport-c941b79d2-20261212/README.md) |
| **Unified Arm64** (`sm_121`) | DGX Spark GB10 121 GiB | `spark` | `98c56e3f8` (`qwen4-nvfp4-gb10`) | **`105.6 / 123.3 / 100.1`** (8K ABBA) | `8K` PF `+2.0%..+3.7%` (`12/12` UP) · `c=8` `+1.3%..+2.8%` · `KL=0.0` | [PF](receipts/gb10-basalt-gdn-prefill-pipe-98c56e3f8-20261213/README.md) · [RC](receipts/gb10-basalt-sm121-rc-train-2564611b5f-20261212/README.md) |
| **Multi-GPU** (`sm_120`) | 2+ Blackwell GPUs | `-- --gpu 0,1 --gpu-mode peer` | `qwen4-nvfp4` | Peer expert tiering | Full multi-GPU residency | — |

**Clocks & power disclosure:** PRO 6000 (`stock 600 W`), PRO 4500, and 16 GB (`stock 180 W`) ran without caps; RTX 5090 used **`450 W`** (`600 W` default); DGX Spark decode receipts used a **`2,200 MHz` cap** (`stock: false`), while `98c56e3f8` prefill ran uncapped (`stock: true`, `2,418–2,424 MHz`).

### What Matters at a Glance
- **Quality (Pack B-Q6K vs BF16):** Pooled KL divergence **`0.0686`** (`93.51%` top-1 across `34,884` rows) vs `0.0879` on `85d2c8607e`.
- **Bit-exact defaults:** `dflash2-nvfp4` and kernel opts ship on by default only after bit-exact greedy parity gates. Opt-in modes (`--looped`, `--loopcd-mode`, `--lora`, Spark `--kv nvfp4`/`prefill_p2=1`/`fp16_scaled`/`fp8_scaled`) are OFF by default.
- **Full data & caveats:** Per-workload tables, slower-cell disclosures, SHA-256s, `--lora`/Track B gates, and pin logs live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

---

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
