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

*Verified lossless defaults (greedy `T=0`, 8K, `c=1` DFlash2): PRO 6000 `618.8` prose (`fd3d2da61`, `600 W`, `+10.8%..+16.4%` prefill); RTX 5090 `585.3` prose (`0c1d4d027`, `450 W` cap); PRO 4000–5000 (`5a3210f2c`, stock); 16 GB `155.2 / 124.2` prose/code (`2d37ba027`, `180 W`); DGX Spark `105.6 / 123.3 / 100.1` prose/code/conv (`2564611b5`, `+14.9% / +1.3% / +10.3%` vs `642ef8f63e`, `2,200 MHz` cap `stock: false`). All 5 pins include the `Prefill::Run` cancel-path stream-sync fix (exact greedy token-ID identity, [receipt](receipts/blackwell-basalt-prefill-cancel-sync-20261212/README.md)) and load-time PEFT `--lora` (default `OFF`, speed-neutral).*

# Qwen4-35B-A3B NVFP4 on Basalt

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)**

Run **Qwen4-35B-A3B NVFP4** locally at maximum speed on **NVIDIA Blackwell GPUs (`sm_120` & `sm_121`)** — from 16 GB consumer cards (`RTX 5060 Ti`, `5070 Ti`, `5080`) and 24–48 GB workstation/flagship cards (`RTX 5090`, `RTX PRO 4000/4500/5000`) to `RTX PRO 6000 96 GB` and `DGX Spark GB10`.

Everything ships as a **single ready-to-run `.basalt` file** (**Pack B-Q6K**, `46.2 GB`, NVFP4 routed experts + `Q6_K` dense spine + bundled `dflash2-nvfp4` drafter) paired with pinned, bit-exact greedy parity-verified [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) engine builds — no conversion step and no separate drafter download required on 32 GB, 96 GB, or DGX Spark. See [Experimental Features](#experimental-features) for opt-in modes.

> [!IMPORTANT]
> **Hardware requirement:** Basalt requires **NVIDIA Blackwell (`sm_120` / `sm_121`) + CUDA Toolkit 13.0+** (CMake 3.24+, Ninja, GCC 13+ on Linux or VS 2022 on Windows, Python 3.10+). Pre-Blackwell Ampere, Ada, and Hopper GPUs are not supported.

---

## Quick Start

### Option 1 — 3-Command Install & Run

```bash
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git && cd Qwen4-Basalt-NVFP4
./scripts/install.sh --download-weights     # builds pinned engine, creates basalt/.venv, downloads & verifies Pack B-Q6K (~46 GB)
./tools/start.sh --tier <tier> --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
```

`install.sh` auto-detects your GPU, checks free disk space (`>= 48 GB`), reuses any `.basalt` pack already on disk, and prints the exact `tools/start.sh` launch line (`http://127.0.0.1:8080/v1`). Re-running it is safe.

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
| **96 GB Workstation** (`sm_120`) | RTX PRO 6000 Blackwell | `96gb` | `fd3d2da61` (`qwen4-nvfp4-pro6000`) | **`618.8 / 465.2 / 455.3`** | `KL=0.0` · `8K` prefill `+10.8%..+16.4%` · `c=64` `+6.1%..+7.2%` | [P1](receipts/rtxpro6000-basalt-prefill-p1-789312cb4-20261211/README.md) · [RC5](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md) |
| **32 GB Flagship** (`sm_120`) | RTX 5090 32 GB | `32gb-5090` | `0c1d4d027` (`qwen4-nvfp4-rtx5090`) | **`585.3 / 505.5 / 493.6`** | `896/896` + `12/12` exact · `c=8` `159.8` / stream | [B-Q6K](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md) |
| **24–48 GB Workstation** (`sm_120`) | RTX PRO 4000 / 4500 / 5000 | `32gb-pro4500` | `5a3210f2c` (`qwen4-nvfp4`) | **`358.3`** (RC1 `8k-c1`) | `640/640` exact · `26/26` 8-slot `131K` image fix | [RC2](receipts/sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md) |
| **16 GB Consumer** (`sm_120`) | RTX 5060 Ti / 5070 Ti / 5080 | `16gb` | `2d37ba027` (`qwen4-nvfp4-opt-candidates`) | **`155.2 / 124.2 / —`** gen | `41.6 / 38.8` HTTP E2E · `48/48` · MTP `128K` | [16 GB](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md) · [Loan](receipts/sm120-16gb-loan-backport-c941b79d2-20261212/README.md) |
| **Unified Arm64** (`sm_121`) | DGX Spark GB10 121 GiB | `spark` | `2564611b5` (`qwen4-nvfp4-gb10`) | **`105.6 / 123.3 / 100.1`** (8K ABBA) | `8K` `+14.9% / +1.3% / +10.3%` vs `642ef8f63e` · `4K` `+9.7% / +6.6% / +9.6%` · `12/12` exact | [RC](receipts/gb10-basalt-sm121-rc-train-2564611b5f-20261212/README.md) · [Fresh-clone](receipts/gb10-basalt-2564611b5f-fresh-clone-20261213/README.md) |
| **Multi-GPU** (`sm_120`) | 2+ Blackwell GPUs | `-- --gpu 0,1 --gpu-mode peer` | `qwen4-nvfp4` | Peer expert tiering | Full multi-GPU residency | — |

**Clocks & power disclosure:** PRO 6000 (`stock 600 W`), PRO 4500, and 16 GB (`stock 180 W`) ran without clock/power caps; RTX 5090 runs used a **`450 W`** power limit (`600 W` default); DGX Spark GB10 runs used a **`2,200 MHz` GPU clock cap** (`-lgc 300,2200`, not stock clocks).

### What Matters at a Glance
- **Quality (Pack B-Q6K vs BF16):** Pooled KL divergence **`0.0686`** (`93.51%` top-1 across `34,884` rows) vs `0.0879` on `85d2c8607e`.
- **Bit-exact defaults:** Speculative decoding (`dflash2-nvfp4`) and kernel optimizations ship on by default only after passing bit-exact greedy parity gates. Opt-in modes on DGX Spark (`--kv nvfp4`, `prefill_p2=1`, `fp16_scaled` for `c>=8`, `fp8_scaled` for `c>=64`) and `--lora` are never enabled by default.
- **Full data & caveats:** All per-workload tables, slower-cell disclosures, SHA-256 checksums, `--lora` dual-arch gate results, and historical pin logs live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

---

## Verify Locally (`aktor-verify`)

Check the running engine against your card’s branch in the table first. For example, on a 16 GB card run `python tools/check_engine.py qwen4-nvfp4-opt-candidates` after the model loads. See [Windows build and short-read diagnostics](docs/MANUAL_INSTALL.md#check-the-running-engine-on-windows).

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
