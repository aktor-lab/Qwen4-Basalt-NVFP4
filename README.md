<div align="center">
  <img src="assets/preview-banner.png" alt="Qwen4-35B-A3B NVFP4 on Basalt" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4"><img src="https://img.shields.io/badge/Hugging_Face-Pack_B--Q6K-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Pack B-Q6K" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

<br />

# Qwen4-35B-A3B NVFP4 on Basalt

Run **Qwen4-35B-A3B NVFP4** locally at maximum speed on **NVIDIA Blackwell GPUs (`sm_120` & `sm_121`)** — from 16 GB consumer cards (`RTX 5060 Ti`, `5070 Ti`, `5080`) and 32 GB flagship/workstation cards (`RTX 5090`, `RTX PRO 4000/4500/5000`) to `RTX PRO 6000 96 GB` and `DGX Spark GB10`.

Everything ships as a **single ready-to-run `.basalt` file** (**Pack B-Q6K**, `46.2 GB`, NVFP4 routed experts + `Q6_K` dense spine + bundled `dflash2-nvfp4` speculative drafter) paired with a pinned, bit-exact greedy parity-verified **Basalt** engine build — no conversion step and no separate drafter download required on 32 GB, 96 GB, or DGX Spark.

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

`install.sh` auto-detects your GPU, checks free disk space (`>= 48 GB`), reuses any `.basalt` pack already on disk, and prints the exact `tools/start.sh` launch line for your card (`http://127.0.0.1:8080/v1`). Re-running it is safe.

### Option 2 — Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Set up and run Qwen4-35B-A3B NVFP4 on Basalt locally using https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.
Follow AGENTS.md and ENGINE_PIN.json strictly: check GPU compute_cap (>=12.0), CUDA (>=13.0), and disk (>=48 GB) first;
never modify drivers/CUDA or run sudo without asking; run ./scripts/install.sh --download-weights (reusing any local pack);
start the server with ./tools/start.sh for the detected tier; smoke test /v1/models and /v1/chat/completions;
then run aktor-verify against the live server and report the receipt.png path and verified numbers.
```

*(Prefer manual step-by-step commands, safetensors conversion, or custom per-card flags? See [`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md).)*

---

## Supported Hardware & Verified Headline Speeds

All headline numbers are **lossless greedy (`T=0`), cold 8K prompts, `c=1` DFlash2**, verified with bit-exact token-ID parity against `--spec 0`:

| Hardware Tier | Supported GPUs | `--tier` Flag | Headline `c=1` Decode | Concurrency / Context Highlight | Receipt |
|---|---|---|---:|---|---|
| **96 GB Workstation** (`sm_120`) | RTX PRO 6000 Blackwell | `--tier 96gb` | **`618.8 tok/s`** prose | `704/704` exact · `c=64` `+6.1%..+7.2%` vs RC4 · `218/218` 32K soak | [RC5 receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md) |
| **32 GB Flagship** (`sm_120`) | RTX 5090 32 GB | `--tier 32gb-5090` | **`585.3 tok/s`** prose | `896/896` wire + `12/12` HTTP exact · `c=8` `159.8` per stream | [B-Q6K receipt](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md) |
| **24–48 GB Workstation** (`sm_120`) | RTX PRO 4000 / 4500 / 5000 | `--tier 32gb-pro4500` | **`358.3 tok/s`** (RC1) | `640/640` exact · `26/26` 8-slot `131K` multi-image fix | [RC2 receipt](receipts/sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md) |
| **16 GB Consumer** (`sm_120`) | RTX 5060 Ti / 5070 Ti / 5080 | `--tier 16gb` | **`155.2 / 124.2`** server gen | `41.6 / 38.8` HTTP E2E · `48/48` identical · MTP up to `128K` | [16 GB receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md) |
| **Unified Arm64** (`sm_121`) | DGX Spark GB10 121 GiB | `--tier spark` | **`128.2 / 107.5`** prose / code | `576/576` exact · `c=64` `+21.6%..+25.0%` vs RC4 · `12/12` 128K | [RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md) |
| **Multi-GPU** (`sm_120`) | 2+ Blackwell GPUs | `-- --gpu 0,1 --gpu-mode peer` | Peer expert tiering | Full multi-GPU residency | — |

### What Matters at a Glance
- **Quality (Pack B-Q6K vs BF16):** Pooled KL divergence **`0.0686`** (`93.51%` top-1 agreement across `34,884` rows) vs `0.0879` on the baseline `85d2c8607e` pack.
- **Bit-exact defaults:** Speculative decoding (`dflash2-nvfp4`) and kernel optimizations ship on by default only after passing bit-exact greedy parity gates. Opt-in fast-lossy modes on DGX Spark (`fp16_scaled` for `c>=8`, `fp8_scaled` for `c>=64`) are never enabled by default.
- **Per-workload honesty:** We report `prose / code / conv / structured` separately and disclose slower cells rather than headlining struct-heavy composite averages (e.g., built-in MTP still beats DFlash2 on cold `community-1` prose).
- **Clocks & power disclosure:** PRO 6000 (`stock 600 W`), PRO 4500, and 16 GB (`stock 180 W`) ran without clock/power caps; RTX 5090 runs used a **`450 W`** power limit (`600 W` default); DGX Spark RC4/RC5/opt-in runs used a **`2,200 MHz`** GPU clock limit (not stock clocks). Full tables & caveats live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

---

## Verify Locally (`aktor-verify`)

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
- **Weight & component notices:** Pack B-Q6K combines Apache-2.0 NVFP4 experts (`Enntity/Qwen4-35B-A3B-NVFP4`) and Apache-2.0 `Q6_K` dense spine (`Qwen/Qwen4-35B-A3B`) with the bundled `RadixArk/Qwen4-35B-A3B-Dflash2` drafter (publisher states no license — see **[`NOTICE`](NOTICE)** for full third-party details).
- **Upstream credits:** Built by equal co-authors **Lasse** and **Niklas Lenz** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)), building directly on [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab).

---

## For Coding Agents & Automation

Machine-readable source of truth: **[`ENGINE_PIN.json`](ENGINE_PIN.json)** (branches, 40-char commits, pack SHA-256s, verified receipts) · **[`aktor.json`](aktor.json)** (`aktor-verify` manifest) · **[`AGENTS.md`](AGENTS.md)** (step-by-step agent checklist).

| Tier | `tools/start.sh` | `Maxrio9/basalt` Branch | Pinned Commit | CUDA Arch | Default Pack |
|---|---|---|---|---|---|
| `96gb` | `--tier 96gb` | `qwen4-nvfp4-pro6000` | `a012d6df` | `sm_120` | Pack B-Q6K (`abb82cb5`) |
| `32gb-5090` | `--tier 32gb-5090` | `qwen4-nvfp4-rtx5090` | `63b439c9` | `sm_120` | Pack B-Q6K (`abb82cb5`) |
| `32gb-pro4500` | `--tier 32gb-pro4500` | `qwen4-nvfp4` | `27d7d9038` | `sm_120` | Pack B-Q6K (`abb82cb5`) |
| `16gb` | `--tier 16gb` | `qwen4-nvfp4-opt-candidates` | `ea100a1e` | `sm_120` | `85d2c8607e` + `--dflash2` (or MTP) |
| `spark` | `--tier spark` | `qwen4-nvfp4-gb10` | `a771a29d0` | `sm_121` | Pack B-Q6K (`abb82cb5`) |

- **Preflight gates:** Verify `compute_cap >= 12.0`, `nvcc >= 13.0`, free disk `>= 48 GB` (`>= 90 GB` for safetensors conversion), and `>= 24 GB` host RAM on `16gb`. Stop and report if any gate fails.
- **Verification contract:** Always run `aktor-verify` after `/v1/models` responds. Exit `0` = pass (report `receipt.png`); exit `2` (sanity fail) or `3` (below range) = fail loudly with failing check; exit `1` = tool error. Never edit `receipt.json`. Pass `--answer-room 0` (or `tools/start.sh --bench`) for HTTP benchmarks.
- **Deep references:** **[`BENCHMARKS.md`](BENCHMARKS.md)** (all per-workload tables, caveats & historical pins) · **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** (full agent prompt, manual build & copy-paste per-card flags) · **[`receipts/`](receipts/)** (raw verification artifacts).
