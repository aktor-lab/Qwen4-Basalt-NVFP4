<div align="center">
  <img src="assets/preview-banner.png" alt="Qwen4-35B-A3B NVFP4 on Basalt" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4"><img src="https://img.shields.io/badge/Hugging_Face-Pack_B--Q6K-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face Pack B-Q6K" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

<br />

# Qwen4-35B-A3B NVFP4 on Basalt

Reproducible, bit-exact greedy parity-verified serving recipes for **NVIDIA Blackwell (`sm_120` & `sm_121`)** — from 16 GB consumer cards to `RTX PRO 6000 96 GB` and `DGX Spark GB10`. Requires **CUDA Toolkit 13.0+** (pre-Blackwell GPUs are not supported).

---

## Hardware & Headline Speeds (`c=1`, 8K, Lossless Greedy `T=0`)

| Hardware Tier | GPUs | `--tier` Flag | Headline Decode | Pinned Commit | Receipt |
|---|---|---|---:|---|---|
| **96 GB Workstation** | RTX PRO 6000 Blackwell | `--tier 96gb` | **`618.8 tok/s`** prose · `704/704` exact | [`a012d6df`](https://github.com/Maxrio9/basalt/commit/a012d6dfaec1a16a9a575a8881839817410976f0) | [RC5 receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md) |
| **32 GB Flagship** | RTX 5090 32 GB | `--tier 32gb-5090` | **`585.3 tok/s`** prose · `896/896` exact | [`63b439c9`](https://github.com/Maxrio9/basalt/commit/63b439c998e2352d31b1dd4d4dc399c2fe787dc2) | [B-Q6K receipt](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md) |
| **24–48 GB Workstation** | RTX PRO 4000 / 4500 / 5000 | `--tier 32gb-pro4500` | **`358.3 tok/s`** (RC1) · `640/640` exact | [`27d7d9038`](https://github.com/Maxrio9/basalt/commit/27d7d90383c350ab598746ae51d5883fa499289a) | [RC2 receipt](receipts/sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md) |
| **16 GB Consumer** | RTX 5060 Ti / 5070 Ti / 5080 | `--tier 16gb` | **`155.2 / 124.2`** server gen (`41.6 / 38.8` HTTP) | [`ea100a1e`](https://github.com/Maxrio9/basalt/commit/ea100a1e3f91d6953ff09ce275ee7a2ed47f1c75) | [16 GB receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md) |
| **Unified Arm64** | DGX Spark GB10 121 GiB | `--tier spark` | **`128.2 / 107.5`** prose / code · `576/576` exact | [`a771a29d0`](https://github.com/Maxrio9/basalt/commit/a771a29d018bdb3bd4368e6fc43c1803eabe05c6) | [RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md) |
| **Multi-GPU** | 2+ Blackwell GPUs (`sm_120`) | `-- --gpu 0,1 --gpu-mode peer` | Peer expert tiering | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) | — |

<sub>Stock clocks on PRO 6000 (`600 W`), PRO 4500, and 16 GB (`180 W`); RTX 5090 `450 W` cap (`600 W` default); DGX Spark `2,200 MHz` GPU clock cap. Full per-workload tables, caveats & disclosures in **[`BENCHMARKS.md`](BENCHMARKS.md)**.</sub>

---

## Quick Start

```bash
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git && cd Qwen4-Basalt-NVFP4
./scripts/install.sh --download-weights     # builds the pinned engine & downloads Pack B-Q6K (~46 GB)
./tools/start.sh --tier <tier> --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt
```

`install.sh` auto-detects your GPU, reuses local packs if present, and prints the exact `tools/start.sh` command for your card (`127.0.0.1:8080`).  
Using a coding agent? Point it at [`AGENTS.md`](AGENTS.md) or grab the copy-paste setup prompt in [`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md).

---

## Verify Locally (`aktor-verify`)

While the server is up, run one offline command to write a SHA-256 sealed `receipt.json` and `receipt.png` card:

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify   --url http://127.0.0.1:8080/v1 --recipe ./aktor.json   --weights ./weights/Qwen4-35B-A3B-NVFP4.basalt   --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
```

---

## Documentation & Files

| Document | Contents |
|---|---|
| **[`BENCHMARKS.md`](BENCHMARKS.md)** | Full per-workload tables (`prose / code / conv / structured`), banner provenance, clock/power disclosures, MTP vs DFlash2 breakdown, historical RC1–RC5 notes & hygiene rules |
| **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** | Copy-paste coding-agent prompt, manual 4-step build, Pack B-Q6K vs `85d2c8607e` caveats, safetensors conversion, and per-card launch recipes |
| **[`AGENTS.md`](AGENTS.md)** | Short deterministic checklist for coding agents |
| **[`ENGINE_PIN.json`](ENGINE_PIN.json)** | Machine-readable pinned engine branches, commits, pack SHA-256s & verified metrics |
| **[`receipts/`](receipts/)** | Raw benchmark receipts, greedy parity logs & NVML telemetry per card |
| **[`configs/`](configs/)** · **[`scripts/`](scripts/)** · **[`tools/`](tools/)** | Per-card TOML presets, installer, preview-banner updater, and multi-tier launcher |

---

## Credits & License

Built by equal co-authors **Lasse** and **Niklas Lenz** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)), building directly on [`jesdga95/basalt`](https://github.com/jesdga95/basalt), [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4), [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), and [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab). See [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE) (Apache-2.0 for recipes & receipts).
