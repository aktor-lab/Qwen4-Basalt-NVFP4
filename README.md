# Qwen4-35B-A3B NVFP4 on Basalt (NVIDIA Blackwell `sm_120` & `sm_121`)

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)**

Reproducible, stock-clock, bit-exact greedy parity-verified recipes for serving **Qwen4-35B-A3B NVFP4** on **Basalt** across five NVIDIA Blackwell tiers — from a 16 GB consumer card (`RTX 5060 Ti`) and 32 GB workstation/flagship GPUs (`RTX PRO 4500`, `RTX 5090`) to 96 GB workstation (`RTX PRO 6000`) and 121 GiB unified-memory Arm64 (`DGX Spark GB10`).

---

## Verified 5-Card Benchmark Summary (Stock Clocks, Bit-Exact Greedy Parity)

All results below are measured on **stock factory clocks** (`0 MHz` OC offsets), cold engine launches, exact token-ID prompt depths, `--prompt-cache 0`, `--answer-room 0` (HTTP), and **100% bit-exact greedy token-ID parity** against pinned control `9e738488`.

| GPU Tier | VRAM / Arch | Public Engine Branch / Commit | Speculative Mode & Placement | 8K `c=1` Decode | 8K `c=4` / `c=8` Agg | Long-Context `c=1` | Peak Memory | Parity & Receipt |
|---|---|---|---|---:|---:|---|---:|---|
| **RTX 5090 32 GB** | 32 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`8e28b41e`](https://github.com/Maxrio9/basalt/commit/8e28b41efd3ec84ef41bb6021ce8e6968640b859)) | DFlash2 (`df2_max_t=8,df2_solo_policy=0`), `10,240/10,240` resident, `--kv int8`, `--ple-io ram` / `direct` | **428.55 tok/s** (`ram+int8`) · **426.25 tok/s** (`direct+int8`, `1.737x` vs plain `245.37`) · **810.04 tok/s** native structured | **402.20** (`c=4`) / **434.67** (`c=8`) tok/s | **64K:** `425.48` (`c=1`) / `393.72` (`max_running=4`) · **512K:** `335.41 tok/s` (`1.547x` vs plain `216.85`) | 21.3 GiB (8K) · 26.5 GiB (512K) | 18/18 `512/512` bit-exact · [Receipt](receipts/rtx5090-dflash2-wave4-20261204/RESULTS.md) |
| **RTX PRO 6000 96 GB** | 96 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4-pro6000`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-pro6000) ([`66b9a36b`](https://github.com/Maxrio9/basalt/commit/66b9a36b0a99a67eab892b5ebb6312f1de739c0c)) | DFlash2 (`df2_max_t=8`), `10,240/10,240` resident, `--kv fp16`, `--ple-io ram` | **387.86 tok/s** (`342.65` code / `427.25–428.72` prose / `393.69` struct; prefill `19,741 tok/s`) | **428.7** (`c=4`) / **476.48–478.33** (`c=8`) tok/s | Full 96 GB headroom (`21.7 GiB` peak at 8K) | 21.7 GiB (8K) | 6/6 control + same-bin bit-exact · [Receipt](receipts/rtxpro6000-wave3-20261204/RESULTS.md) |
| **RTX PRO 4500 32 GB** | 32 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`8e28b41e`](https://github.com/Maxrio9/basalt/commit/8e28b41efd3ec84ef41bb6021ce8e6968640b859)) | DFlash2 (`df2_max_t=8`/`16`), `10,240/10,240` resident, `--kv int8`, `--ple-io direct` (`<=27 GiB` desktop cap) | **272.21 tok/s** (`t=16`) · **269.51 tok/s** (`t=8`) · **260.65 tok/s** (`+32.0%` vs MTP `197.40`) | **403.80 tok/s** (`c=4` decode, `t=8`, `+20.5%` vs plain `335.14`) | **32K:** `273.81 tok/s` (`c=1`, `+36.0%` vs MTP `201.30`) · `377.82 tok/s` (`c=4` decode) | 24.6 GiB (8K) · 26.3 GiB (32K `c=4`) | 100% bit-exact (`512/512` `c=1`/`c=4`, `384/384` 8K/32K) · [Receipt](receipts/rtx-pro-4500-dflash2-wave4-20261204/README.md) |
| **DGX Spark GB10 121 GiB** | 121 GiB LPDDR5X (`sm_121`) | [`qwen4-nvfp4-gb10`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-gb10) ([`00ca40e3`](https://github.com/Maxrio9/basalt/commit/00ca40e3284a2ac154be54e4372f59e453b245ce)) | Full-graph DFlash2, `10,240/10,240` resident, zero-copy `--ple-io mapped`, `df2_busy_slots=8` | **87.92 tok/s** mean (`--max-running 1`: `86.44` code / `91.75` prose / `85.58` struct, `+41.5%` vs plain `62.13`) · **84.33 tok/s** (`--max-running 8`) | **85.61** (`c=4`) / **100.24** (`c=8`) tok/s | **32K:** `91.77 tok/s` (`+48.5%` vs plain, `64.89 GiB` free) · **128K:** `79.89 tok/s` (`+35.2%`, `57.14 GiB` free) | `<=44.3 W` · `>=57.1 GiB` free | 6/6 bit-exact (`384/384`, `512/512`, `1,024/1,024`) · [Receipt](receipts/spark1-sm121-opt-20261204/RESULTS.md) |
| **RTX 5060 Ti 16 GB** | 16 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4-opt-candidates`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-opt-candidates) ([`9e738488`](https://github.com/Maxrio9/basalt/commit/9e73848824f1dee1f1fdd4bbc0feed39036e488d)) | Built-in **MTP (`--spec 8`)**, `--mmap-experts`, `--kv int8 --kv-resident 0`, `--ple-io direct`, `5,600–7,000` cached slots | **82.36–142.69 tok/s** MTP (`70.10–73.74` plain, `400`-tok cold runs) | **128.88–135.88 tok/s** (`c=4` MTP, `113.42–123.59` plain) | **32K:** `82.61–139.20 tok/s` (`c=1`), `115.94–133.60` (`c=4`) · **128K:** `103.12 tok/s` MTP (`64.50` plain) | `<=14.4 GiB` (`14,766 MiB` max) | `384/384` plain bit-exact · [Receipt](receipts/rtx5060ti-16gb-interactive-20261204/RESULTS.md) |

> [!NOTE]
> **16 GB DFlash2 status:** On 16 GB partial-residency (`--mmap-experts`), built-in MTP (`--spec 8`) and plain (`--spec 0`) on [`9e738488`](https://github.com/Maxrio9/basalt/commit/9e73848824f1dee1f1fdd4bbc0feed39036e488d) are the verified production recipes. DFlash2 on 16 GB partial residency is held in [`receipts/rtx5060ti-16gb-dflash2-20261204/RESULTS.md`](receipts/rtx5060ti-16gb-dflash2-20261204/RESULTS.md) pending partial-residency greedy parity and CPU-expert batched `df2_max_t=16` fixes.

---

## Upstream Credits & References

This work builds directly on the open-source ecosystem and would not exist without:

- **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** and PR **[`#1263`](https://github.com/jesdga95/basalt/pull/1263)** (`qwen4-35b`) — upstream Qwen4-35B-A3B engine architecture and Blackwell kernel foundations:
  - `14ce5c12` — 2048-wide `hc_fused_read`
  - `828a8296` / `a9e55be2` — GDN fused window & mid-chain
  - `f6f13abe` — split recurrence
  - `fafc1e01` / `5612f23a` — wide `bf16` / `Q6_K`
  - `82e932df` — side-by-side `hc` tiles
  - `b26f3a34` — DFlash2 base integration
  - `57b47a91` / `053c9b92` — MTP draft vocabulary support
  - Upstream tiktoken tokenizer, vision, and chat protocol support
- **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** — base model architecture and weights
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — DFlash2 speculative drafter weights (`754 MiB`)
- **Public engine fork ([`Maxrio9/basalt`](https://github.com/Maxrio9/basalt)):**
  - [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`8e28b41e`](https://github.com/Maxrio9/basalt/commit/8e28b41efd3ec84ef41bb6021ce8e6968640b859)) — primary `sm_120` DFlash2 champion (RTX 5090 & RTX PRO 4500)
  - [`qwen4-nvfp4-pro6000`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-pro6000) ([`66b9a36b`](https://github.com/Maxrio9/basalt/commit/66b9a36b0a99a67eab892b5ebb6312f1de739c0c)) — RTX PRO 6000 96 GB `fp16` champion
  - [`qwen4-nvfp4-gb10`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-gb10) ([`00ca40e3`](https://github.com/Maxrio9/basalt/commit/00ca40e3284a2ac154be54e4372f59e453b245ce)) — DGX Spark GB10 `sm_121` champion
  - [`qwen4-nvfp4-opt-candidates`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-opt-candidates) ([`9e738488`](https://github.com/Maxrio9/basalt/commit/9e73848824f1dee1f1fdd4bbc0feed39036e488d)) — pinned parity control & 16 GB RTX 5060 Ti MTP recipe

---

## Quick Start (`tools/start.sh`)

Use [`tools/start.sh`](tools/start.sh) to launch with verified per-card flags (use `--dry-run` first to inspect the exact command):

```bash
# RTX 5090 32 GB (direct PLE + INT8 KV + DFlash2)
./tools/start.sh --tier 32gb-5090 \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2

# RTX PRO 6000 96 GB (RAM PLE + FP16 KV + DFlash2)
./tools/start.sh --tier 96gb \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2

# RTX PRO 4500 32 GB Workstation (direct PLE + INT8 KV + DFlash2, desktop VRAM reserve)
./tools/start.sh --tier 32gb-pro4500 \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2

# DGX Spark GB10 121 GiB (zero-copy mapped PLE + full-graph DFlash2)
./tools/start.sh --tier spark \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2

# RTX 5060 Ti 16 GB (direct PLE + INT8 KV + mmap experts + built-in MTP)
./tools/start.sh --tier 16gb \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt
```

---

## Copy-Pasteable Per-Card Launch Recipes

### 1. RTX 5090 32 GB (`sm_120`)

**8K / 64K unified low-VRAM (`direct + int8`, `426.25 tok/s` `c=1`, `434.22 tok/s` `c=8`):**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
basalt serve Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --resident-experts --kv int8 --ple-io direct \
  --spec 8 --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --exp df2_max_t=8,df2_solo_policy=0 \
  --max-context 8704 --max-running 8 --prompt-cache 0
```
*(Swap `--ple-io direct` to `--ple-io ram` for peak `428.55 tok/s` 8K `c=1`. For **512K** context on 32 GB at `335.41 tok/s` / `26.5 GiB` peak, set `--max-context 524288 --max-running 1 --kv-resident 0`.)*

### 2. RTX PRO 6000 Blackwell 96 GB (`sm_120`)

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
basalt serve Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --resident-experts --kv fp16 --ple-io ram \
  --spec 8 --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --exp df2_max_t=8 \
  --max-context 8704 --max-running 8 --prompt-cache 0
```

### 3. RTX PRO 4500 Blackwell 32 GB Workstation (`sm_120`)

Keeps board VRAM `<= 27 GiB` so desktop sessions stay responsive while holding all `10,240/10,240` experts resident:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
basalt serve Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --resident-experts --kv int8 --ple-io direct \
  --vram-reserve-mib 6200 --ram-reserve-mib 4096 \
  --spec 8 --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --exp df2_max_t=8 \
  --max-context 33024 --max-running 4 --prompt-cache 0
```

### 4. DGX Spark GB10 121 GiB (`sm_121`, `aarch64`)

Uses zero-copy unified-memory PLE (`--ple-io mapped`) and full-graph DFlash2:
```bash
basalt serve Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --ple-io mapped --expert-cache 10240 --vram-elastic \
  --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 \
  --spec 8 --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --max-context 8704 --max-running 8
```
*(Use `--max-running 1` for solo interactive `87.92 tok/s` mean; supports up to `131,072` context with `>= 57.1 GiB` host `MemAvailable`.)*

### 5. RTX 5060 Ti 16 GB (`sm_120`)

Real 16 GB VRAM with memory-mapped partial expert residency and deterministic `--kv-resident 0`:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
basalt serve Qwen4-35B-A3B-NVFP4.basalt \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --mmap-experts --kv int8 --kv-resident 0 --ple-io direct \
  --expert-cache 6400 --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 \
  --vram-reserve-mib 1024 --ram-reserve-mib 6144 --checkpoint-pool-mib 0 \
  --prompt-cache 0 --spec 8 --max-context 8704 --max-running 1
```
*(For 32K `c=1` MTP use `--expert-cache 6000 --max-context 33280`; for 128K `c=1` MTP use `--expert-cache 5700 --max-context 131072`; for `c=4` MTP use `--expert-cache 5600 --max-running 4`.)*

---

## Build Instructions

Requires CUDA Toolkit 13.x (`nvcc`), CMake `>= 3.24`, Ninja, and a C++20 compiler.

### Discrete Blackwell (`sm_120`, `x86_64` — RTX 5090 / PRO 4500 / PRO 6000 / 5060 Ti)

```bash
# Primary sm_120 DFlash2 champion (RTX 5090 / RTX PRO 4500): -b qwen4-nvfp4
# RTX PRO 6000 96 GB fp16 champion:                          -b qwen4-nvfp4-pro6000
# RTX 5060 Ti 16 GB MTP control:                             -b qwen4-nvfp4-opt-candidates
git clone -b qwen4-nvfp4 https://github.com/Maxrio9/basalt.git
cd basalt
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=ON
cmake --build build --target basalt
```

### NVIDIA DGX Spark GB10 (`sm_121`, `aarch64`)

```bash
git clone -b qwen4-nvfp4-gb10 https://github.com/Maxrio9/basalt.git
cd basalt
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBASALT_MODELS=qwen4exp \
  -DBUILD_TESTING=ON
cmake --build build --target basalt
```

---

## Benchmark & Verification Hygiene

### HTTP `--answer-room 0` Hygiene

Basalt's OpenAI-compatible HTTP wrapper (`serve.server`) defaults to `--answer-room auto`. On 400-token reasoning completions with `--prompt-cache 0`, `--answer-room auto` triggers a `200`-token thinking cutoff mid-stream and forces a full `~8,392`-token re-prefill per request, distorting both TTFT and decode tok/s. Always pass **`--answer-room 0`** to `serve.server` when running HTTP benchmarks, and verify no `--decode-timing` or `--profile` instrumentation is active on timed arms.

### Stock Clocks & Bit-Exact Greedy Parity Rules

Every recipe promoted into this repository must satisfy:
1. **Stock factory clocks:** `0 MHz` core/memory overclock offsets, factory power limit (disclosed per card in receipts), and NVML telemetry recorded across timed arms.
2. **Bit-exact greedy token-ID parity (`temperature = 0`):** Every promoted engine build must match **100% of raw greedy token IDs** against both pinned control `9e738488` and its own `--spec 0` plain baseline across serial (`c=1`) and concurrent (`c=4` / `c=8`) fixtures at full residency (`10,240/10,240` slots), plus deterministic low-cache checks where applicable.
3. **Cold matched A/B/A or A/B/B/A brackets:** Candidate speedups are only promoted when they beat both flanking control legs outside run-to-run drift.
4. **Clean-release separation:** Only reproducible configs, pinned engine references, SHA-256 checksums, and independently verified receipts belong in this repository. Private quantization internals and calibration datasets stay strictly in private lab repositories.

---

## Repository Layout

- [`configs/`](configs/) — Per-card TOML/shell launch presets and expert profile (`configs/profiles/qwen4exp-40x256.prof`)
- [`receipts/`](receipts/) — Verified speed receipts, greedy parity IDs, and NVML telemetry per card
- [`tools/`](tools/) — [`start.sh`](tools/start.sh) multi-tier launcher
- [`patches/`](patches/) — Pointers to upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt) commits
- [`gate_pass.json`](gate_pass.json) — Machine-readable verification gate manifest for `promote_release.py`
