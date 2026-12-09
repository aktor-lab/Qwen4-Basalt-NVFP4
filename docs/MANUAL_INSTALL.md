# Manual Install, Coding-Agent Prompt & Per-Card Launch Recipes

← Back to [`README.md`](../README.md) · Full benchmarks: [`BENCHMARKS.md`](../BENCHMARKS.md) · Agent checklist: [`AGENTS.md`](../AGENTS.md)

> [!IMPORTANT]
> **Requirement:** Basalt is built specifically for **NVIDIA Blackwell (`sm_120` / `sm_121`) + CUDA Toolkit 13.0+** (CMake 3.24+, Ninja, GCC 13+ on Linux or VS 2022 on Windows, Python 3.10+). Pre-Blackwell Ampere, Ada, and Hopper GPUs are not supported by Basalt.


---

## Install & Run with Your Coding Agent (Fail-Safe Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode** — it checks your GPU first, builds the right branch (RC3 `63b439c9` on RTX 5090, `27d7d9038` on PRO 4000–5000, RC5 `a012d6df` on PRO 6000, `ea100a1e` (`6278d542` + two serve fixes) on 16 GB cards, `a771a29d0` on DGX Spark GB10), reuses local weights (an existing pack is **never** re-downloaded) or downloads the default ready-to-run bundled-DFlash2 `.basalt` pack **Pack B-Q6K** (`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4` @ `9425d7907248e95455ed4d54334e140411709d3d`, no conversion, no separate drafter download), launches the server, and runs a live smoke test:

```text
Set up and run Qwen4-35B-A3B NVFP4 on Basalt locally using https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.
Follow every step in order and stop immediately with the exact error if any preflight or check fails — do NOT guess or improvise workarounds.

Safety guardrails (strict):
- NEVER modify system NVIDIA drivers or the CUDA toolkit.
- NEVER run sudo without asking me first.
- NEVER kill unrelated GPU processes.
- Keep all files inside a clean workspace directory (e.g. ./qwen4-basalt).

Step 1 — Hardware, CUDA & disk preflight (run first):
- Run:
  nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
  nvcc --version
  cmake --version
  df -h .
  free -h
- If compute_cap < 12.0 or CUDA < 13.0, STOP immediately and explain that Basalt requires an NVIDIA Blackwell GPU (sm_120 / sm_121) and CUDA 13.0+.
- Verify >= 48 GB free disk space for the prebuilt `.basalt` pack fast-path (>= 90 GB if falling back to safetensors + convert.py), and >= 24 GB host RAM for 16 GB offload tiers. If insufficient, STOP and ask me before downloading. (Skip the disk check if a `Qwen4-35B-A3B-NVFP4.basalt` pack already exists — it will be reused.)

Step 2 — Auto-select the exact branch, CUDA arch, and launcher tier:
- compute_cap 12.1 (DGX Spark GB10 / N1X): branch=qwen4-nvfp4-gb10 (commit a771a29d018bdb3bd4368e6fc43c1803eabe05c6), arch=121, tier=spark, pack=Pack B-Q6K (abb82cb5...; or reuse existing 85d2c8607e), need_external_dflash2=no (tools/start.sh --tier spark stays exact FP32 by default and passes explicit --spec 8 --drafter dflash2-nvfp4 for the pack's bundled drafter; an existing legacy 4c3f4dbf3b pack still uses external --dflash2)
- compute_cap 12.0 and VRAM >= 80 GB (RTX PRO 6000): branch=qwen4-nvfp4-pro6000 (commit a012d6dfaec1a16a9a575a8881839817410976f0), arch=120, tier=96gb, pack=Pack B-Q6K (or reuse existing 85d2c8607e) (RC5 with hc_fused_batched=1 + dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32 + dense_tc_mtile_smem_x=1 + native_q80_unmasked_mma=1 + 5 M-RoPE / slot_read fixes; wired automatically by tools/start.sh --tier 96gb)
- compute_cap 12.0, VRAM 28-48 GB and GPU name containing "RTX 5090" (not "Laptop"): branch=qwen4-nvfp4-rtx5090 (commit 63b439c998e2352d31b1dd4d4dc399c2fe787dc2), arch=120, tier=32gb-5090, pack=Pack B-Q6K (or reuse existing 85d2c8607e; if this GPU drives an active desktop display, use the next line's branch, commit and tier=32gb-pro4500 instead: 63b439c9 / 96d5198d was gated with the 32gb-5090 flags only)
- compute_cap 12.0 and VRAM 28-48 GB, any other card (RTX PRO 4000 / 4500 / 5000): branch=qwen4-nvfp4 (commit 27d7d90383c350ab598746ae51d5883fa499289a), arch=120, tier=32gb-5090 (use tier=32gb-pro4500 if this GPU is driving an active desktop display), pack=Pack B-Q6K (or reuse existing 85d2c8607e)
- compute_cap 12.0 and VRAM 15-24 GB (RTX 5060 Ti / 5070 Ti / 5080): branch=qwen4-nvfp4-opt-candidates (commit ea100a1e3f91d6953ff09ce275ee7a2ed47f1c75 = 6278d542 + two serve fixes), arch=120, tier=16gb, pack=Pack B-Q6K (or reuse existing 85d2c8607e), expert profile configs/profiles/qwen4exp-40x256-16gb.prof (ac2ea854; tools/start.sh picks it on --tier 16gb) (default MTP recipe serves up to 128K; `--mode dflash2` is the 8K recipe. Speeds for this exact setup on 85d2c8607e are in receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md; quote them per workload and per metric, never as one number. Pack B-Q6K passed a 16 GB fit check on ea100a1e with no ABBA/qualify run)
- On the 32gb-5090, 32gb-pro4500, 96gb, and spark tiers, a bundled-DF2 pack (Pack B-Q6K or 85d2c8607e) uses the pack's bundled `dflash2-nvfp4` drafter, so NO external drafter is needed (need_external_dflash2=no) unless an existing legacy 4c3f4dbf3b pack is reused (see Step 4).
- The 16gb tier is pinned to ea100a1e (6278d542 + two serve fixes), which does NOT have that auto-default (d3ddafb4's auto-DF2 was not exact on the 16 GB bundled pack, so 16 GB was re-pinned). Its default MTP recipe needs no drafter; for the 8K DFlash2 recipe pass `--dflash2 <RadixArk--Qwen4-35B-A3B-Dflash2 dir>` as in section 5 (need_external_dflash2=yes for `--mode dflash2`).

Step 3 — Clone & build Maxrio9/basalt:
- git clone -b <branch> https://github.com/Maxrio9/basalt.git
- cd basalt
- git checkout <commit> and verify `git rev-parse HEAD` equals the 40-char commit from Step 2 (STOP on mismatch).
- Install Python deps in a venv (pip install -r requirements.txt huggingface_hub)
- Configure & build:
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=<arch> -DBASALT_MODELS=qwen4exp
  cmake --build build --target basalt -j "$(nproc --ignore=2)"
- Verify bin/basalt exists and bin/basalt --help exits 0.

Step 4 — Discover existing local weights FIRST, then download ONLY what is missing (prebuilt pack fast-path):
- Before downloading anything from Hugging Face, search the machine for existing weights, drafters, or `.basalt` packs across:
  `~/.cache/huggingface/hub`, `$HF_HOME/hub`, `~/models`, `/data`, `/mnt`, and the current directory (or ask me where my local models live).
- Specifically check for:
  1. An existing `Qwen4-35B-A3B-NVFP4.basalt` pack (~42-43 GiB). Identify it by exact byte size (`stat -c %s`):
     - 46176596756 bytes = default bundled-DFlash2 Pack B-Q6K (sha256 abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48): reuse it directly (never re-download). On 32gb-5090 / 32gb-pro4500 / 96gb / spark launch WITHOUT `--dflash2` (tools/start.sh uses bundled `dflash2-nvfp4`); on 16gb (ea100a1e) pass `--dflash2 <dir>` for `--mode dflash2`.
     - 46176601478 bytes = older bundled-DFlash2 pack 85d2c8607e (sha256 40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9), 45373384493 bytes = legacy pack 4c3f4dbf3b (sha256 1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625), or any other size (self-converted): STOP and tell me that these updated recipes default to a newer, more accurate NVFP4 pack (Pack B-Q6K, pooled KLD 0.0686 vs 0.0879 baseline), that my existing older pack continues working with these updated engines if I prefer to keep it, and that upgrading to Pack B-Q6K is advised for higher accuracy. Ask me whether I want to download Pack B-Q6K (46.2 GB) now or keep my existing pack. Do NOT download 46 GB or overwrite my existing pack without my answer. If I keep 85d2c8607e, launch it identically to Pack B-Q6K; if I keep 4c3f4dbf3b or a self-converted pack, reuse or fetch only the ~754 MiB `RadixArk/Qwen4-35B-A3B-Dflash2` directory and pass `--dflash2 <dir>` (bit-exact with the bundled section, `3,840/3,840` tokens).
  2. Existing `Enntity/Qwen4-35B-A3B-NVFP4` (preferred for Pack B-Q6K, with `--dense-from Qwen/Qwen4-35B-A3B`) or `RadixArk/Qwen4-35B-A3B-NVFP4` safetensors — if found locally, convert directly into `./models/Qwen4-35B-A3B-NVFP4.basalt` instead of downloading anything.
  3. An existing `RadixArk/Qwen4-35B-A3B-Dflash2` drafter directory (~754 MiB) — reuse it whenever an external drafter is needed (legacy/self-converted pack, or 16 GB `--mode dflash2`).
- If neither a `.basalt` pack nor local safetensors exist, download the default prebuilt pack Pack B-Q6K (RECOMMENDED fast-path, skips convert.py entirely; DFlash2 is bundled inside it):
  hf download aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4 Qwen4-35B-A3B-NVFP4.basalt --revision 9425d7907248e95455ed4d54334e140411709d3d --local-dir ./models
  echo "abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48  ./models/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c -
  (46,176,596,756 bytes / ~43.0 GiB. Enntity/Qwen4-35B-A3B-NVFP4 experts & Qwen/Qwen4-35B-A3B BF16 dense spine are Apache-2.0; bundled RadixArk DFlash2 omits a licence tag — see NOTICE. Alternative: `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e`, sha256 40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9. If sha256sum fails, delete the file, re-download once, and STOP if it fails again.)
- Fallback ONLY if the prebuilt pack is unavailable or I ask for it: download `Enntity/Qwen4-35B-A3B-NVFP4` (`--revision 1b897f6298f069b4c738eed6fb00499cdb82ea90`) and `Qwen/Qwen4-35B-A3B` (BF16 dense spine) and convert from inside the basalt repo:
  python3 tools/convert/convert.py \
    --checkpoint ./models/Enntity--Qwen4-35B-A3B-NVFP4 \
    --dense-from ./models/Qwen--Qwen4-35B-A3B \
    --out ./models/Qwen4-35B-A3B-NVFP4.basalt \
    --workers "$(nproc --ignore=2)" --force
- External DFlash2 drafter ONLY when `need_external_dflash2=yes` (`16gb --mode dflash2`, or a reused legacy 4c3f4dbf3b / self-converted pack; `spark` on `a771a29d0` uses the bundled drafter via explicit `--drafter dflash2-nvfp4`) and not already present: `hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/RadixArk--Qwen4-35B-A3B-Dflash2`
- Verify the resolved `.basalt` pack exists and is ~42-43 GiB. (`scripts/install.sh --download-weights` in the recipes repo applies all of these rules automatically.)

Step 5 — Clone recipes, dry-run, launch & smoke test:
- git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git
- Run dry-run first and inspect the resolved command:
  ./Qwen4-Basalt-NVFP4/tools/start.sh --tier <tier> --basalt-bin ./basalt/bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt [--dflash2 "$PWD/models/RadixArk--Qwen4-35B-A3B-Dflash2"  # only if need_external_dflash2=yes; use an absolute path (start.sh also makes it absolute) because basalt serve changes into its install root] --host 127.0.0.1 --port 8080 --dry-run
  (start.sh detects the pack by size: bundled Pack B-Q6K or 85d2c8607e -> no --dflash2 on sm_120 and spark; legacy 4c3f4dbf3b -> auto-discovers ./models/RadixArk--Qwen4-35B-A3B-Dflash2 and prints a zero-redownload notice.)
- Start the server on 127.0.0.1:8080, poll http://127.0.0.1:8080/v1/models until ready, then send a real /v1/chat/completions smoke test ("Write a 2-sentence summary of why NVFP4 works well on NVIDIA Blackwell.").
- Report back: measured decode tok/s, GPU VRAM used (nvidia-smi), live API URL (http://127.0.0.1:8080/v1), and the exact one-line restart command.

Step 6 — Verify with aktor-verify (final step):
- With the server still running, run: uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify --url http://127.0.0.1:8080/v1 --recipe ./Qwen4-Basalt-NVFP4/aktor.json --weights ./models/Qwen4-35B-A3B-NVFP4.basalt --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes (`./basalt` is your Basalt checkout; adjust the path)
- Exit 0: report success and show the receipt.png path. Exit 2 or 3: do NOT report success; show the receipt and the failing check. Exit 1: show the error.
```

---

---

## 4-Step Manual Install, Download & Run

### 1. Build Basalt

Requires **CUDA Toolkit 13.0+**, CMake `>= 3.24`, Ninja, GCC 13+ (Linux) or VS 2022 (Windows), and Python 3.10+.

```bash
# Pick the branch for your GPU:
#   RTX 5090 (sm_120):                -b qwen4-nvfp4-rtx5090    -DCMAKE_CUDA_ARCHITECTURES=120
#   RTX PRO 4000/4500/5000 (sm_120):  -b qwen4-nvfp4            -DCMAKE_CUDA_ARCHITECTURES=120
#   RTX PRO 6000 96 GB (sm_120):      -b qwen4-nvfp4-pro6000    -DCMAKE_CUDA_ARCHITECTURES=120
#   DGX Spark GB10 (sm_121):          -b qwen4-nvfp4-gb10       -DCMAKE_CUDA_ARCHITECTURES=121
#   RTX 5060 Ti 16 GB (sm_120):       -b qwen4-nvfp4-opt-candidates -DCMAKE_CUDA_ARCHITECTURES=120

# Pinned commit per branch (ENGINE_PIN.json is the source of truth):
#   qwen4-nvfp4 (PRO 4000/4500/5000):   27d7d90383c350ab598746ae51d5883fa499289a  (Unified RC2 + 5 M-RoPE / slot_read fixes)
#   qwen4-nvfp4-pro6000 (PRO 6000):     a012d6dfaec1a16a9a575a8881839817410976f0  (PRO 6000 RC5 + 5 M-RoPE / slot_read fixes)
#   qwen4-nvfp4-rtx5090 (RTX 5090):     63b439c998e2352d31b1dd4d4dc399c2fe787dc2  (RC3 96d5198d + 5 M-RoPE / slot_read fixes)
#   qwen4-nvfp4-opt-candidates (16 GB): ea100a1e3f91d6953ff09ce275ee7a2ed47f1c75  (RC2 stack + serve slot fixes, no auto-default)
#   qwen4-nvfp4-gb10 (DGX Spark GB10):  a771a29d018bdb3bd4368e6fc43c1803eabe05c6  (GB10 RC5 + Windows fseek64 fix + opt-in c>=8 fp16_scaled / c>=64 fp8_scaled)
BRANCH=qwen4-nvfp4                                   # set from the list above
COMMIT=27d7d90383c350ab598746ae51d5883fa499289a      # the pinned commit for $BRANCH
git clone -b "$BRANCH" https://github.com/Maxrio9/basalt.git
cd basalt
git checkout "$COMMIT"
test "$(git rev-parse HEAD)" = "$COMMIT" || { echo "HEAD does not match the pin for $BRANCH"; exit 1; }
pip install -r requirements.txt huggingface_hub
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DBASALT_MODELS=qwen4exp
cmake --build build --target basalt -j "$(nproc --ignore=2)"
# Output binary: bin/basalt
# The server needs the Python packages in requirements.txt (scripts/install.sh does this for you):
#   python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt   # run inside the basalt checkout
```

### 2. Download the Prebuilt `.basalt` Pack (Recommended Fast-Path)

Already have `Qwen4-35B-A3B-NVFP4.basalt` or safetensors locally? Reuse them (`scripts/install.sh` searches `~/.cache/huggingface/hub`, `$HF_HOME/hub`, `~/models`, `/data`, `/mnt` first, and **never** re-downloads an existing pack).

For fresh installs, the default prebuilt pack is **Pack B-Q6K** — **[`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4)** @ `9425d7907248e95455ed4d54334e140411709d3d`. It repacks [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) (`1b897f6298f069b4c738eed6fb00499cdb82ea90`, Apache-2.0) GPTQ NVFP4 routed experts with a `Q6_K` dense spine from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0) and bundles [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) as the `dflash2-nvfp4` pack section (ready to run, no conversion step, no separate drafter download):

```bash
hf download aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4 Qwen4-35B-A3B-NVFP4.basalt \
  --revision 9425d7907248e95455ed4d54334e140411709d3d --local-dir ./models
echo "abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48  ./models/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c -
# 46,176,596,756 bytes (46.2 GB / 43.0 GiB).
# On PRO 4000-5000 (27d7d9038), PRO 6000 (a012d6df), RTX 5090 (63b439c9), and DGX Spark GB10 (a771a29d0),
# tools/start.sh uses the bundled dflash2-nvfp4 drafter automatically (no --dflash2 flag needed).
# 16 GB cards (ea100a1e, no auto-default): the default MTP recipe needs no drafter; 8K DFlash2
# needs the external RadixArk drafter via --dflash2 <dir>.
```

> [!NOTE]
> **Component licences (`NOTICE`):** `Enntity/Qwen4-35B-A3B-NVFP4`, `Qwen/Qwen4-35B-A3B`, and this repository's recipes, scripts, receipts, and model cards are **Apache-2.0**. The bundled drafter source [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) omits a licence tag and `LICENSE` file (checked 2026-12-06); we do not claim it is Apache-2.0 and grant no licence to the drafter weights beyond what RadixArk grants.

> [!IMPORTANT]
> **Pack upgrade disclaimer (existing installs):** These updated recipes default to a **newer, more accurate NVFP4 pack — Pack B-Q6K** (`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`, pooled KLD **`0.0686`** vs **`0.0879`** baseline). Existing older packs (`85d2c8607e` and legacy `4c3f4dbf3b`) **continue working** with the updated engines and recipes if you prefer to keep them, though upgrading to Pack B-Q6K is **advised for higher accuracy**. When `scripts/install.sh` finds an older local pack, it prints this notice and asks interactively whether to download Pack B-Q6K (46.2 GB) or keep your existing pack (in non-interactive runs it keeps your existing pack untouched unless you pass `--upgrade-pack`; the Coding Agent prompt above likewise asks before downloading).

**Documented alternative pack:** **[`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)** @ `85d2c8607e` (`46,176,601,478` B, SHA-256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`, by Jesus Gulfo / `jesdga`) remains fully supported. Existing installs holding `85d2c8607e` or legacy `4c3f4dbf3b` can keep them with zero 46 GB re-download, or upgrade to Pack B-Q6K interactively or with `./scripts/install.sh --upgrade-pack`.

**Fresh install vs. upgrade:**

| What is on disk | What `scripts/install.sh` / `tools/start.sh` do |
|---|---|
| Nothing (fresh `sm_120` or `sm_121` install) | Download **only** Pack B-Q6K (`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4` @ `9425d7907248e95455ed4d54334e140411709d3d`, SHA-256 verified). On `32gb-*`, `96gb`, and `spark` (`a771a29d0`), bundled `dflash2-nvfp4` is used automatically; `RadixArk/Qwen4-35B-A3B-Dflash2` is **not** downloaded. On `16gb` (`ea100a1e`), the default MTP recipe needs no drafter; 8K DFlash2 needs `--dflash2 <dir>`. |
| Default Pack B-Q6K (`46,176,596,756` B, SHA-256 `abb82cb5…ed48`) | Reused silently as-is; launched without `--dflash2` on `32gb-*`, `96gb`, and `spark` (`a771a29d0` passes `--spec 8 --drafter dflash2-nvfp4`; explicit `--dflash2 <dir>` override still works). On `16gb` (`ea100a1e`) pass `--dflash2 <dir>` for DFlash2. |
| Older bundled pack `85d2c8607e` (`46,176,601,478` B, SHA-256 `40f7b2c0…53dee9`) | **Continues working; upgrade to Pack B-Q6K advised for higher accuracy.** Interactive `scripts/install.sh` asks whether to download Pack B-Q6K or keep `85d2c8607e`; non-interactive runs keep `85d2c8607e` untouched unless `--upgrade-pack` is passed. Launches identically to Pack B-Q6K if kept. |
| Legacy pack `4c3f4dbf3b` (`45,373,384,493` B, SHA-256 `1352133c…e41d625`) + external RadixArk DFlash2 | **Continues working; upgrade to Pack B-Q6K advised for higher accuracy.** Interactive `scripts/install.sh` asks whether to download Pack B-Q6K or keep `4c3f4dbf3b`; non-interactive runs keep `4c3f4dbf3b` untouched unless `--upgrade-pack` is passed. If kept, the external drafter dir is detected (or only the `~754 MiB` drafter is fetched) and wired via `--dflash2 <dir>` (including on `spark`), bit-exact with the bundled section (`11/11` rows, `3,840/3,840` tokens, [receipt](../receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)). |

Pack detection is an instant exact-size check; add `scripts/install.sh --verify-pack` for a full SHA-256 (cached in `<weights-dir>/.pack-sha256-cache`). Alternative (`85d2c8607e`) and legacy (`4c3f4dbf3b`) packs for reference:

```bash
# Documented alternative bundled-DF2 pack (jesdga/Qwen4-35B-A3B-Basalt @ 85d2c8607e):
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt \
  --revision 85d2c8607e --local-dir ./models
echo "40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9  ./models/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c -

# Legacy pack (4c3f4dbf3b, no bundled DFlash2 section):
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt \
  --revision 4c3f4dbf3b --local-dir ./models
echo "1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625  ./models/Qwen4-35B-A3B-NVFP4.basalt" | sha256sum -c -
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/RadixArk--Qwen4-35B-A3B-Dflash2   # ~754 MiB
```

#### Pack B-Q6K vs `85d2c8607e`: Verified Per-Workload Results & Caveats

We report per-workload numbers (`prose` / `code` / `conv` / `structured`), not composite averages:

- **Pooled KL vs BF16 (`34,884` rows, 96 conversations, RC2 `9bb44325`, `fp16` KV, `spec 0`, `max_context 1024`):** Pack B-Q6K **0.0686** (top-1 `93.51%`) vs `85d2c8607e` **0.0879** (top-1 `92.66%`). Pooled KL only — no per-workload KL breakdown was computed.
- **RTX PRO 6000 96 GB ([receipt](../receipts/rtxpro6000-bq6k-default-pack-qualify-20261206/RESULTS.md)):** compared on RC3 `96d5198d` (`qwen4-nvfp4-pro6000` remains pinned at `d3ddafb4`), stock `600 W` clocks. Parity **896/896 `div=0`** all modes, coding **12/12**, long-ctx **18/18**, soak `c=8` 32K 600 s **0 err** (`363` ok, `1,089/1,089` needles), plain decode gate **PASS** (all 12 cells within `±1.6%`). Bundled DF2 gains: `prose c=1 +12.46%` stream (`610.53` vs `542.88`), `prose c=4 +2.10%` stream, `code c=1 +5.94%` stream / `+3.55%` E2E, `conv c=1 +3.05%` E2E. **Slower DF2 cells disclosed:** `structured c=1` **`-7.06%`** stream / **`-4.38%`** E2E, `structured c=4` `-1.01%` stream / `-0.64%` E2E, `code c=8` `-0.68%` stream / `-0.90%` E2E, `prose c=8` `-1.08%` stream / **`-2.20%`** E2E, and `conv c=1` / `c=4` `-1.90%` / `-2.01%` stream.
- **RTX PRO 4500 32 GB ([receipt](../receipts/rtxpro4500-bq6k-default-pack-abba-20261206/RESULTS.md)):** one-session ABBA vs `85d2c8607e` on RC3 `96d5198d` (binary `1f38a7b0`; `qwen4-nvfp4` remains pinned at `d3ddafb4`), stock `200 W` clocks, speed runs at `--max-running 8 --context 8704`. Pack B-Q6K `>=` baseline in **45/48 cells** (all DF2 cells `-0.24%` to `+15.17%`). **Slower cell disclosed:** `plain prose c=4` **`-1.37%` stream / `-0.89%` E2E** (not on default DF2 path, where `prose c=4` is `+7.53%` stream / `+3.52%` E2E). Parity `896/896`, long-ctx `12/12`, 31K soak `c=4` 300 s `0 err`.
- **DGX Spark GB10 121 GiB ([receipt](../receipts/gb10-bq6k-bundled-df2-verify-20261206/RESULTS.md)):** `cea5baa9` with bundled `dflash2-nvfp4`, `--profile iterate` (ABBA + reversed retry), **no `2,200 MHz` GPU clock limit configured** (`board.csv` peak `2,190 MHz`), parity **560/560 `div=0`**. `c=1` stream vs `85d2c8607e`: `prose` **`+11.3%`**, `code` **`+2.21%`**. `c=4` cells were order-unstable / low-confidence.
- **RTX 5060 Ti 16 GB (`ea100a1e`):** fit check **PASS** (`14,018 / 16,311 MiB` VRAM, `1,833 MiB` free; 1 short greedy MTP request `--spec 8 --drafter mtp` returned HTTP 200, `64` tokens at `31.1 tok/s`). No ABBA, soak, or qualify run was performed on Pack B-Q6K on 16 GB.
- **RTX 5090 32 GB (`63b439c9`, [receipt](../receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md)):** cold ABBA vs `85d2c8607e` on pinned `63b439c9` (`--tier 32gb-5090`, 8K, `max_tokens=256`, `450 W` power limit / `600 W` stock default). Exact greedy parity **`896/896` wire (`0/14` div) + `12/12` HTTP**. **Faster on B-Q6K:** `prose c=1` **`+8.21%`** stream (`585.25` vs `540.83`), `prose c=8` **`+2.53%`** stream (`159.81` vs `155.87`), `code c=1` **`+3.69%`** stream / **`+1.44%`** E2E (`505.45` / `263.14`), `code c=8` `+0.46%` stream / `+0.47%` E2E (`154.83`), `conv c=8` `+0.71%` stream (`157.64`), `structured c=4` **`+1.57%`** stream / `+0.70%` E2E (`233.09`), `structured c=8` **`+1.62%`** stream (`154.59`). **Slower cells disclosed:** `conv c=1` **`-4.24%`** stream / **`-2.34%`** E2E (`493.63` / `259.78`), `conv c=4` **`-3.71%`** stream (`226.12`), `prose c=4` **`-2.42%`** stream (`238.94`, E2E `+0.01%`), `prose c=1` E2E **`-1.53%`** (`270.56` despite `+8.21%` stream), `structured c=1` **`-1.62%`** stream (`566.07`).

### 3. Alternative: Reproduce Pack B-Q6K from Safetensors

Skip this step if you downloaded the prebuilt pack. Run from the `basalt` repo root to reproduce Pack B-Q6K from [`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4) (`1b897f6298f069b4c738eed6fb00499cdb82ea90`) and the official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) BF16 dense spine, then optionally attach the `RadixArk/Qwen4-35B-A3B-Dflash2` drafter in place:

```bash
hf download Enntity/Qwen4-35B-A3B-NVFP4 --revision 1b897f6298f069b4c738eed6fb00499cdb82ea90 \
  --local-dir ./models/Enntity--Qwen4-35B-A3B-NVFP4
hf download Qwen/Qwen4-35B-A3B --local-dir ./models/Qwen--Qwen4-35B-A3B
python3 tools/convert/convert.py \
  --checkpoint ./models/Enntity--Qwen4-35B-A3B-NVFP4 \
  --dense-from ./models/Qwen--Qwen4-35B-A3B \
  --out ./models/Qwen4-35B-A3B-NVFP4.basalt \
  --workers "$(nproc --ignore=2)" --force
# Optional: bundle RadixArk/Qwen4-35B-A3B-Dflash2 in place (or pass --dflash2 <dir> at launch):
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/RadixArk--Qwen4-35B-A3B-Dflash2
python3 tools/convert/convert.py --drafter ./models/RadixArk--Qwen4-35B-A3B-Dflash2 --into ./models/Qwen4-35B-A3B-NVFP4.basalt
```

### 4. Launch & Smoke Test

```bash
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git

# Preview the exact command first (--dry-run), then remove --dry-run to serve on 127.0.0.1:8080:
./Qwen4-Basalt-NVFP4/tools/start.sh \
  --tier 32gb-5090 \
  --basalt-bin ./bin/basalt \
  --model ./models/Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 --dry-run
# Bundled packs (Pack B-Q6K or 85d2c8607e): no --dflash2 needed on 32gb-*, 96gb, or spark (a771a29d0).
# Legacy 4c3f4dbf3b pack: start.sh auto-finds ./models/RadixArk--Qwen4-35B-A3B-Dflash2 (or pass --dflash2 <dir>).
```

**Serving defaults vs. `--bench`:** By default, `tools/start.sh` enables prefix caching (Basalt's default `--prompt-cache 6`, with `--checkpoint-pool-mib 1024` pinned host RAM on `16gb`), shared Elastic KV, and 8-bit KV (`--kv int8`) across all 5 tiers, with production context defaults (`131072` on `96gb` / `spark`, `32768` on `32gb-5090`, `33024` on `32gb-pro4500`, `8704` on `16gb`). Pass **`--bench`** for cold reproducible benchmarks: it appends `--prompt-cache 0 --answer-room 0` (and `--checkpoint-pool-mib 0` on `16gb`) and uses the benchmark-receipt context (`8704` on `16gb` / `32gb-5090` / `96gb` / `spark`, `33024` on `32gb-pro4500`, including the peak 8K `df2_max_t=40,df2_solo_policy=0,q80p_2048=1` tuning on `32gb-5090`) unless `--context` is set explicitly.

Verify the running OpenAI-compatible server:

```bash
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen4-35B-A3B-NVFP4","messages":[{"role":"user","content":"Hello! Reply in one sentence."}],"max_tokens":64}'
```


---

### 5. Verify Your Setup (`aktor-verify`)

With the server running, one command measures it and writes a sealed receipt (`receipt.json` plus a `receipt.png` card) into `./aktor-receipt-<date>-<id>/`. About 1 to 2 minutes, fully local, nothing is uploaded:

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8080/v1 --recipe ./Qwen4-Basalt-NVFP4/aktor.json \
  --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
```

`--engine-version` passes the Basalt commit you built (`./basalt` is your Basalt checkout; adjust the path). The Basalt server reports only its version number (`basalt 0.6.2`) rather than the commit, so without this flag aktor-verify cannot compare it with the recipe's commit and says so on the card (`server reports basalt 0.6.2`) without a warning; with the flag it compares commit with commit and flags a wrong checkout.

The card shows decode tok/s (1 request, greedy, code and prose), cold 8K prefill and time to first token, peak VRAM, 8 sanity checks and the weights check. Add `--weights` with the path to the pack the server loaded (here `./models/Qwen4-35B-A3B-NVFP4.basalt`) to hash it: the card says `verified` when it matches any supported pack (default Pack B-Q6K `abb82cb5…`, alternative `85d2c8607e`, or legacy `4c3f4dbf3b`), `declared` without `--weights`, and `mismatch` for any other file. Exit code `0` means all good, `2` a sanity check failed, `3` below the recipe's expected range, `1` a tool error. Receipts are self-reported: the SHA-256 seal shows the file was not edited after the run. No `uv`? See the [aktor-verify README](https://github.com/aktor-lab/aktor-verify) for `pipx` and plain `venv`.

Basalt reports no `reasoning_tokens`, and this recipe runs with thinking on, so the card's decode tok/s counts every generated token, thinking included. The manifest's floors are 80% of Aktor Lab's own runs on the engines `ENGINE_PIN.json` names: aktor-verify 0.1.5 on an RTX 5090 and an RTX 5060 Ti 16 GB, and aktor-verify 0.1.6 on a DGX Spark (the DGX Spark reference is the README-setup run: `8554b537`, legacy pack `4c3f4dbf3b`, external RadixArk drafter, pinned profile, [receipt](../receipts/gb10-readme-setup-829a9755-20261205/RESULTS.md)); other cards have no reference yet.

On an RTX 5060 Ti, Basalt's first token takes about 1.9 s up to 8,193 prompt tokens and about 3.1 s from 8,194; aktor-verify 0.1.5 always sends exactly 8,192 prompt tokens, so its prefill number is stable, and your own prompts above 8,193 tokens land on the slower side.

<img src="assets/aktor-verify-sample-card.png" alt="aktor-verify sample card: RTX 5090, Qwen4-35B-A3B NVFP4 on Basalt" width="360">

Sample card from an RTX 5090: its 521 tok/s is code only after a short prompt, while the 589.1 tok/s below (engine `6bd4e414`, self-converted pack (sha256 `e8aa71d2…`), not the pinned setup) averages code, prose and structured output after an 8K prompt, and code alone measured 520 to 559 tok/s in that same [RTX 5090 receipt](../receipts/rtx5090-rebase1263-wave8-kbt16-20261204/RESULTS.md).

---

---

## Copy-Pasteable Per-Card Launch Recipes

> [!NOTE]
> The `sm_120` recipes below show `--dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2` as measured on earlier packs. With `63b439c9` (RTX 5090), `27d7d9038` (PRO 4000–5000), `a012d6df` (PRO 6000), or `a771a29d0` (DGX Spark GB10) and a bundled-DF2 pack (default Pack B-Q6K or alternative `85d2c8607e`), drop `--dflash2`: `tools/start.sh` uses the bundled `dflash2-nvfp4` drafter (`--spec 8` auto-selected on `sm_120`, `--spec 8 --drafter dflash2-nvfp4` on `spark`). Keep `--dflash2` for the legacy `4c3f4dbf3b` pack, on 16 GB (`ea100a1e`, no auto-default), or as an explicit override. On a bundled pack, MTP needs an explicit `--drafter mtp` (as `tools/start.sh --mode mtp` and the 16 GB default do).

> [!TIP]
> **Zero-compile `--ple-io ram` recipe win for `>= 64 GB` host RAM (no rebuild, no sudo):** on a discrete Blackwell host with at least 64 GB of system RAM, replace `--ple-io direct` with **`--ple-io ram`** in the `sm_120` recipes below. Basalt stages the **~20.3 GiB** PLE table in transparent-huge-page host RAM at startup (**~3–9 s** extra load; `mlock` soft-fails with a harmless warning at the default `ulimit -l 8192`, pages stay resident). Output is bit-exact.
> - **RTX PRO 6000 96 GB** (RTX PRO 6000 box, stock 600 W / clocks, 8K int8 cold ABBA vs `--ple-io direct`, every 95% CI > 0, [receipt](../receipts/rtxpro6000-callita-ple-io-ram-4e74c440-20261205/RESULTS.md), **`15,104/15,104`** exact): DFlash2 `c=1/4/8/16/32/64` **`+3.33%` / `+4.92%` / `+3.05%` / `+3.51%` / `+2.60%` / `+1.85%`**; Plain **`+1.71%` / `+3.28%` / `+3.08%` / `+3.89%` / `+3.01%` / `+1.92%`** decode (**`+1.85%..+4.92%`** across all 12 cells).
> - **RTX 5090 32 GB** (stock clocks, power limit 450 W (default 600 W), [receipt](../receipts/rtx5090-callita-ple-io-ram-20261205/RESULTS.md), **`11,264/11,264`** exact): smaller gains (`+0.5%` plain `c=1`, `+0.5..+1.1%` DF2 `c=4..32` stream decode, E2E flat) on a host whose page cache already held most of the table.
> - **`tools/start.sh --ple-io auto`** (default) does this for you: on the `16gb`, `32gb-5090`, `32gb-pro4500` and `96gb` tiers it picks `ram` when `/proc/meminfo` `MemTotal >= 60 GiB` (a 64 GB+ host) and `direct` otherwise; `--tier spark` (DGX Spark GB10 unified memory) always keeps **`--ple-io mapped`**. Force either mode with `--ple-io ram|direct|mapped`. Keep `--ple-io direct` on `< 64 GB` hosts.
> - Lever credit: **[`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab)** (MIT License, commit `132aba88`); we run it **without** the upstream `sudo -n prlimit --memlock=unlimited` line.

### 1. RTX 5090 32 GB (`sm_120`)

**Pinned engine `63b439c9` (branch `qwen4-nvfp4-rtx5090`; RC3 `96d5198d` + 5 host-only upstream M-RoPE / `slot_read` fixes for concurrent image+text requests at long context — zero kernel edits, bit-exact on text, speed-neutral), `tools/start.sh --tier 32gb-5090`:** measured on `96d5198d` against `d3ddafb4` on the same setup (pack `85d2c8607e`, profile `2a49b086…`, 8K prompts, cold ABBA), with drafts **+2.0 to +3.0%** at one request (stream decode prose / code / conv / structured **584.92 / 585.74 / 595.90 / 538.31 tok/s**, `+3.01` / `+2.64` / `+2.01` / `+2.81%`) and **+6.3 to +8.7% per stream** at eight requests (**160.01 / 154.63 / 154.49 / 151.62 tok/s** per stream, `+6.82` / `+8.68` / `+8.11` / `+6.25%`); plain (`--spec 0`) unchanged; at the 450 W power limit (default 600 W). Greedy output identical to `d3ddafb4` ([receipt](../receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md)).

**Out of the box on the previous pin (`d3ddafb4` + bundled-DF2 pack `85d2c8607e`; not re-measured on `96d5198d` or `63b439c9`):** `bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt --kv int8` already runs DFlash2 — measured with `basalt-bench --community` (cold `community-1`, engine args `--gpu 0 --max-context 66661 --kv int8`), stock clocks, power limit 450 W (default 600 W): prose **454.2** / conv **531.2** / struct **1,190.9 tok/s** (`+11.4%` / `+5.8%` / `+15.0%` vs upstream `main`; the tool's struct-weighted community composite is `877.4`). The `--tier 32gb-5090` launch below uses different flags and was not measured with this tool. For prose-heavy chat, built-in MTP (`--drafter mtp`) is still faster on prose (`502.8`) — see the [per-workload note](#per-workload-reporting-where-mtp-still-beats-dflash2). With the legacy `4c3f4dbf3b` pack, add `--dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2` (bit-exact).

**8K Wave-8 — measured on engine `6bd4e414` with a self-converted pack (sha256 `e8aa71d2…`), not on the pinned `63b439c9` / `96d5198d` + `85d2c8607e` (or the previous pin `d3ddafb4`) and not re-measured there; stock clocks, power limit 450 W (default 600 W) (`direct + int8`, `df2_max_t=40,df2_solo_policy=0,q80p_2048=1`: `+9–12%` `c=1` decode over `40b56029`; `589.1` cal / `658.6` fixed-prompt `c=1`, `598.1` `c=4`, `578.6` `c=8` cal decode; prior `40b56029` pre-`#1263` pack: `607.83` `c=1` / `485.12` `c=4` / `546.78` `c=8`):**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --resident-experts --kv int8 --ple-io direct \
  --spec 8 \
  --exp df2_max_t=8,df2_solo_policy=0 \
  --max-context 32768 --max-running 8
```
*(Default serving uses `--max-context 32768` with `df2_max_t=8,df2_solo_policy=0` and prefix caching enabled. For the peak 8K tuning (`df2_max_t=40,df2_solo_policy=0,q80p_2048=1`), pass `--bench` or `--context 8704` in `tools/start.sh --tier 32gb-5090` (for cold HTTP benchmarks, `--bench` adds `--prompt-cache 0 --answer-room 0`). Bundled pack `85d2c8607e` on `63b439c9` or `d3ddafb4`: DFlash2 is auto-selected. Legacy `4c3f4dbf3b` pack: add `--dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2`. For **512K** context on 32 GB (`335.41 tok/s` / `26.5 GiB` peak, measured on engine `private lab engine` `4849207c8`, not `d3ddafb4`), set `--max-context 524288 --max-running 1 --kv-resident 0`.)*

### 2. RTX PRO 6000 Blackwell 96 GB (`sm_120`)

**Pinned RC5 [`a012d6df`](https://github.com/Maxrio9/basalt/commit/a012d6dfaec1a16a9a575a8881839817410976f0) (`qwen4-nvfp4-pro6000`, stock `600 W` / `3,090 MHz` max SM, Pack B-Q6K, Tier-3 qualified vs RC4 `5cb0ac3f` — [RC5 receipt](../receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md)):** adds `dense_tc_mtile_smem_x=1` and `native_q80_unmasked_mma=1` on top of RC4 (`hc_fused_batched=1`, `dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32`, and 5 host-only M-RoPE / `slot_read` fixes). `0` ptxas spills, `704/704` bit-exact greedy parity, `c=1` prose **`618.81 tok/s`**, **`+3.13%..+8.01%`** per-stream DF2 decode at `c=8..64`, **`+6.14%..+10.18%`** Plain at `c=64`, `18/18` long-context retrieval, and `218/218` 32K `c=8` 360 s soak (`0` err, drift `-2.86%`).

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --resident-experts --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 \
  --kv int8 --ple-io direct \
  --spec 8 \
  --exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1 \
  --max-context 131072 --max-running 8
```
*(Plain `--spec 0` uses `--exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1`; `tools/start.sh --tier 96gb` wires both DF2 and Plain `--exp` automatically, with Elastic KV + prefix caching at `--max-context 131072` by default, or pass `--bench` for cold 8K benchmarks. Legacy `4c3f4dbf3b` pack: add `--dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2`.)*

### 3. RTX PRO 4500 Blackwell 32 GB Workstation (`sm_120`)

Wave-8 `4e74c440` (**358.30 tok/s** `8k-c1` / `354.73` pooled, **523.00 tok/s** `8k-c4` agg, **356.69 tok/s** `32k-c1`, **491.33 tok/s** `32k-c4` agg) — keeps board VRAM `<= 26.6 GiB` so desktop sessions stay responsive while holding all `10,240/10,240` experts resident:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --resident-experts --expert-cache 10240 --kv int8 --ple-io direct \
  --vram-reserve-mib 6200 --ram-reserve-mib 4096 \
  --spec 8 --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1 \
  --max-context 33024 --max-running 4
```
*(For **32K `c=4`** at `491.33 tok/s` agg, switch to `--exp df2_max_t=8,df2_solo_policy=0,q80p_2048=0 --vram-reserve-mib 5600`.)*

### 4. DGX Spark GB10 121 GiB (`sm_121`, `aarch64`)

Pinned to [`a771a29d0`](https://github.com/Maxrio9/basalt/commit/a771a29d018bdb3bd4368e6fc43c1803eabe05c6) (`qwen4-nvfp4-gb10`: [`95ece74e7`](https://github.com/Maxrio9/basalt/commit/95ece74e7a1b17334ee373559fd5447961a04a38) + opt-in B2_EXT `--exp gdn_state_dtype=fp8_scaled` for `c>=64` only, preserving RC5 [`48f559942`](https://github.com/Maxrio9/basalt/commit/48f559942b375eec1e38e03e17e989fce727be60) + 6-line Windows `fseek64` loader fix `a230e1794` + opt-in B2 `--exp gdn_state_dtype=fp16_scaled` for `c>=8`; default FP32 path is `638/638` bit-exact identical to `95ece74e7` / RC5 `48f559942`) with zero-copy unified-memory PLE (`--ple-io mapped`), explicit bundled `--drafter dflash2-nvfp4`, and `--exp q80p_2048=1`. Tier-3 qualified vs RC4 `7847797f0` on Pack B-Q6K with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, active-median `2,184.0 MHz`, not stock clocks; [RC5 receipt](../receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md)): all 16/16 DF2 cells positive (`c=1` `128.18 / 107.53 / 108.06 / 115.47` [`+2.17%..+2.27%`], `c=4` `59.84 / 51.87 / 54.78 / 56.05` [`+3.38%..+14.66%`], `c=8` `34.09 / 35.85 / 35.96 / 34.34` [`+2.32%..+3.57%`], `c=64` `8.81 / 9.21 / 9.02 / 8.44` [`+21.61%..+24.97%` stream, `+5.51%..+6.08%` E2E]), `576/576` exact parity, `12/12` 32K/128K retrieval, `110/110` 900 s `c=8` soak (`330/330` needles), and `26/26` HTTP 200 on the 8-slot `131K` multi-image repro.

*Engine version check:* aktor-verify may warn `engine differs from recipe` because the server reports `basalt 0.6.2` instead of the git commit. Pass `--engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)"` and confirm `git rev-parse HEAD` matches `a771a29d018bdb3bd4368e6fc43c1803eabe05c6` in `ENGINE_PIN.json`.

```bash
bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --expert-profile configs/profiles/qwen4exp-40x256.prof \
  --kv int8 --ple-io mapped --expert-cache 10240 \
  --adapt-swaps 0 --peer-adapt-swaps 0 \
  --spec 8 --drafter dflash2-nvfp4 \
  --exp q80p_2048=1 \
  --max-context 131072 --max-running 8
```
*(Shared Elastic KV and prefix caching are enabled by default at `--max-context 131072` with `--kv int8` — pass `--bench` in `tools/start.sh --tier spark` for cold 8K benchmarks, or opt in to manual HTTP `VRAM` resize via `-- --vram-elastic`. For an existing legacy `4c3f4dbf3b` pack or an explicit external-drafter override, replace `--drafter dflash2-nvfp4` with `--dflash2 /absolute/path/to/RadixArk--Qwen4-35B-A3B-Dflash2`; `tools/start.sh --tier spark` handles this automatically. Solo `c=1` setting: `--exp q80p_2048=1,a3b_down_stream_min=1000000` — or `--tier spark --max-running 1` in `tools/start.sh`. **Optional fast-lossy GDN state (measured KL, never default, qualified at `2,200 MHz` clock cap):** for `c>=8` batched serving, append `-- --exp gdn_state_dtype=fp16_scaled` (`+5.27%..+11.43%` at `c=8` 8K, `+21.76%..+23.90%` at `c=64` 2K [`151.7–155.7 tok/s` E2E], B2 primary `mean KL 0.0160 / up95 0.0212`; do not use at `c=1`, where DF2 `code` regresses `-5.96%` — [fp16s receipt](../receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)); for high-concurrency `c>=64` only, append `-- --exp gdn_state_dtype=fp8_scaled` (`+32.88%` stream / `+7.60%` E2E at `c=64` 2K [`153.8–157.9 tok/s` E2E; `+7.91%` stream / `-900 MiB` vs `fp16_scaled`], B2_EXT primary `mean KL 0.0262 / up95 0.0368`, `prose_long` PPL `1.0580` caveat; `c=8` `-0.84%` vs `fp16_scaled`, `c=1` prose `-20.84%` vs `fp32` — [fp8s receipt](../receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)).)*

### 5. RTX 5060 Ti 16 GB (`sm_120`)

The earlier slot-0 issue is fixed in engine `ea100a1e`: on `ea100a1e` + `ac2ea854…` with `--deterministic-parity`, DFlash2 (`--spec 8`) and `--spec 0` greedy tokens are identical at `c=1`, `4` and `8` in both request orders, `12,056/12,056` tokens and `49/49` streams (`6,156/6,156` + `5,900/5,900`; [gate receipt](../receipts/rtx5060ti-16gb-serve-slot0-restore-fix-20261205/RESULTS.md)).

**Current pin:** `ea100a1e` (`6278d542` + two serve fixes) + expert profile `ac2ea854…` (`81,940 B`, `configs/profiles/qwen4exp-40x256-16gb.prof`). Per-workload speeds of this setup at 180 W are in the [re-pin receipt](../receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md). **Quality of `ac2ea854` vs `2a49b086`:** direct forward KL against the BF16 reference (sparse top-1024 copy, engine `6278d542`, same pack `85d2c8607e`) is pooled **0.0887** (`ac2ea854`) vs **0.0894** (`2a49b086`), Δ −0.0007 [95% CI −0.0020, +0.0006]; no prose or conv regression, structured slightly better (Δ −0.0012 [−0.0025, −0.0001]); PPL ratio 0.998 ([KL receipt](../receipts/rtx5060ti-16gb-ac2ea854-kl-parity-gate-20261205/RESULTS.md)). The KL was not re-measured on `ea100a1e`. That receipt's parity part (c=8 mismatch on `6278d542`) is the slot-0 bug fixed in `ea100a1e`; the gate above supersedes it.

**8K DFlash2, previous pin:** `c=1` **104.8 / 105.9 / 103.8 / 123.6 tok/s** decode (prose / code / conv / structured); `c=4` agg **154.4 / 152.7 / 152.5 / 165.7**; `c=8` agg **195.1 / 183.4 / 190.3 / 203.1** — measured on the previous 16 GB setup (not the current pin): official `85d2c8607e` pack + engine `6278d542` + expert profile `2a49b086…` (`40,980 B`) + external RadixArk drafter via `--dflash2`, stock clocks (180 W), 8,192-token prompts, 256 greedy tokens ([receipt](../receipts/rtx5060ti-16gb-shipped-config-requalify-20261205/RESULTS.md)). E2E including the 8K prefill (`c=1`): `57.3 / 58.9 / 58.3 / 64.3 tok/s`. Parity: greedy parity vs `--spec 0`: `3,938/3,938` with `--deterministic-parity` (incl. 8 concurrent streams); the default launch (`tools/start.sh`, no `--deterministic-parity`) is exact at `c=1` (`3,072/3,072`), while `c=4` / `c=8` drift from `--spec 0` with batch windows (`9,272/11,693` / `21,810/23,102`, each mode repeatable).

The earlier, higher 16 GB DFlash2 numbers came from a different expert profile (`ac2ea854…`, `81,940 B`, on engine `6fea4593` with an earlier pre-bundled pack — [old receipt](../receipts/rtx5060ti-16gb-wave8-champion-6fea4593-20261204/RESULTS.md)); the current 16 GB pin (`ea100a1e`) now uses that profile. It changes greedy output relative to `2a49b086…` on the official pack; the re-pin checks compared each profile with itself, not output quality across profiles ([re-pin receipt](../receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md)).

*Informational, different harness:* aktor-verify 0.1.5 on the official `85d2c8607e` pack + `6278d542` (`c=1`, greedy, thinking on, 8K) measured code `101.5–102.5` / prose `106.1–106.3 tok/s` decode.

Recommended launch (pinned `ea100a1e`):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --expert-profile configs/profiles/qwen4exp-40x256-16gb.prof \
  --mmap-experts --kv int8 --kv-resident 0 --ple-io direct \
  --expert-cache 6300 --pool-workers 8 --adapt-swaps 0 --peer-adapt-swaps 0 --prefill-cpu-share 0 \
  --vram-reserve-mib 1024 --ram-reserve-mib 6144 --checkpoint-pool-mib 1024 \
  --spec 8 --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 --suffix-draft 0 \
  --exp df2_max_t=8,a3b_down_stream_min=65 \
  --max-context 8704 --max-running 1
```
*(For `c=4` use `--expert-cache 6200 --max-running 4`; for `c=8` use `--expert-cache 5600 --max-running 8`. `tools/start.sh --tier 16gb --mode dflash2 --dflash2 <dir>` picks these automatically; without `--dflash2` it stops with an error, because `ea100a1e` has no auto-default.)*

**128K MTP (long context):** real 16 GB VRAM with memory-mapped partial expert residency and deterministic `--kv-resident 0` (`103.12 tok/s` at 128K, `<=14.4 GiB`; measured on engine `9e738488` with a self-converted pack (sha256 `e8aa71d2…`, not `85d2c8607e`); speed not yet re-measured on `85d2c8607e` + `ea100a1e`; with `ac2ea854` on `ea100a1e`, 32K and 128K load and serve at `<=13.5 GiB`):
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 \
bin/basalt serve --model Qwen4-35B-A3B-NVFP4.basalt \
  --host 127.0.0.1 --port 8080 \
  --expert-profile configs/profiles/qwen4exp-40x256-16gb.prof \
  --mmap-experts --kv int8 --kv-resident 0 --ple-io direct \
  --expert-cache 6400 --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 \
  --vram-reserve-mib 1024 --ram-reserve-mib 6144 --checkpoint-pool-mib 1024 \
  --spec 8 --drafter mtp --max-context 8704 --max-running 1
```
*(`--drafter mtp` keeps MTP on the bundled-DF2 pack, where `ea100a1e` would otherwise auto-select DFlash2. For 32K `c=1` MTP use `--expert-cache 6000 --max-context 33280`; for 128K `c=1` MTP use `--expert-cache 5700 --max-context 131072`; for `c=4` MTP use `--expert-cache 5600 --max-running 4`.)*

---
