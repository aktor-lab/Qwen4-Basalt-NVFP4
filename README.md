![Qwen4-35B-A3B NVFP4 on Basalt — Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai)](assets/preview-banner.png)
*Banner figures (all lossless greedy `T=0`, 8K, `c=1` DFlash2): PRO 6000 `618.8 tok/s` prose (pinned `39f8290b` on RC5 `a012d6df` + Pack B-Q6K `abb82cb5`, stock `600 W`, `704/704` exact); RTX 5090 `585.3 tok/s` prose (pinned `e5b12041` on `63b439c9` + Pack B-Q6K `abb82cb5`, `450 W` [default `600 W`], `896/896` wire + `12/12` HTTP exact; `+8.21%` vs `85d2c8607e`); 16 GB `155.2 / 124.2 tok/s` prose/code server-side `c=1` gen (`b1221a49` on `ea100a1e` + `ac2ea854` on `85d2c8607e`, `180 W`, `48/48` identical); DGX Spark `128.2 / 107.5 tok/s` prose/code (default exact FP32 `OFF=0` `--kv int8` path on pinned `81ec9cc45` / `1ed0b204` / `5095a549d` / `278683867` / RC5 `48f559942` + Pack B-Q6K bundled DF2, `2,200 MHz` GPU clock limit, `62/62` + `256/256` + `736/736` + `638/638` + `576/576` exact; `+0.82%` ABBA vs `1ed0b204`, `+2.24% / +2.18%` `c=1` and `+21.6%..+25.0%` `c=64` vs RC4 `7847797f0`, plus `+2.181%` 4K / `+0.896%` 8K prefill ABBA and hybrid suffix drafter ON by default; strictly opt-in `--kv nvfp4` adds `jesdga95/basalt` TC `verify_attn` `code +3.01%`, `conv +20.50%`, `structured +27.48%` at `c=1`, [receipt](receipts/gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md)). All 5 active pins add load-time PEFT `--lora` support (default `OFF`, `0` `.cu`/`.cuh` diffs, `0` `ptxas` diffs, `KL = 0.0`, speed-neutral; [receipt](receipts/blackwell-basalt-load-time-lora-20261211/README.md)).*

# Qwen4-35B-A3B NVFP4 on Basalt (NVIDIA Blackwell `sm_120` & `sm_121`)

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)**

Reproducible, bit-exact greedy parity-verified recipes for serving **Qwen4-35B-A3B NVFP4** on **Basalt** across NVIDIA Blackwell GPUs — from 16 GB consumer cards (`RTX 5060 Ti`, `5070 Ti`, `5080`) and 24–32 GB workstation/flagship GPUs (`RTX 5090`, `RTX PRO 4000/4500/5000`) to 96 GB workstations (`RTX PRO 6000`) and 121 GiB unified-memory Arm64 (`DGX Spark GB10`).

**Clocks and power:** DGX Spark GB10 RC `5095a549d` and previous pin RC `278683867` (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz`), opt-in scaled-FP8 GDN (`a771a29d0` / `8c42955e4`, active-median `2,171.0–2,177.0 MHz`) and opt-in scaled-FP16 GDN (`95ece74e7` / `300769e80`, active-median `2,177.0 MHz`) qualifications (`nvidia-smi -lgc 300,2200`, `stock: false`), RC5 qualification (`48f559942`), RC4 qualification (`7847797f0` / `099555817`), and earlier `8554b537` legacy-pack `aktor-verify` runs used a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 0,2200`, active-median `2,184.0 MHz`, max SM `3,003 MHz`; not stock clocks); the earlier `cea5baa9` bundled-drafter Pack B-Q6K verification run had no `2,200 MHz` GPU clock limit configured (`board.csv` peak `2,190 MHz`, `--profile iterate`). RTX 5090 runs used a `450 W` power limit (default `600 W`). RTX PRO 6000 (`stock 600 W`) and the other RTX cards had no clock or power limit configured.

---

## Supported CUDA Hardware (Wide NVIDIA Blackwell Coverage)

| Hardware Tier | Supported GPUs / Platforms | Public `Maxrio9/basalt` Branch | `tools/start.sh` Tier | Recommended Setup |
|---|---|---|---|---|
| **16 GB Blackwell (`sm_120`, Linux & Windows x64)** | RTX 5060 Ti 16 GB, RTX 5070 Ti 16 GB, RTX 5080 16 GB | [`qwen4-nvfp4-opt-candidates`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-opt-candidates) ([`b1221a49`](https://github.com/aktor-lab/basalt/commit/b1221a49f1bd7c6ae4505e91e0c71174af4cdc6a) = `ea100a1e` + `fseek64` + `--lora`) | `--tier 16gb` (`--mode dflash2 --dflash2 <dir>` for 8K; expert profile `ac2ea854…`, `81,940 B`, picked automatically) | `--mmap-experts --ple-io direct --kv int8 --kv-resident 0`: 8K DFlash2 (`--exp df2_max_t=8,a3b_down_stream_min=65`), measured with the shipped `tools/start.sh` command over HTTP (`speed_receipt.py --profile iterate`, 160 tokens, thinking on with the server's default budget, prose / code / structured, tok/s, previous pin `6278d542` + `2a49b086…` on the same command in brackets): `c=1` **41.6 / 38.8 / 41.0** (35.8 / 36.3 / 36.6); `c=4` agg **30.7 / 27.2 / 27.9** (25.0 / 24.8 / 25.0); `c=8` agg **25.9 / 28.6 / 30.2** (25.3 / 25.9 / 26.1). Server-side generation rate at `c=1`: **155.2 / 124.2 / 147.6 tok/s** (117.4 / 124.3 / 126.6). Official `85d2c8607e` pack + external RadixArk drafter via `--dflash2`, stock clocks (180 W), 8K prompts ([receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md)). No conv figure is given: the harness marks the conv cells invalid (prompt drift `1.16%`, above its `1%` tolerance). These HTTP figures include the chat template, thinking wrap-up and serialized 8K prompt reads, so they are not comparable to the native-wire figures elsewhere in this README. A request sent after a busy round of 8 is token- and logprob-identical to the same request on a fresh server in the default launch (`48/48`). Pack B-Q6K (`abb82cb5…`) fit check PASS on RTX 5060 Ti 16 GB (`ea100a1e`): loads at `14,018 / 16,311 MiB` (`1,833 MiB` free), 1 short greedy MTP request (`--spec 8 --drafter mtp`) returned HTTP 200 (`64` tokens, `31.1 tok/s`); no ABBA, soak, or qualify run was performed on Pack B-Q6K on 16 GB. Or built-in MTP (`--spec 8`) for `128K+` context (`103.12 tok/s` at 128K, `<=14.4 GiB`, measured on engine `9e738488` with a self-converted pack (sha256 `e8aa71d2…`, not `85d2c8607e`); with `ac2ea854` on `ea100a1e`, 32K and 128K load and serve at `<=13.5 GiB`, speed not yet re-measured) |
| **32 GB RTX 5090 (`sm_120`, Linux & Windows x64)** | RTX 5090 32 GB | [`qwen4-nvfp4-rtx5090`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-rtx5090) ([`e5b12041`](https://github.com/aktor-lab/basalt/commit/e5b12041023bf725a956c4157eacf5cb49c5b543), RC3 `63b439c9` + `fseek64` + `--lora`) | `--tier 32gb-5090` | **Pinned `63b439c9` + Pack B-Q6K (`abb82cb5`, `tools/start.sh --tier 32gb-5090`: all `10,240/10,240` experts resident, `--kv int8`, `df2_max_t=40,df2_solo_policy=0,q80p_2048=1`, profile `2a49b086…`, 8K prompts, cold ABBA vs `85d2c8607e`, `450 W` cap / `600 W` default):** exact greedy parity **`896/896` wire + `12/12` HTTP**; `c=1` DF2 stream `prose` **585.25** (`+8.21%`) / `code` **505.45** (`+3.69%`) / `conv` `493.63` (`-4.24%`) / `structured` `566.07` (`-1.62%`), `c=8` per stream **159.81 / 154.83 / 157.64 / 154.59 tok/s** (`+2.53% / +0.46% / +0.71% / +1.62%`); slower cells disclosed: `conv c=1` (`-4.24%` stream / `-2.34%` E2E), `conv c=4` (`-3.71%` stream), `prose c=4` (`-2.42%` stream / `+0.01%` E2E), `prose c=1` E2E (`-1.53%`), `structured c=1` (`-1.62%` stream) ([B-Q6K receipt](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md)). **Prior `85d2c8607e` RC3 `96d5198d` vs `d3ddafb4` comparison (`450 W` cap):** with drafts **+2.0 to +3.0%** at `c=1` (`584.92 / 585.74 / 595.90 / 538.31 tok/s`, `+3.01 / +2.64 / +2.01 / +2.81%`) and **+6.3 to +8.7% per stream** at `c=8` (`160.01 / 154.63 / 154.49 / 151.62 tok/s`, `+6.82 / +8.68 / +8.11 / +6.25%`); plain (`--spec 0`) unchanged; `896/896` exact ([RC3 receipt](receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md)). Pinned commit `63b439c9` adds 5 host-only upstream M-RoPE / `slot_read` fixes for concurrent image+text requests at long context (zero kernel edits, bit-exact on text, speed-neutral). Earlier, on `d3ddafb4` + bundled-DF2 pack `85d2c8607e`, zero extra flags, power limit 450 W (default 600 W), `basalt-bench --community` (cold `community-1`, engine args `--gpu 0 --max-context 66661 --kv int8`, not the `--tier 32gb-5090` launch; not re-measured on `96d5198d` or `63b439c9`), per workload: prose **454.2** / conv **531.2** / struct **1,190.9 tok/s** vs upstream `main` `407.6` / `502.1` / `1,035.4` (`+11.4%` / `+5.8%` / `+15.0%`), `3,840/3,840` bit-exact (the tool's struct-weighted community composite, `877.4` vs `791.3`, is ~75% greedy struct tokens and is not a headline). Built-in MTP still wins prose (`502.8`) and cold conv (`539.3`) — see [per-workload note](#per-workload-reporting-where-mtp-still-beats-dflash2). Wave-8 on engine `6bd4e414` with a self-converted pack (sha256 `e8aa71d2…`), not re-measured on the pinned setup: **+9–12% `c=1` decode** (`589.1` cal / `658.6` fixed-prompt; `607.83` prior `40b56029` pre-`#1263` pack), up to **512K** context on 32 GB |
| **24–48 GB RTX PRO Blackwell (`sm_120`, Linux & Windows x64)** | RTX PRO 4000 / 4500 / 5000 Blackwell | [`qwen4-nvfp4`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4) ([`b0f65f3f`](https://github.com/aktor-lab/basalt/commit/b0f65f3fc4237e49a6235b083ebeea40e2ff47d2), RC2 `27d7d9038` + `fseek64` + `--lora`) | `--tier 32gb-pro4500` (or `--tier 32gb-5090`) | All `10,240/10,240` experts resident + DFlash2 (`--ple-io direct --kv int8`, `df2_max_t=8,df2_solo_policy=0,q80p_2048=1`): `27d7d9038` adds 5 host-only M-RoPE / `slot_read` fixes for concurrent 8-slot `131K` image+text requests (`26/26` HTTP 200, `0` errors, `640/640` exact parity, speed-neutral vs `d3ddafb4`; [receipt](receipts/sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md)). Earlier PRO 4500 speeds: **358.30** `c=1` · **523.00** `c=4` agg on `4e74c440` (RC1). Pack B-Q6K vs `85d2c8607e` one-session ABBA on RC3 `96d5198d` (`max-running 8 / ctx 8704`): B-Q6K `>=` baseline in `45/48` cells (only slower cell below `-1%`: `plain prose c=4` `-1.37%` stream / `-0.89%` E2E; [receipt](receipts/rtxpro4500-bq6k-default-pack-abba-20261206/RESULTS.md)) |
| **48–96 GB Blackwell (`sm_120`, Linux & Windows x64)** | RTX PRO 6000 Blackwell 96 GB | [`qwen4-nvfp4-pro6000`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-pro6000) ([`39f8290b`](https://github.com/aktor-lab/basalt/commit/39f8290bb010f451b53016e2ac9f0255d37f18b8), RC5 `a012d6df` + `fseek64` + `--lora`) | `--tier 96gb` | Full residency, RC5 DFlash2 (`--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0,hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1`) or Plain (`--exp hc_fused_batched=1,dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32,dense_tc_mtile_smem_x=1,native_q80_unmasked_mma=1`): **Tier-3 qualified vs RC4 `5cb0ac3f` on Pack B-Q6K (stock `600 W` / `3,090 MHz` max SM):** `0` ptxas spills, `704/704` bit-exact parity, `c=1` prose **`618.81 tok/s`**, **`+3.13%..+8.01%`** DF2 stream at `c=8..64` (`+6.13%..+7.23%` at `c=64`), **`+6.14%..+10.18%`** Plain at `c=64`, `18/18` retrieval (`6/6` exact parity), `218/218` 32K `c=8` 360 s soak (`0` err, drift `-2.86%`), plus inherited 8-slot `131K` multi-image fixes (`26/26` HTTP 200; [RC5 receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md)) |
| **Unified-Memory Arm64 & Windows-on-Arm (`sm_121`)** | NVIDIA DGX Spark GB10 121 GiB; RTX Spark / N1X laptops (source build) | [`qwen4-nvfp4-gb10`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-gb10) ([`81ec9cc45`](https://github.com/aktor-lab/basalt/commit/81ec9cc458bffc592c6214ceb98129dfc5473ea0), `1ed0b204` + NVFP4 TC `verify_attn`) | `--tier spark` | Zero-copy `--ple-io mapped` + bundled `dflash2-nvfp4` (`--spec 8 --drafter dflash2-nvfp4`, `--exp q80p_2048=1`; `dense_tc` M-tile adaptive `smem_x=3` on by default on `sm_121`, hybrid suffix drafter `--suffix-draft 3` ON by default in `basalt --serve` and `basalt-bench` with explicit `--suffix-draft 0` opt-out). **Active pin `81ec9cc45` (`2,200 MHz` GPU clock limit, `nvidia-smi -lgc 300,2200`, `stock: false`; selectively ported from `jesdga95/basalt` `631600e4`/`9e0ab9b1`/`641cb6f0`):** default `--kv int8` and `--kv q4_0` stay 100% bit-exact (`KL = 0.0`, `62/62` exact, `+0.82%` ABBA vs `1ed0b204`, `0` `ptxas` spills/stack across 20 kernels); strictly opt-in `--kv nvfp4` gains NVFP4 Tensor-Core `verify_attn` + 1-exchange FWHT-256 (`code +3.01%`, `conv +20.50%`, `structured +27.48%` at `c=1`, NIAH `4,216` tok & `256/256` soak PASS, paired quality vs `--kv fp16` matching/improving on `1ed0b204`; use default `--kv int8` for `c=8`/`c=64` multi-slot batch windows; [NVFP4 `verify_attn` receipt](receipts/gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md)). **RC `5095a549d` (`2,200 MHz` GPU clock limit, `nvidia-smi -lgc 300,2200`, `stock: false`):** default `OFF=0` `8/8` cells (`256/256` tokens) 100% bit-exact `KL = 0.0` vs previous pin `278683867`, `0` `ptxas` spills/stack, `4/4` 8K/16K soak+retrieval PASS, `--deterministic-parity` refuses opt-in B1 flags (`rc=2`; [RC `5095a549d` receipt](receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)). **Previous pin RC `278683867` (`2,200 MHz` cap):** `736/736` exact `KL = 0.0` vs `a771a29d0`, cold ABBA prefill **4K `+2.181%`** (`3/3` primary above) & **8K `+0.896%`** (`2/3` above, `0` regressions), NIAH `3/3`, soak `12/12`, `basalt-bench -t struct` `246.2 tok/s` (`7,630`-tok `KL = 0.0`), and matched copy-paste/edit gains (`code_edit +13.24%` `323.01`, `copypaste_code +12.12%` `334.12`, `copypaste_json +6.15%` `324.17 tok/s`; [RC `278683867` receipt](receipts/gb10-basalt-rc-278683867-20261209/README.md)). **Default exact FP32 (RC5 `48f559942` baseline, `2,200 MHz` GPU clock limit):** all 16/16 DF2 cells positive (`c=1` `128.18 / 107.53 / 108.06 / 115.47` [`+2.17%..+2.27%`], `c=4` `59.84 / 51.87 / 54.78 / 56.05` [`+3.38%..+14.66%`], `c=8` `34.09 / 35.85 / 35.96 / 34.34` [`+2.32%..+3.57%`], `c=64` `8.81 / 9.21 / 9.02 / 8.44` [`+21.61%..+24.97%` stream, `+5.51%..+6.08%` E2E]), `576/576` exact parity, `12/12` 32K/128K retrieval, `110/110` 900 s `c=8` soak (`330/330` needles), `26/26` HTTP 200 on 8-slot `131K` image+text repro ([RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md)). **Optional flagged fast (default `OFF=0`, never default):** Tier-B1 prefill `--exp prefill_p2=1` (`4K +33.73%`, `8K +30.23%`, `32K +14.93%`, `upper95_kl = 0.000020`, `100.00%` top-1) and `--exp prefill_l2_strip=1` (`4K +3.00%`, `8K +1.95%`, `max_kl = 0.005784`, `100.00%` top-1) ([RC `5095a549d` receipt](receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)); Tier-B2 `fp16_scaled` (`c>=8`, B2 KL `0.0160/0.0212`): `+5.27%..+11.43%` at `c=8` 8K, `+21.76%..+23.90%` at `c=64` 2K (`151.7–155.7` E2E), regresses `c=1` code `-5.96%` ([fp16s receipt](receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)); `fp8_scaled` (`c>=64` only, B2_EXT KL `0.0262/0.0368`, `prose_long` PPL `1.0580` caveat): `+32.88%` stream / `+7.60%` E2E at `c=64` 2K (`153.8–157.9` E2E; `+7.91%` stream / `-900 MiB` vs `fp16_scaled`), `12/12` retrieval, `384/384` 300 s soak (`1,152/1,152` needles), regresses `c=1` prose `-20.84%` ([fp8s receipt](receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)) |
| **Multi-GPU Blackwell** | 2+ Blackwell GPUs (`sm_120`) | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) | Add `-- --gpu 0,1 --gpu-mode peer` | Peer expert tiering across multiple GPUs |

RTX PRO 4000, 4500 and 5000 run `b0f65f3f` (Unified RC2 `27d7d9038` + `fseek64` + load-time `--lora`): their output on the RTX 5090 RC3 engine `e5b12041` (`63b439c9` / `96d5198d`) is not gated yet.

> [!IMPORTANT]
> **Requirement:** Basalt is built specifically for **NVIDIA Blackwell (`sm_120` / `sm_121`) + CUDA Toolkit 13.0+** (CMake 3.24+, Ninja, GCC 13+ on Linux or VS 2022 on Windows, Python 3.10+). Pre-Blackwell Ampere, Ada, and Hopper GPUs are not supported by Basalt.

---

## Quick start (clone, install, run)

```bash
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git && cd Qwen4-Basalt-NVFP4
./scripts/install.sh --download-weights     # builds the pinned engine, creates basalt/.venv, downloads the ~46 GB pack
./tools/start.sh --tier <tier> --basalt-bin ./basalt/bin/basalt --model ./weights/Qwen4-35B-A3B-NVFP4.basalt   # serves on 127.0.0.1:8080
```

`install.sh` ends by printing the exact `tools/start.sh` command for your GPU (`<tier>` and any `--dflash2` flag), so copy that line. It needs `git`, `cmake`, the CUDA toolkit and `python3` with `python3-venv` (`sudo apt install python3-venv`), and checks for free disk space (pack size plus 5 GiB) before it downloads. Re-running it is safe.

Optional harness LoRA adapters (**default: off**, zero extra download; opt-in experimental): append `--lora omp` (by `wolfiesch`) or `--lora hermes` (by `harness-hub`) to `tools/start.sh` (or `install.sh --download-weights --lora omp`); see [Optional Harness LoRA Adapters](#optional-harness-lora-adapters).

## Install & Run with Your Coding Agent (Fail-Safe Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode** — it checks your GPU first, builds the right branch (RC3 `63b439c9` on RTX 5090, `27d7d9038` on PRO 4000–5000, RC5 `a012d6df` on PRO 6000, `ea100a1e` (`6278d542` + two serve fixes) on 16 GB cards, `5095a549d` on DGX Spark GB10), reuses local weights (an existing pack is **never** re-downloaded) or downloads the default ready-to-run bundled-DFlash2 `.basalt` pack **Pack B-Q6K** (`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4` @ `9425d7907248e95455ed4d54334e140411709d3d`, no conversion, no separate drafter download), launches the server, and runs a live smoke test:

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
- compute_cap 12.1 (DGX Spark GB10 / N1X): branch=qwen4-nvfp4-gb10 (commit 5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e), arch=121, tier=spark, pack=Pack B-Q6K (abb82cb5...; or reuse existing 85d2c8607e), need_external_dflash2=no (tools/start.sh --tier spark stays exact FP32 OFF=0 by default and passes explicit --spec 8 --drafter dflash2-nvfp4 for the pack's bundled drafter; an existing legacy 4c3f4dbf3b pack still uses external --dflash2)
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
- External DFlash2 drafter ONLY when `need_external_dflash2=yes` (`16gb --mode dflash2`, or a reused legacy 4c3f4dbf3b / self-converted pack; `spark` on `5095a549d` uses the bundled drafter via explicit `--drafter dflash2-nvfp4`) and not already present: `hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/RadixArk--Qwen4-35B-A3B-Dflash2`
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
| Legacy pack `4c3f4dbf3b` (`45,373,384,493` B, SHA-256 `1352133c…e41d625`) + external RadixArk DFlash2 | **Continues working; upgrade to Pack B-Q6K advised for higher accuracy.** Interactive `scripts/install.sh` asks whether to download Pack B-Q6K or keep `4c3f4dbf3b`; non-interactive runs keep `4c3f4dbf3b` untouched unless `--upgrade-pack` is passed. If kept, the external drafter dir is detected (or only the `~754 MiB` drafter is fetched) and wired via `--dflash2 <dir>` (including on `spark`), bit-exact with the bundled section (`11/11` rows, `3,840/3,840` tokens, [receipt](receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)). |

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
- **RTX PRO 6000 96 GB ([receipt](receipts/rtxpro6000-bq6k-default-pack-qualify-20261206/RESULTS.md)):** compared on RC3 `96d5198d` (`qwen4-nvfp4-pro6000` remains pinned at `d3ddafb4`), stock `600 W` clocks. Parity **896/896 `div=0`** all modes, coding **12/12**, long-ctx **18/18**, soak `c=8` 32K 600 s **0 err** (`363` ok, `1,089/1,089` needles), plain decode gate **PASS** (all 12 cells within `±1.6%`). Bundled DF2 gains: `prose c=1 +12.46%` stream (`610.53` vs `542.88`), `prose c=4 +2.10%` stream, `code c=1 +5.94%` stream / `+3.55%` E2E, `conv c=1 +3.05%` E2E. **Slower DF2 cells disclosed:** `structured c=1` **`-7.06%`** stream / **`-4.38%`** E2E, `structured c=4` `-1.01%` stream / `-0.64%` E2E, `code c=8` `-0.68%` stream / `-0.90%` E2E, `prose c=8` `-1.08%` stream / **`-2.20%`** E2E, and `conv c=1` / `c=4` `-1.90%` / `-2.01%` stream.
- **RTX PRO 4500 32 GB ([receipt](receipts/rtxpro4500-bq6k-default-pack-abba-20261206/RESULTS.md)):** one-session ABBA vs `85d2c8607e` on RC3 `96d5198d` (binary `1f38a7b0`; `qwen4-nvfp4` remains pinned at `d3ddafb4`), stock `200 W` clocks, speed runs at `--max-running 8 --context 8704`. Pack B-Q6K `>=` baseline in **45/48 cells** (all DF2 cells `-0.24%` to `+15.17%`). **Slower cell disclosed:** `plain prose c=4` **`-1.37%` stream / `-0.89%` E2E** (not on default DF2 path, where `prose c=4` is `+7.53%` stream / `+3.52%` E2E). Parity `896/896`, long-ctx `12/12`, 31K soak `c=4` 300 s `0 err`.
- **DGX Spark GB10 121 GiB ([receipt](receipts/gb10-bq6k-bundled-df2-verify-20261206/RESULTS.md)):** `cea5baa9` with bundled `dflash2-nvfp4`, `--profile iterate` (ABBA + reversed retry), **no `2,200 MHz` GPU clock limit configured** (`board.csv` peak `2,190 MHz`), parity **560/560 `div=0`**. `c=1` stream vs `85d2c8607e`: `prose` **`+11.3%`**, `code` **`+2.21%`**. `c=4` cells were order-unstable / low-confidence.
- **RTX 5060 Ti 16 GB (`ea100a1e`):** fit check **PASS** (`14,018 / 16,311 MiB` VRAM, `1,833 MiB` free; 1 short greedy MTP request `--spec 8 --drafter mtp` returned HTTP 200, `64` tokens at `31.1 tok/s`). No ABBA, soak, or qualify run was performed on Pack B-Q6K on 16 GB.
- **RTX 5090 32 GB (`63b439c9`, [receipt](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md)):** cold ABBA vs `85d2c8607e` on pinned `63b439c9` (`--tier 32gb-5090`, 8K, `max_tokens=256`, `450 W` power limit / `600 W` stock default). Exact greedy parity **`896/896` wire (`0/14` div) + `12/12` HTTP**. **Faster on B-Q6K:** `prose c=1` **`+8.21%`** stream (`585.25` vs `540.83`), `prose c=8` **`+2.53%`** stream (`159.81` vs `155.87`), `code c=1` **`+3.69%`** stream / **`+1.44%`** E2E (`505.45` / `263.14`), `code c=8` `+0.46%` stream / `+0.47%` E2E (`154.83`), `conv c=8` `+0.71%` stream (`157.64`), `structured c=4` **`+1.57%`** stream / `+0.70%` E2E (`233.09`), `structured c=8` **`+1.62%`** stream (`154.59`). **Slower cells disclosed:** `conv c=1` **`-4.24%`** stream / **`-2.34%`** E2E (`493.63` / `259.78`), `conv c=4` **`-3.71%`** stream (`226.12`), `prose c=4` **`-2.42%`** stream (`238.94`, E2E `+0.01%`), `prose c=1` E2E **`-1.53%`** (`270.56` despite `+8.21%` stream), `structured c=1` **`-1.62%`** stream (`566.07`).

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

#### Optional Harness LoRA Adapters

**Default: off** (zero extra download, zero VRAM delta, 100% unchanged base recipe). Pass `--lora` (repeatable) as an opt-in experimental preset to merge one or more PEFT LoRA adapters at startup (`Q6_K -> Q8_0` dense promotion, **0% decode overhead**):

```bash
# Default (off — clean base model, no extra download)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt

# Opt-in experimental OMP preset (wolfiesch/Qwen4-35B-A3B-omp-v3-lora: +16.67 pp accuracy lift, 2.02x speedup inside OMP)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora omp

# Opt-in experimental Hermes preset (harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview: Hermes Agent adaptation / latency reduction)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora hermes

# Optional :scale suffix, custom HF repo, local PEFT directory, or stacked repeatable adapters
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora omp:0.8
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora owner/my-qwen4-lora:0.9
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora ./my-peft-lora
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora omp --lora hermes:0.5

# Optional: pre-stage during install and emit the launch command with --lora wired in
./scripts/install.sh --download-weights --lora omp
```

| Flag | Adapter & Upstream Author | Notes (`Q6_K -> Q8_0` load merge, `0%` decode overhead) |
|---|---|---|
| *(default, omitted or `--lora off`)* | Base `Qwen4-35B-A3B` | Default; clean base behavior, `0` extra download, `0 MiB` VRAM delta |
| `--lora omp` *(opt-in experimental)* | [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) (**`wolfiesch`**, Apache-2.0) | Opt-in OMP (`oh-my-pi`) coding-agent preset; verified `+16.67 pp` accuracy lift and `2.02x` speedup inside OMP |
| `--lora hermes` *(opt-in experimental)* | [`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview) (**`harness-hub`**, Apache-2.0) | Opt-in Hermes Agent adaptation / latency-reduction preset |

Cache & passthrough behavior: `tools/lora_resolve.py` checks local caches and Hugging Face Hub snapshots (requiring both `adapter_config.json` and `adapter_model.safetensors`) before downloading with `hf download`, passes absolute `DIR:SCALE` pairs to Basalt, honors `QWEN4_LORA` / `QWEN4_LORA_CACHE_DIR`, and leaves raw `-- --lora <dir:scale>` passthrough intact. All 5 pinned `aktor-lab/basalt` branches include load-time `--lora` merge support (`0` `.cu`/`.cuh` diffs, `0` `ptxas` diffs, default-OFF `KL = 0.0`, `GREEDY IDENTICAL` `--spec 0` vs `--spec 8`, `71.26%–72.67%` DFlash2 acceptance; see [dual-arch empirical gate receipt](receipts/blackwell-basalt-load-time-lora-20261211/README.md)); `tools/start.sh` checks `basalt --list-flags` before launch and stops with an actionable message if an older binary lacks `--lora`.

### 5. Verify Your Setup (`aktor-verify`)

With the server running, one command measures it and writes a sealed receipt (`receipt.json` plus a `receipt.png` card) into `./aktor-receipt-<date>-<id>/`. About 1 to 2 minutes, fully local, nothing is uploaded:

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8080/v1 --recipe ./Qwen4-Basalt-NVFP4/aktor.json \
  --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
```

`--engine-version` passes the Basalt commit you built (`./basalt` is your Basalt checkout; adjust the path). The Basalt server reports only its version number (`basalt 0.6.2`) rather than the commit, so without this flag aktor-verify cannot compare it with the recipe's commit and says so on the card (`server reports basalt 0.6.2`) without a warning; with the flag it compares commit with commit and flags a wrong checkout.

The card shows decode tok/s (1 request, greedy, code and prose), cold 8K prefill and time to first token, peak VRAM, 8 sanity checks and the weights check. Add `--weights` with the path to the pack the server loaded (here `./models/Qwen4-35B-A3B-NVFP4.basalt`) to hash it: the card says `verified` when it matches any supported pack (default Pack B-Q6K `abb82cb5…`, alternative `85d2c8607e`, or legacy `4c3f4dbf3b`), `declared` without `--weights`, and `mismatch` for any other file. Exit code `0` means all good, `2` a sanity check failed, `3` below the recipe's expected range, `1` a tool error. Receipts are self-reported: the SHA-256 seal shows the file was not edited after the run. No `uv`? See the [aktor-verify README](https://github.com/aktor-lab/aktor-verify) for `pipx` and plain `venv`.

Basalt reports no `reasoning_tokens`, and this recipe runs with thinking on, so the card's decode tok/s counts every generated token, thinking included. The manifest's floors are 80% of Aktor Lab's own runs on the engines `ENGINE_PIN.json` names: aktor-verify 0.1.5 on an RTX 5090 and an RTX 5060 Ti 16 GB, and aktor-verify 0.1.6 on a DGX Spark (the DGX Spark reference is the README-setup run: `8554b537`, legacy pack `4c3f4dbf3b`, external RadixArk drafter, pinned profile, [receipt](receipts/gb10-readme-setup-829a9755-20261205/RESULTS.md)); other cards have no reference yet.

On an RTX 5060 Ti, Basalt's first token takes about 1.9 s up to 8,193 prompt tokens and about 3.1 s from 8,194; aktor-verify 0.1.5 always sends exactly 8,192 prompt tokens, so its prefill number is stable, and your own prompts above 8,193 tokens land on the slower side.

<img src="assets/aktor-verify-sample-card.png" alt="aktor-verify sample card: RTX 5090, Qwen4-35B-A3B NVFP4 on Basalt" width="360">

Sample card from an RTX 5090: its 521 tok/s is code only after a short prompt, while the 589.1 tok/s below (engine `6bd4e414`, self-converted pack (sha256 `e8aa71d2…`), not the pinned setup) averages code, prose and structured output after an 8K prompt, and code alone measured 520 to 559 tok/s in that same [RTX 5090 receipt](receipts/rtx5090-rebase1263-wave8-kbt16-20261204/RESULTS.md).

---

## Verified 5-Card Benchmark Summary (Bit-Exact Greedy Parity)

> [!TIP]
> **NEW — PRO 6000 RC5 (`a012d6df`) + DGX Spark GB10 (`a771a29d0`: RC5 `48f559942` + Opt-In B2 `fp16_scaled` for `c>=8` & Opt-In B2_EXT `fp8_scaled` for `c>=64`) & 8-Slot 131K Multi-Image Crash Fix Across Blackwell (`27d7d9038`, `a012d6df`, `a771a29d0`, `63b439c9`), by Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`):**
> - **RTX PRO 6000 RC5 ([`a012d6df`](https://github.com/Maxrio9/basalt/commit/a012d6dfaec1a16a9a575a8881839817410976f0) on `qwen4-nvfp4-pro6000`, stock `600 W` / `3,090 MHz` max SM, Pack B-Q6K, Tier-3 qualify vs RC4 `5cb0ac3f`):** adds `dense_tc_mtile_smem_x=1` + `native_q80_unmasked_mma=1` on top of RC4 (`hc_fused_batched=1` + `dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32` + 5 M-RoPE fixes), delivering `0` ptxas spills, `704/704` bit-exact parity, **`618.81 tok/s`** `c=1` prose, **`+3.13%..+8.01%`** per-stream DF2 decode at `c=8..64` (`+6.13%..+7.23%` at `c=64`), **`+6.14%..+10.18%`** Plain at `c=64`, `18/18` long-context retrieval, and `218/218` 32K `c=8` 360 s soak (`0` errors, drift `-2.86%`) ([RC5 receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md)).
> - **DGX Spark GB10 ([`a771a29d0`](https://github.com/Maxrio9/basalt/commit/a771a29d018bdb3bd4368e6fc43c1803eabe05c6) on `qwen4-nvfp4-gb10`, `2,200 MHz` GPU clock limit, not stock clocks, Pack B-Q6K):** builds on `95ece74e7` / RC5 `48f559942` (coalesced split expert groups + packed NVFP4 stream scales, double-buffered warp-coalesced `cp.async` `gu`/`down` decode kernels, wide `32x64` INT8 TC `q80p_mmvq`, `dense_tc` M-tile with adaptive `smem_x=3` default on `sm_121`, and 6-line Windows `fseek64` loader fix `a230e1794`; `638/638` bit-exact flag-off parity, all 16/16 DF2 cells positive vs RC4 `7847797f0`: `c=1` `128.18 / 107.53 / 108.06 / 115.47` [`+2.17%..+2.27%`], `c=64` `+21.61%..+24.97%` stream / `+5.51%..+6.08%` E2E; [RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md)) with two **strictly opt-in fast-lossy GDN state modes (never default)**: B2 `--exp gdn_state_dtype=fp16_scaled` for `c>=8` (`+5.27%..+11.43%` at `c=8` 8K, `+21.76%..+23.90%` / `+4.77%` E2E at `c=64` 2K, B2 KL `0.0160/0.0212`, `12/12` retrieval, `111/111` 900 s soak; regresses `c=1` code `-5.96%`; [fp16s receipt](receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)) and **new B2_EXT `--exp gdn_state_dtype=fp8_scaled`** for high-concurrency `c>=64` only (`+32.88%` stream / `+7.60%` E2E at `c=64` 2K [`153.8–157.9` E2E; `+7.91%` stream / `+2.39%` E2E / `-900 MiB` vs `fp16_scaled`], B2_EXT primary KL `0.0262/0.0368`, PPL `1.0302/1.0450`, `prose_long` PPL `1.0580` caveat, `12/12` retrieval, `384/384` 300 s `c=64` soak [`1,152/1,152` needles]; `c=8` `-0.84%` vs `fp16_scaled`, `c=1` prose `-20.84%` vs `fp32`; [fp8s receipt](receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)). `tools/start.sh --tier spark` stays 100% exact FP32 by default and keeps explicit `--drafter dflash2-nvfp4` for bundled packs.
> - **Concurrent multi-image fix (`27d7d9038` on `qwen4-nvfp4`, `a012d6df` on `qwen4-nvfp4-pro6000`, `63b439c9` on `qwen4-nvfp4-rtx5090`, `a771a29d0` on `qwen4-nvfp4-gb10`):** 5 host-only M-RoPE / `slot_read` commits eliminate the illegal memory access (`never rang`) crash under concurrent 8-slot `131K` image+text waves (`26/26 HTTP 200`, `0` errors in both `--vision dynamic` and `--vision cpu`; [PRO 4000–5000 / `sm_120` receipt](receipts/sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md), [GB10 RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md)).
>
> **RTX 5090 only: RC3 `sm_120` stack [`63b439c9`](https://github.com/Maxrio9/basalt/commit/63b439c998e2352d31b1dd4d4dc399c2fe787dc2) on [`qwen4-nvfp4-rtx5090`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-rtx5090)** (RC3 `96d5198d` = `d3ddafb4` + 11 RC3 commits + `d72817f5`, plus 5 host-only upstream M-RoPE / `slot_read` fixes for concurrent image+text requests at long context; zero kernel edits, bit-exact on text, speed-neutral), by Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`); the `q80p_center_seed` + `batch_vhead_screen` pair is by [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License). Measured on `96d5198d` against `d3ddafb4` on the README setup (`tools/start.sh --tier 32gb-5090`, pack `85d2c8607e`, profile `2a49b086…`, 8K prompts, cold ABBA): with drafts **+2.0 to +3.0%** at one request (stream decode prose / code / conv / structured **584.92 / 585.74 / 595.90 / 538.31 tok/s**, `+3.01` / `+2.64` / `+2.01` / `+2.81%`) and **+6.3 to +8.7% per stream** at eight requests (**160.01 / 154.63 / 154.49 / 151.62 tok/s** per stream, `+6.82` / `+8.68` / `+8.11` / `+6.25%`); plain (`--spec 0`) unchanged; at the 450 W power limit (default 600 W). Greedy output is identical to `d3ddafb4` in every mode (`896/896` tokens per mode) ([RC3 receipt](receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md)). **Pack B-Q6K (`abb82cb5`) on pinned `63b439c9`** (`450 W` cap / `600 W` default): `896/896` wire + `12/12` HTTP exact parity; `c=1` stream `prose` **`585.25` (`+8.21%`)** / `code` **`505.45` (`+3.69%`)** / `conv` `493.63` (`-4.24%`) / `structured` `566.07` (`-1.62%`) vs `85d2c8607e` ([Pack B-Q6K receipt](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md)).
>
> **Unified RC2 + auto-default DFlash2 [`d3ddafb4`](https://github.com/Maxrio9/basalt/commit/d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c) on `qwen4-nvfp4` and `qwen4-nvfp4-pro6000` (16 GB `qwen4-nvfp4-opt-candidates` is on `ea100a1e`, RC2 stack `6278d542` + two serve fixes, without the auto-default, because the auto-default was not exact on the 16 GB bundled pack; GB10 is on RC3 `cea5baa9` with bundled `dflash2-nvfp4`), by Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`):** RC2 `6278d542` (wide `M=16/32/64` `Q8_0` LM head + Strike #1 `c=1` decode fusion + slot-0 `ple_prev` fix + Linux `MADV_RANDOM` 16 GB fix) plus a host-only rule that selects `dflash2-nvfp4` automatically on one-card servers loading a pack with a bundled DFlash2 section (`--drafter`, `--dflash2 <dir>` and `--spec 0` still override). Zero kernel edits.
> - **RTX 5090 32 GB, stock clocks, power limit 450 W (default 600 W), `d3ddafb4` + bundled-DF2 pack `85d2c8607e`, `basalt-bench --community` (cold `community-1`, engine args `--gpu 0 --max-context 66661 --kv int8`, not the `--tier 32gb-5090` launch):** with **zero extra flags**, per workload vs upstream `main` `9de6226b27`: prose **454.2 vs 407.6 (+11.4%)**, conv **531.2 vs 502.1 (+5.8%)**, struct **1,190.9 vs 1,035.4 (+15.0%)** (code is not part of `community-1`); the tool's struct-weighted community composite (~75% of decoded tokens are greedy `T=0` struct, while conv and prose are sampled at `T=0.6`) is `877.4` vs `791.3` (`+10.9%`). `default == --drafter dflash2-nvfp4 == --spec 0` on `11/11` rows / **`3,840/3,840` tokens bit-exact** ([receipt](receipts/rtx5090-rc2-auto-df2-default-vs-main-85d2c860-20261205/RESULTS.md)). Matched warm decode-only ABBA (`--drafter dflash2-nvfp4`): prose **451.5** (`+5.4%`), conv **565.9** (`+19.6%`), struct **1,197.5 vs 1,039.3 (+15.2%)**; struct-weighted overall `901.5` vs `789.2` (`+14.2%`); the legacy `4c3f4dbf3b` pack + external DF2 reaches `889.6` overall and is bit-identical to the bundled pack ([receipt](receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)). **Built-in MTP still beats DFlash2 on prose** (`502.8` vs `454.2`/`451.5`) — see the [per-workload note](#per-workload-reporting-where-mtp-still-beats-dflash2).
> - **RTX PRO 6000 96 GB, calibrated 8K DF2:** **606.84 tok/s** `c=1`, **2,392.28 tok/s** `c=64` decode (`+10.06%` vs RC1 `4e74c440`), **`35,872/35,872`** bit-exact — measured on engine `6278d542` (binary `a47d58bb…`), not `d3ddafb4`, with the legacy `4c3f4dbf3b` pack (sha256 `1352133c…`) + external RadixArk drafter and expert profile `ac2ea854…` (`81,940 B`), not the pinned bundled `85d2c8607e` + `2a49b086…`; **not yet re-measured** on the pinned setup ([receipt](receipts/rtxpro6000-rc2-unified-stack-6278d542-20261205/RESULTS.md)).
>
> **Previous Champions — Qwen4 RC1 Unified [`6278d542`](https://github.com/Maxrio9/basalt/commit/6278d54247f615a6103b7b917b87d6d173cfa13d) (`release/qwen4-rc1-unified`) on PRO 6000; Wave-8 + upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main` (`9de6226b`) unified champion [`6fea4593`](https://github.com/Maxrio9/basalt/commit/6fea45931921c69e71ea48935dcafc3044f28420) on 16 GB, Wave-8 `6bd4e41480` (`kBT=16/64` + A3B `hc_fused` router + `zero_slot` multi-request race fix) on 32 GB (Lasse `Maxrio9` / `@lasse_ai` & Niklas Lenz `Nipale-ai` / `@niklaslenz_ai`):**
> - **RTX PRO 6000 96 GB (`qwen4-nvfp4-pro6000`, Qwen4 RC1 Unified `4e74c440`, official `#1263` pack, full Tier-3 qualification — [receipt](receipts/rtxpro6000-rc1-unified-4e74c440-20261204/RESULTS.md)):** **100% exact greedy parity** (`--deterministic-parity`) — cold A/A `1024/1024` solo + `512/512` `c=4` BGEN; `1024/1024` solo + `zero_slot` vs `1a4c7f07` `--spec 0` across `spec 0` / MTP / DFlash2; 32K `int8` QSA `128/128`; partial-residency `c=64` (`--expert-cache 4096 --mmap-experts`) `4096/4096` IDs + `2048/2048` 2-wave slot reuse with `33.62M` CPU expert misses. **Prefill:** 32K / 131K `int8` QSA 2-blocks/SM **~22.1K / ~21.6K tok/s** (TTFT `1.48 s` / `6.06 s`). **Decode (8K DFlash2 stream, Tier-3 cold ABBA):** **493.02** / **227.66** / **151.50 tok/s** `c=1/4/8` at `23,126 MiB` peak, neutral within ~1% vs `1a4c7f07` and speed-neutral vs `6fea4593` — so the `6fea4593` high-concurrency fields carry over: **1,215.40 tok/s** `c=8` agg decode, **1,707.09** `c=32` and **2,114.45 tok/s** `c=64` agg decode (`678.53` E2E) at `37,306 MiB` with `0` OOMs ([`6fea4593` receipt](receipts/rtxpro6000-official1263-wave8-champion-6fea4593-20261204/RESULTS.md)).
> - **RTX 5060 Ti 16 GB (8K DFlash2, `--kv int8 --kv-resident 0 --exp df2_max_t=8,a3b_down_stream_min=65`):** `c=1` **104.8 / 105.9 / 103.8 / 123.6 tok/s** decode (prose / code / conv / structured); `c=4` agg **154.4 / 152.7 / 152.5 / 165.7**; `c=8` agg **195.1 / 183.4 / 190.3 / 203.1**, measured on the previous 16 GB setup (not the current pin): official `85d2c8607e` pack + engine `6278d542` + expert profile `2a49b086…` (`40,980 B`) + external RadixArk drafter via `--dflash2`, stock clocks (180 W), 8,192-token prompts, 256 greedy tokens; greedy parity vs `--spec 0`: `3,938/3,938` with `--deterministic-parity` (incl. 8 concurrent streams); the default launch (`tools/start.sh`, no `--deterministic-parity`) is exact at `c=1` (`3,072/3,072`), while `c=4` / `c=8` drift from `--spec 0` with batch windows (`9,272/11,693` / `21,810/23,102`, each mode repeatable) ([receipt](receipts/rtx5060ti-16gb-shipped-config-requalify-20261205/RESULTS.md)). The earlier, higher 16 GB DFlash2 numbers came from a different expert profile (`ac2ea854…`, `81,940 B`, on engine `6fea4593` with an earlier pre-bundled pack — [old receipt](receipts/rtx5060ti-16gb-wave8-champion-6fea4593-20261204/RESULTS.md)); the current 16 GB pin (`ea100a1e`) now uses that profile. It changes greedy output relative to `2a49b086…` on the official pack; the re-pin checks compared each profile with itself, not output quality across profiles ([re-pin receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md)). *Informational, different harness:* aktor-verify 0.1.5 on the official `85d2c8607e` pack + `6278d542` (`c=1`, greedy, thinking on, 8K) measured code `101.5–102.5` / prose `106.1–106.3 tok/s` decode. The 128K MTP recipe (`103.12 tok/s`, `<=14.4 GiB`; measured on engine `9e738488` with a self-converted pack (sha256 `e8aa71d2…`, not `85d2c8607e`); not yet re-measured on `85d2c8607e` + `6278d542`) stays the long-context choice.
> - **RTX 5090 32 GB (`qwen4-nvfp4` @ `6bd4e414` with a self-converted pack (sha256 `e8aa71d2…`), not the pinned `63b439c9` / `96d5198d` + `85d2c8607e` (or the previous pin `d3ddafb4`), not re-measured there; Wave-8 `df2_max_t=40,q80p_2048=1`, stock clocks, power limit 450 W (default 600 W)):** **+9–12% `c=1` decode** over `40b56029` in same-session calibrated (`589.14` `c=1` decode / `344.24` E2E, `598.07` `c=4` decode, `578.61` `c=8` decode) and fixed-prompt `bench_exact.py` (`658.56` `c=1`, `489.53` `c=4`, `543.78` `c=8`), `zero_slot` multi-request race fixed, `1024/1024` parity + `1280/1280` multi-request reset parity. *(Earlier pre-`#1263` pack `40b56029` receipt: `607.83` `c=1` / `485.12` `c=4` / `546.78` `c=8` agg.)*
> - **RTX PRO 4500 32 GB (`qwen4-nvfp4` @ `4e74c440`, Wave-8 + `zero_slot` race fix):** **358.30 tok/s** `8k-c1` (`354.73` pooled), **523.00 tok/s** `8k-c4` agg, **356.69 tok/s** `32k-c1` (`355.54` pooled), and **491.33 tok/s** `32k-c4` agg (`480.60` pooled, `q80p_2048=0` + `--vram-reserve-mib 5600`) at `<=26.6 GiB` peak VRAM (`--kv int8 --ple-io direct --expert-cache 10240 --max-running 4 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1`), `512/512 (100%)` parity + `--deterministic-parity` multi-request race fixed.
> - **DGX Spark GB10 121 GiB (`qwen4-nvfp4-gb10`, pinned [`cea5baa9`](https://github.com/Maxrio9/basalt/commit/cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72) with bundled `dflash2-nvfp4`):** Pack B-Q6K vs `85d2c8607e` on `cea5baa9` (`--profile iterate`, no `2,200 MHz` GPU clock limit configured, `board.csv` peak `2,190 MHz`, `560/560` parity `div=0`, [receipt](receipts/gb10-bq6k-bundled-df2-verify-20261206/RESULTS.md)): `c=1` stream prose **+11.3%**, code **+2.21%**; `c=4` cells were order-unstable / low-confidence. Earlier README-setup `aktor-verify 0.1.6` on `8554b537` (legacy pack `4c3f4dbf3b` + external RadixArk drafter, `2,200 MHz` GPU clock limit via `nvidia-smi -lgc`, 1 request at 8K, [receipt](receipts/gb10-readme-setup-829a9755-20261205/RESULTS.md)): decode code **99.72** / prose **119.80 tok/s**, 8K prefill **3,963 tok/s** (`cea5baa9` on the same legacy setup: code `93.66` / prose `113.97 tok/s`). Earlier `cea5baa9` Tier-3 qualify ([receipt](receipts/gb10-n1-cea5baa9-df2-exact-auto-tier3-20261205/RESULTS.md)) measured 8K DFlash2 `c=1` per-stream prose **109.56** / code **106.19** / conv **108.28** / structured **102.53 tok/s** on an unidentified `45,361,087,898 B` pack + external drafter and profile `ac2ea854…`. Earlier `40b560297b` figures (`93.45 tok/s` `c=1` balanced default, `91.63` `c=4`, `102.62` `c=8`, `95.14` at 32K, `90.75` at 128K, `100.77` solo `c=1`) were measured on an unhashed pack + external drafter.

### Per-Workload Results: RTX PRO 6000 RC5 (`a012d6df`, Stock `600 W`) & DGX Spark GB10 (`a771a29d0` / `95ece74e7` / RC5 `48f559942`, `2,200 MHz` Clock Limit)

All rows report `prose`, `code`, `conv`, and `structured` separately (no composite headlines).

#### RTX PRO 6000 Blackwell 96 GB — RC5 `a012d6df` vs RC4 `5cb0ac3f` (Stock `600 W` / `3,090 MHz` max SM, Pack B-Q6K, 8K, `max_tokens=256`, `--max-running 64`, Bundled DFlash2 Cold ABBA; [receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md))

| Concurrency | prose (tok/s, Δ) | code (tok/s, Δ) | conv (tok/s, Δ) | structured (tok/s, Δ) |
|---:|---:|---:|---:|---:|
| `c=1` | **618.81** (+0.23%, overlap) | 465.16 (-0.10%) | 455.32 (-4.42%, overlap) | **554.06 (+0.39%, above)** |
| `c=8` | **156.80 (+7.05%)** | **167.19 (+5.06%)** | 170.50 (+5.76%) | **177.67 (+5.72%)** |
| `c=16` | 105.34 (+3.13%) | **111.63 (+5.56%)** | **114.16 (+5.92%)** | **118.50 (+5.72%)** |
| `c=32` | **75.17 (+4.88%)** | **74.56 (+5.06%)** | **74.58 (+6.24%)** | **74.31 (+8.01%)** |
| `c=64` | **45.73 (+6.13%)** | **46.45 (+6.15%)** | **46.41 (+6.40%)** | **45.39 (+7.23%)** |

*(Stock `600 W` / `3,090 MHz` max SM; Plain `--spec 0`: `+0.15%..+0.82%` at `c=1`, `+0.70%..+1.08%` at `c=16`, `+1.15%..+4.46%` at `c=32`, `+6.14%..+10.18%` at `c=64`, with `n=4` cold `c=8` ABBA `sep=overlap` across all 4 workloads. `0` ptxas spills; `704/704` bit-exact greedy parity; `18/18` 16K–127K retrieval; `218/218` 32K `c=8` 360 s soak.)*

#### DGX Spark GB10 121 GiB — Default (Exact Parity: `a771a29d0` / `95ece74e7` / RC5 `48f559942` vs RC4 `7847797f0`, `2,200 MHz` GPU Clock Limit via `nvidia-smi -lgc 0,2200`, Active-Median `2,184.0 MHz`, Not Stock Clocks; Pack B-Q6K, Bundled `dflash2-nvfp4` Cold ABBA; [RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md))

| Concurrency | prose (tok/s, Δ) | code (tok/s, Δ) | conv (tok/s, Δ) | structured (tok/s, Δ) |
|---:|---:|---:|---:|---:|
| `c=1` (8K) | **128.18 (+2.24%)** | **107.53 (+2.18%)** | **108.06 (+2.27%)** | **115.47 (+2.17%)** |
| `c=4` (8K) | **59.84 (+10.85%)** | **51.87 (+14.66%)** | **54.78 (+7.42%)** | 56.05 (+3.38%) |
| `c=8` (8K) | **34.09 (+2.96%)** | **35.85 (+2.56%)** | **35.96 (+2.32%)** | **34.34 (+3.57%)** |
| `c=64` (2K) | **8.81 (+23.48%)** | **9.21 (+24.97%)** | **9.02 (+24.09%)** | **8.44 (+21.61%)** |

*(All 16/16 DF2 cells are positive on both stream and E2E; `c=64` E2E `+5.51%..+6.08%`. `576/576` exact greedy parity + `638/638` exact flag-off parity on `a771a29d0` / `95ece74e7`; `12/12` 32K/128K retrieval; `110/110` 900 s `c=8` 32K soak (`330/330` needles); `26/26` 8-slot `131K` multi-image repro in both `--vision dynamic` and `--vision cpu`.)*

#### DGX Spark GB10 121 GiB — Optional Flagged Fast (Measured KL: `fp16_scaled` for `c>=8`, `fp8_scaled` for `c>=64`, Never Default; `2,200 MHz` GPU Clock Limit via `nvidia-smi -lgc 300,2200`, `stock: false`, Not Stock Clocks; [fp16s receipt](receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md) · [fp8s receipt](receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md))

| Opt-In Flag & Scope | Concurrency | prose (tok/s, Δ) | code (tok/s, Δ) | conv (tok/s, Δ) | structured (tok/s, Δ) | E2E Δ (`pcc` mean) | Measured KL (Full Panel) |
|---|---:|---:|---:|---:|---:|---:|---|
| `fp16_scaled` (`c>=8`, B2) | `c=8` (8K) | **34.74 (+5.27%)** | **36.80 (+8.17%)** | **36.51 (+11.43%)** | **34.52 (+10.29%)** | **+1.97%** | Primary `mean KL 0.0160 / up95 0.0212` (`<= 0.03`), `PPL 1.0110 / up95 1.0204` (`<= 1.05`) |
| `fp16_scaled` (`c>=8`, B2) | `c=64` (2K) | **10.30 (+21.76%)** | **10.87 (+23.66%)** | **10.66 (+23.90%)** | **9.98 (+21.94%)** | **+4.77%** (`151.7–155.7 tok/s`) | Worst slices: `prose KL up95 0.0279`, `conv PPL up95 1.0316`; `structured 0.00007` (B1, `100%` top-1) |
| `fp8_scaled` (`c>=64` only, B2_EXT) | `c=32` (2K) | **18.04 (+26.15%)** | **19.52 (+28.34%)** | **18.41 (+25.24%)** | **17.14 (+24.98%)** | **+7.30%** | Primary `mean KL 0.0262 / up95 0.0368` (`<= 0.05`), `PPL 1.0302 / up95 1.0450` (`<= 1.05`, `95.70%` top-1) |
| `fp8_scaled` (`c>=64` only, B2_EXT) | `c=64` (2K) | **11.21 (+31.73%)** | **11.86 (+33.71%)** | **11.26 (+33.20%)** | **10.79 (+31.83%)** | **+7.60%** (`153.8–157.9 tok/s`) | `conv` (`up95 PPL 1.0493`), `code` (`1.0057`), `structured` (`100%` top-1) PASS; **`prose_long` PPL `1.0580` (`up95 1.0580 > 1.05`)** |

*(Neither flag is enabled by default in `tools/start.sh --tier spark` or shown on the preview banner. `fp16_scaled` [active-median `2,177.0 MHz`, `12/12` 32K/128K retrieval, `111/111` 900 s `c=8` 32K soak (`333/333` needles, `+2.42%` drift)] regresses `c=1` DF2 `code` by **`-5.96%`**. `fp8_scaled` [active-median `2,171.0–2,177.0 MHz`, `12/12` 32K/128K retrieval, `384/384` 300 s `c=64` 2K soak (`1,152/1,152` needles, `+1.54%` drift); `+7.91%` stream / `+2.39%` E2E / `-900 MiB` vs `fp16_scaled` at `c=64`] is strictly scoped to high-concurrency `c>=64`: `c=8` is **`-0.84%`** vs `fp16_scaled`, `c=1` `prose` is **`-20.84%`** vs `fp32`, and `prose_long` sits at PPL **`1.0580`**.)*

### Per-workload reporting: where MTP still beats DFlash2

> [!IMPORTANT]
> We do not headline a bare `community-1` overall. `community-1` overall is token-weighted and **~75% of its decoded tokens are `struct`** (greedy, `T=0`), where DFlash2 accepts ~92% of drafts; `conv` and `prose` are sampled at `T=0.6` with a clock seed. A struct-heavy overall therefore hides the prose/conv picture. RTX 5090 32 GB, stock clocks, power limit 450 W (default 600 W), Unified RC2 (`6278d542` / `d3ddafb4`), `community-1` fixtures (`conv`, `struct`, `prose`; `code` is not part of `community-1`):
>
> | Mode (RTX 5090, `community-1`) | prose | conv | struct | `basalt-bench` community composite (struct-weighted) | Harness / receipt |
> |---|---:|---:|---:|---:|---|
> | **RC2 + built-in MTP** (legacy `4c3f4dbf3b` pack, no DF2 section) | **502.8** | **539.3** | 691.0 | 638.8 | cold `community-1`, single unbracketed leg P2 ([receipt](receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)) |
> | **RC2 + DFlash2**, zero-flag default (bundled pack `85d2c8607e`) | 454.2 | 531.2 | **1,190.9** | 877.4 | `basalt-bench --community`, engine args `--gpu 0 --max-context 66661 --kv int8`, cold ABBA mean ([receipt](receipts/rtx5090-rc2-auto-df2-default-vs-main-85d2c860-20261205/RESULTS.md)) |
> | **RC2 + DFlash2**, `--drafter dflash2-nvfp4` | 451.5 | 565.9 | **1,197.5** | 901.5 | warm decode-only ABBA Y2/Y3 ([receipt](receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)) |
>
> - **Prose: MTP wins** — `502.8` vs DFlash2 `454.2` cold (`-9.7%` for DF2) and `451.5` warm decode-only.
> - **Conv: MTP wins on the like-for-like cold preset** — `539.3` vs DF2 `531.2`; the warm decode-only harness reaches `565.9`, but its absolute values are not interchangeable with cold community rows.
> - **Struct: DFlash2 wins by ~1.7x** — `1,190.9`–`1,197.5` vs MTP `691.0`, which is what drives the overall.
> - The MTP leg is a single unbracketed run and conv/prose are sampled at `T=0.6`, so treat the prose/conv gaps as indicative. Until DFlash2 reaches prose/conv parity or adaptive drafter gating lands, prose- or chat-heavy single-user deployments may prefer built-in MTP (`--drafter mtp`; on the bundled pack, the auto default is DFlash2), and structured-output / agentic workloads should keep the DFlash2 default.

Earlier DGX Spark runs (`8554b537` legacy-pack `aktor-verify` and prior receipts) used a `2,200 MHz` GPU clock limit (`nvidia-smi -lgc`); the `cea5baa9` bundled-drafter Pack B-Q6K verification run had no `2,200 MHz` GPU clock limit configured (`board.csv` peak `2,190 MHz`, `--profile iterate`). RTX 5090 runs used a `450 W` power limit (default `600 W`). The other RTX cards had no clock or power limit configured. All results below are measured with `0 MHz` OC offsets, cold engine launches, exact token-ID prompt depths, `--prompt-cache 0`, `--answer-room 0` (HTTP), and **100% bit-exact greedy token-ID parity** (against upstream `#1263` `af7153c7` / `40b560297b` `--spec 0` for `#1263` rebase & Wave-8 builds `6bd4e414` / `40b56029`, `6bd4e41480` `--spec 0` for the `6fea4593` Wave-8 + `main` champion, `1a4c7f07` `--spec 0` for the `4e74c440` RC1 Unified build, and against pinned control `9e738488` for pre-rebase builds). The 16 GB DFlash2 recipe is exact at `c=4` / `c=8` only with `--deterministic-parity`; its default launch is exact at `c=1` (see section 5).

| GPU Tier | VRAM / Arch | Public Engine Branch / Commit | Speculative Mode & Placement | 8K `c=1` Decode | 8K `c=4` / `c=8` Agg | Long-Context `c=1` | Peak Memory | Parity & Receipt |
|---|---|---|---|---:|---:|---|---:|---|
| **RTX 5090 32 GB — Pack B-Q6K vs `85d2c8607e` (`63b439c9`)** | 32 GB GDDR7 (`sm_120`), power limit 450 W (default 600 W) | [`qwen4-nvfp4-rtx5090`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-rtx5090) ([`63b439c9`](https://github.com/Maxrio9/basalt/commit/63b439c998e2352d31b1dd4d4dc399c2fe787dc2), RC3 `96d5198d` + multi-image fix) | `tools/start.sh --tier 32gb-5090` (Pack B-Q6K `abb82cb5`, profile `2a49b086…`, `df2_max_t=40,df2_solo_policy=0,q80p_2048=1`); cold ABBA vs `85d2c8607e`, 8K prompts, per workload | DF2 stream prose / code / conv / structured **585.25** (`+8.21%`) / **505.45** (`+3.69%`) / `493.63` (`-4.24%`) / `566.07` (`-1.62%`) | DF2 `c=4` per stream `238.94` (`-2.42%`) / `216.97` (`-0.39%`) / `226.12` (`-3.71%`) / **233.09** (`+1.57%`); `c=8` per stream **159.81** (`+2.53%`) / **154.83** (`+0.46%`) / **157.64** (`+0.71%`) / **154.59** (`+1.62%`) | — | `22,828 MiB` (DF2) | `896/896` wire + `12/12` HTTP exact · [receipt](receipts/rtx5090-63b439c9-bq6k-speed-20261208/RESULTS.md) |
| **RTX 5090 32 GB — RC3 vs `d3ddafb4` (`85d2c8607e`)** | 32 GB GDDR7 (`sm_120`), power limit 450 W (default 600 W) | [`qwen4-nvfp4-rtx5090`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-rtx5090) ([`63b439c9`](https://github.com/Maxrio9/basalt/commit/63b439c998e2352d31b1dd4d4dc399c2fe787dc2) host-only multi-image fix on RC3 `96d5198d`; speeds measured on `96d5198d` with pack `85d2c8607e`) | `tools/start.sh --tier 32gb-5090` (bundled-DF2 pack `85d2c8607e`, profile `2a49b086…`, `df2_max_t=40,df2_solo_policy=0,q80p_2048=1`); cold ABBA `96d5198d` vs `d3ddafb4`, 8K prompts, per workload | DF2 stream prose / code / conv / structured **584.92 / 585.74 / 595.90 / 538.31** (`+2.0` to `+3.0%`) | DF2 `c=8` per stream **160.01 / 154.63 / 154.49 / 151.62** (`+6.3` to `+8.7%`); plain unchanged | — | `21,484 MiB` (DF2) | `896/896` per mode vs `d3ddafb4` · [receipt](receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md) |
| **RTX 5090 32 GB — `community-1`** | 32 GB GDDR7 (`sm_120`), stock clocks, power limit 450 W (default 600 W) | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`d3ddafb4`](https://github.com/Maxrio9/basalt/commit/d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c) Unified RC2, the previous RTX 5090 pin) | Bundled-DF2 pack `85d2c8607e`, **no extra flags** (auto `dflash2-nvfp4`); `basalt-bench --community`, engine args `--gpu 0 --max-context 66661 --kv int8` (not the `--tier 32gb-5090` launch), default flags, cold: prose **454.2** (`+11.4%`) / conv **531.2** (`+5.8%`) / struct **1,190.9** (`+15.0%`) vs `main`; community composite (struct-weighted) `877.4` (`main` `791.3`) · decode-only `--drafter dflash2-nvfp4`: prose **451.5** / conv **565.9** / struct **1,197.5**; overall `901.5` (`main` `789.2`) · MTP prose `502.8` / conv `539.3` beats DF2 ([note](#per-workload-reporting-where-mtp-still-beats-dflash2)) | — (`c=1` only) | prefill `pp16K` `17,789` / `pp64K` `18,528 tok/s` (equal to `main` within noise) | — | `3,840/3,840` bit-exact vs `--spec 0` · [receipt](receipts/rtx5090-rc2-auto-df2-default-vs-main-85d2c860-20261205/RESULTS.md) · [receipt](receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md) |
| **RTX 5090 32 GB** | 32 GB GDDR7 (`sm_120`), stock clocks, power limit 450 W (default 600 W) | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`6bd4e414`](https://github.com/Maxrio9/basalt/commit/6bd4e4148035c62dc48501e44976f39dec952ab3)) with a self-converted pack (sha256 `e8aa71d2…`); not the pinned `63b439c9` / `96d5198d` + `85d2c8607e` (or the previous pin `d3ddafb4`), not re-measured there | DFlash2 (`df2_max_t=40,df2_solo_policy=0,q80p_2048=1` at 8K), `10,240/10,240` resident, `--kv int8`, `--ple-io direct` | **589.1 tok/s** calibrated decode (`+9–12%` vs `40b56029`; `344.2` E2E) · **658.6 tok/s** fixed-prompt `bench_exact.py` *(prior `40b56029` pre-`#1263` pack: `607.83`)* | **598.1** (`c=4`) / **578.6** (`c=8`) cal decode (`446.3` / `492.1` E2E) · `489.5` / `543.8` fixed-prompt *(prior `40b56029`: `485.12` / `546.78`)* | **64K:** `425.48` · **512K:** `335.41 tok/s` *(Wave-4 receipt: engine `private lab engine` `4849207c8`, not `d3ddafb4`; `df2_max_t=8`)* | 21.4–21.7 GiB (8K) · 26.5 GiB (512K) | `1024/1024` bit-exact + `1280/1280` `zero_slot` reset · [Wave-8 Receipt](receipts/rtx5090-rebase1263-wave8-kbt16-20261204/RESULTS.md) · [Prior `40b56029` receipt](receipts/rtx5090-rebase1263-carbon2-20261204/RESULTS.md) |
| **RTX PRO 6000 96 GB** | 96 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4-pro6000`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-pro6000) ([`4e74c440`](https://github.com/Maxrio9/basalt/commit/4e74c440c1feafe52050b5a7c81c3d1e988e2bcc) RC1 Unified; speed fields from [`6fea4593`](https://github.com/Maxrio9/basalt/commit/6fea45931921c69e71ea48935dcafc3044f28420), speed-neutral) | Official `#1263` pack: DFlash2 (`--exp a3b_down_stream_min=65,df2_max_t=8,q80p_2048=0`) or MTP (`--drafter mtp`), `10,240/10,240` resident, `--kv int8`, `--ple-io direct` | **493.03 tok/s** DFlash2 decode (`329.32` E2E) · **481.31** MTP decode (`323.24` E2E) *(Tier-3 cold ABBA)* | **957.52** / **1,215.40** DFlash2 decode (`485.78` / `551.71` E2E) · **1,707.09** `c=32` / **2,114.45** `c=64` decode (`624.63` / `678.53` E2E) | **131K:** `~21.6K tok/s` `int8` QSA prefill (TTFT `6.06 s`) · **32K:** `~22.1K tok/s` (TTFT `1.48 s`) · `c=32/64` at `16K` ctx | 23,126 MiB (8K) · 37,306 MiB (`c=64`, `0` OOMs) | RC1: `1024/1024` solo + `zero_slot`, `512/512` `c=4` BGEN, 32K QSA `128/128`, `c=64` partial-residency `4096/4096` + `2048/2048` slot reuse (`spec=0`, MTP, DFlash2) · [RC1 `4e74c440` receipt](receipts/rtxpro6000-rc1-unified-4e74c440-20261204/RESULTS.md) · [`6fea4593` receipt](receipts/rtxpro6000-official1263-wave8-champion-6fea4593-20261204/RESULTS.md) · [Prior `6bd4e414` receipt](receipts/rtxpro6000-official1263-wave8-6bd4e414-20261204/RESULTS.md) |
| **RTX PRO 4500 32 GB** | 32 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`4e74c440`](https://github.com/Maxrio9/basalt/commit/4e74c440c1feafe52050b5a7c81c3d1e988e2bcc)) | DFlash2 (`df2_max_t=8,df2_solo_policy=0,q80p_2048=1`; `q80p_2048=0` for 32K `c=4`), `10,240/10,240` resident, `--kv int8`, `--ple-io direct` (`<=26.6 GiB` desktop cap) | **358.30 tok/s** (`354.73` pooled) | **523.00 tok/s** (`8k-c4` agg) | **32K:** `356.69 tok/s` (`c=1`) · `491.33 tok/s` (`c=4` agg, `q80p_2048=0`) | 24.7 GiB (8K) · 25.9 GiB (32K `c=4`, `<=26.6 GiB`) | `512/512` bit-exact + `zero_slot` `--deterministic-parity` fix · [Receipt](receipts/rtx-pro-4500-rebase1263-wave8-20261204/RESULTS.md) |
| **DGX Spark GB10 121 GiB** | 121 GiB LPDDR5X (`sm_121`), `2,200 MHz` GPU clock limit (`nvidia-smi -lgc`, not stock clocks) | [`qwen4-nvfp4-gb10`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-gb10) ([`5095a549d`](https://github.com/Maxrio9/basalt/commit/5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e), RC + opt-in Tier-B1 prefill + hybrid suffix + opt-in `fp16_scaled` / `fp8_scaled`) | Bundled `dflash2-nvfp4` (Pack B-Q6K), `10,240/10,240` resident, zero-copy `--ple-io mapped`, `--exp q80p_2048=1`, hybrid suffix `--suffix-draft 3` ON by default (`--suffix-draft 0` opt-out; exact FP32 `OFF=0` default; opt-in Tier-B1 `prefill_p2=1` / `prefill_l2_strip=1`, opt-in `c>=8` `fp16_scaled`, `c>=64` `fp8_scaled`) | Default exact FP32 `OFF=0` (RC5 `48f559942` vs RC4 `7847797f0`, 8K DF2 stream, prose / code / conv / structured): **128.18 / 107.53 / 108.06 / 115.47 tok/s** (`+2.17%..+2.27%`); previous pin RC `278683867` prefill ABBA **4K `+2.181%`** / **8K `+0.896%`**, `basalt-bench -t struct` `246.2 tok/s`, matched copy-paste/edit **`+13.24%` / `+12.12%` / `+6.15%`** | Default: `c=4` **59.84 / 51.87 / 54.78 / 56.05** · `c=8` **34.09 / 35.85 / 35.96 / 34.34** · `c=64` (2K) **8.81 / 9.21 / 9.02 / 8.44** (`+21.61%..+24.97%`). Opt-in `fp16_scaled` (`c>=8`, B2 KL `0.0160/0.0212`): `c=8` `+5.27%..+11.43%`, `c=64` `+21.76%..+23.90%` (`151.7–155.7` E2E). Opt-in `fp8_scaled` (`c>=64` only, B2_EXT KL `0.0262/0.0368`, `prose_long` PPL `1.0580`): `c=64` `+32.88%` stream / `+7.60%` E2E (`153.8–157.9` E2E) | **32K:** `4,304–4,326 tok/s` prefill, `110.8–141.4 tok/s` decode · **128K:** `4,092–4,103 tok/s` prefill, `84.9–121.2 tok/s` decode (`12/12` needles; previous pin `278683867` NIAH `3/3` at 4K/8K/13K) | `37.2–43.8 W` · `>=49.1 GiB` free (soak) · 0 memory-guard kills | `256/256` (`8/8` cells) + `736/736` + `638/638` + `576/576` exact parity · `4/4` 8K/16K RC soak · `12/12` previous RC soak · `110/110` & `111/111` 900 s `c=8` soak · `384/384` (`1,152/1,152`) 300 s `c=64` soak · `26/26` 8-slot `131K` multi-image repro · [RC `5095a549d` receipt](receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md) · [Previous RC `278683867` receipt](receipts/gb10-basalt-rc-278683867-20261209/README.md) · [RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md) · [fp16s receipt](receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md) · [fp8s receipt](receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md) |
| **RTX 5060 Ti 16 GB** | 16 GB GDDR7 (`sm_120`) | [`qwen4-nvfp4-opt-candidates`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-opt-candidates) (pinned [`ea100a1e`](https://github.com/Maxrio9/basalt/commit/ea100a1e3f91d6953ff09ce275ee7a2ed47f1c75), expert profile `ac2ea854…`, per-workload speeds in the [re-pin receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md); the DFlash2 fields in this row were measured on the previous pin [`6278d542`](https://github.com/Maxrio9/basalt/commit/6278d54247f615a6103b7b917b87d6d173cfa13d) + `2a49b086…`, MTP fields on [`9e738488`](https://github.com/Maxrio9/basalt/commit/9e73848824f1dee1f1fdd4bbc0feed39036e488d)) | **8K DFlash2** (`--exp df2_max_t=8,a3b_down_stream_min=65`, `6,300/6,200/5,600` slots for `c=1/4/8`) or built-in **MTP (`--spec 8`)**; `--mmap-experts`, `--kv int8 --kv-resident 0`, `--ple-io direct` | DFlash2 prose / code / conv / structured **104.8 / 105.9 / 103.8 / 123.6 tok/s** (E2E incl. 8K prefill `57.3 / 58.9 / 58.3 / 64.3`)† · MTP **82.36–142.69 tok/s** (`70.10–73.74` plain, `400`-tok cold runs)‡ · aktor-verify 0.1.5 (different harness, official `85d2c8607e` + `6278d542`, thinking on): code `101.5–102.5` / prose `106.1–106.3` | DFlash2 prose / code / conv / structured `c=4` agg **154.4 / 152.7 / 152.5 / 165.7**, `c=8` agg **195.1 / 183.4 / 190.3 / 203.1 tok/s**† · **128.88–135.88 tok/s** (`c=4` MTP)‡ | **32K:** `82.61–139.20 tok/s` (`c=1`), `115.94–133.60` (`c=4`) · **128K:** `103.12 tok/s` MTP (`64.50` plain) | `<=14.4 GiB` (`14,766 MiB` max) | DFlash2: `3,938/3,938` with `--deterministic-parity`; default launch `c=1` `3,072/3,072` exact, `c=4`/`c=8` batch-window drift vs `--spec 0` · [DFlash2 receipt](receipts/rtx5060ti-16gb-shipped-config-requalify-20261205/RESULTS.md) · MTP: `384/384` plain bit-exact · [MTP receipt](receipts/rtx5060ti-16gb-interactive-20261204/RESULTS.md) · †measured on the previous 16 GB setup (not the current pin): official `85d2c8607e` pack + engine `6278d542` + expert profile `2a49b086…` (`40,980 B`) + external RadixArk drafter via `--dflash2`, stock clocks (180 W), 8,192-token prompts, 256 greedy tokens. ‡measured on engine `9e738488` with a self-converted pack (sha256 `e8aa71d2…`, not `85d2c8607e`); not yet re-measured on `85d2c8607e` + `6278d542` |

> [!NOTE]
> **16 GB DFlash2 status:** the tier is pinned to [`ea100a1e`](https://github.com/Maxrio9/basalt/commit/ea100a1e3f91d6953ff09ce275ee7a2ed47f1c75) + expert profile `ac2ea854…` (per-workload speeds at 180 W in the [re-pin receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md)). Measured earlier, 8K DFlash2 on the previous pin [`6278d542`](https://github.com/Maxrio9/basalt/commit/6278d54247f615a6103b7b917b87d6d173cfa13d) (which carries the upstream `basalt main` (`9de6226b`) 16 GB partial-residency fix) ran at `c=1` **104.8 / 105.9 / 103.8 / 123.6 tok/s** decode (prose / code / conv / structured); `c=4` agg **154.4 / 152.7 / 152.5 / 165.7**; `c=8` agg **195.1 / 183.4 / 190.3 / 203.1** — measured on the previous 16 GB setup (not the current pin): official `85d2c8607e` pack + engine `6278d542` + expert profile `2a49b086…` (`40,980 B`) + external RadixArk drafter via `--dflash2`, stock clocks (180 W), 8,192-token prompts, 256 greedy tokens, zero crashes and zero preemptions ([receipt](receipts/rtx5060ti-16gb-shipped-config-requalify-20261205/RESULTS.md)). Without `--dflash2` the engine falls back to the pack's in-pack drafter, which is 2–8% slower at `c=1`, so `tools/start.sh --tier 16gb --mode dflash2` refuses to start without it. Parity: greedy parity vs `--spec 0`: `3,938/3,938` with `--deterministic-parity` (incl. 8 concurrent streams); the default launch (`tools/start.sh`, no `--deterministic-parity`) is exact at `c=1` (`3,072/3,072`), while `c=4` / `c=8` drift from `--spec 0` with batch windows (`9,272/11,693` / `21,810/23,102`, each mode repeatable). The earlier, higher 16 GB DFlash2 numbers came from a different expert profile (`ac2ea854…`, `81,940 B`, on engine `6fea4593` with an earlier pre-bundled pack — [old receipt](receipts/rtx5060ti-16gb-wave8-champion-6fea4593-20261204/RESULTS.md)); the current 16 GB pin (`ea100a1e`) now uses that profile. It changes greedy output relative to `2a49b086…` on the official pack; the re-pin checks compared each profile with itself, not output quality across profiles ([re-pin receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md)). *Informational, different harness:* aktor-verify 0.1.5 on the official `85d2c8607e` pack + `6278d542` (`c=1`, greedy, thinking on, 8K) measured code `101.5–102.5` / prose `106.1–106.3 tok/s` decode. At `c=8` with `df2_max_t=8`, DFlash2 offers few drafts while all 8 streams are active, so `c=8` is within ~2% of `--spec 0`. For 32K–128K context, keep the built-in MTP recipe (`103.12 tok/s` at 128K, `<=14.4 GiB`; measured on engine `9e738488` with a self-converted pack (sha256 `e8aa71d2…`, not `85d2c8607e`); not yet re-measured on `85d2c8607e` + `6278d542`).

---

## Upstream Credits & References

This work builds directly on the open-source ecosystem and would not exist without:

- **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** `main` (**`9de6226b`**, rebased into our `6fea4593` champion, including the upstream 16 GB partial-residency fix) and PR **[`#1263`](https://github.com/jesdga95/basalt/pull/1263)** (`qwen4-35b`) — upstream Qwen4-35B-A3B engine architecture and Blackwell kernel foundations:
  - `14ce5c12` — 2048-wide `hc_fused_read`
  - `828a8296` / `a9e55be2` — GDN fused window & mid-chain
  - `f6f13abe` — split recurrence
  - `fafc1e01` / `5612f23a` — wide `bf16` / `Q6_K`
  - `82e932df` — side-by-side `hc` tiles
  - `b26f3a34` — DFlash2 base integration
  - `57b47a91` / `053c9b92` — MTP draft vocabulary support
  - Upstream tiktoken tokenizer, vision, and chat protocol support
- **[`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab)** (MIT License, Copyright (c) 2026 CallitaCrushes, commit `132aba88`) — discovered the zero-compile `--ple-io ram` launch lever (`recipe/launch_blackwell_5090_qwen4_nvfp4.sh`), now the `tools/start.sh --ple-io auto` default on `>= 64 GB` RAM `sm_120` hosts (verified bit-exact in [receipt 1](receipts/rtxpro6000-callita-ple-io-ram-4e74c440-20261205/RESULTS.md) and [receipt 2](receipts/rtx5090-callita-ple-io-ram-20261205/RESULTS.md); run without `sudo`/`prlimit`); and the `q80p_center_seed` + `batch_vhead_screen` pair (`3e617cbf`) in the RTX 5090 RC3 engine `96d5198d` ([receipt](receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md))
- **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Apache-2.0) — base model architecture, tokenizer, and BF16 dense spine
- **[`Enntity/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Enntity/Qwen4-35B-A3B-NVFP4)** (`1b897f6298f069b4c738eed6fb00499cdb82ea90`, Apache-2.0) — GPTQ NVFP4 routed-expert weights used to build the default Pack B-Q6K ([`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`](https://huggingface.co/aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4) @ `9425d7907248e95455ed4d54334e140411709d3d`)
- **Jesus Gulfo ([`jesdga`](https://huggingface.co/jesdga) / [`jesdga95/basalt`](https://github.com/jesdga95/basalt))** — documented alternative prebuilt single-file pack **[`jesdga/Qwen4-35B-A3B-Basalt`](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)** (`Qwen4-35B-A3B-NVFP4.basalt`, Apache-2.0 base pack): bundled-DFlash2 revision `85d2c8607e` (SHA-256 `40f7b2c0…a153dee9`) and legacy `#1263` revision `4c3f4dbf3b` (SHA-256 `1352133c…e41d625`, zero-redownload upgrade path)
- **[`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — alternative NVFP4 ModelOpt checkpoint (local-reuse fallback for `convert.py`)
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** — DFlash2 speculative drafter weights (`754 MiB`; bundled as the `dflash2-nvfp4` pack section in Pack B-Q6K and `85d2c8607e`, external for `4c3f4dbf3b`). That repository omits a licence tag and `LICENSE` file (checked 2026-12-06); we do not claim it is Apache-2.0 and grant no licence to the drafter weights beyond what RadixArk grants (see [`NOTICE`](NOTICE))
- **[`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)** (**`wolfiesch`**, Apache-2.0) — opt-in experimental OMP (`oh-my-pi`) coding-agent LoRA adapter (`--lora omp`)
- **[`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview)** (**`harness-hub`**, Apache-2.0) — opt-in experimental Hermes Agent adaptation / latency-reduction LoRA adapter (`--lora hermes`)
- **Public engine fork ([`Maxrio9/basalt`](https://github.com/Maxrio9/basalt)):**
  - [`qwen4-nvfp4`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4) ([`27d7d9038`](https://github.com/Maxrio9/basalt/commit/27d7d90383c350ab598746ae51d5883fa499289a)) — primary `sm_120` Unified RC2 + auto-default DFlash2 + 5 host-only M-RoPE / `slot_read` concurrent multi-image crash fixes (RTX PRO 4000 / 4500 / 5000; [receipt](receipts/sm120-rc2-mrope-slotread-27d7d9038-20261207/RESULTS.md))
  - [`qwen4-nvfp4-rtx5090`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-rtx5090) ([`63b439c9`](https://github.com/Maxrio9/basalt/commit/63b439c998e2352d31b1dd4d4dc399c2fe787dc2)) — RTX 5090 only: RC3 `sm_120` stack `96d5198d` on `d3ddafb4` (+ `d72817f5`) plus 5 host-only upstream M-RoPE / `slot_read` fixes for concurrent image+text requests at long context (zero kernel edits, bit-exact on text, speed-neutral); greedy output (measured on `96d5198d` with `85d2c8607e`) identical to `d3ddafb4` ([receipt](receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md))
  - [`qwen4-nvfp4-pro6000`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-pro6000) ([`a012d6df`](https://github.com/Maxrio9/basalt/commit/a012d6dfaec1a16a9a575a8881839817410976f0)) — RTX PRO 6000 96 GB RC5 (`hc_fused_batched=1` + `dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32` + `dense_tc_mtile_smem_x=1` + `native_q80_unmasked_mma=1` + 5 M-RoPE / `slot_read` fixes; Tier-3 qualified on Pack B-Q6K, stock `600 W`; [receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md))
  - [`qwen4-nvfp4-gb10`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-gb10) ([`5095a549d`](https://github.com/Maxrio9/basalt/commit/5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e)) — DGX Spark GB10 `sm_121` previous pin `278683867` + strictly opt-in Tier-B1 fast-lossy prefill flags `--exp prefill_p2=1` and `--exp prefill_l2_strip=1` (both default `OFF=0` and refused under `--deterministic-parity` with `rc=2`), preserving `278683867` (Q6_K warp-cooperative dequant, `gdn_prompt(sm_121)` 3-CTA tiling, hybrid suffix drafter `--suffix-draft 3` ON by default), RC5 `48f559942`, Windows `fseek64` loader fix `a230e1794`, and opt-in `fp16_scaled` (`c>=8`) / `fp8_scaled` (`c>=64`); qualified at `2,200 MHz` GPU clock limit (`nvidia-smi -lgc 300,2200`, `stock: false`; [RC `5095a549d` receipt](receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md) · [Previous RC `278683867` receipt](receipts/gb10-basalt-rc-278683867-20261209/README.md) · [RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md) · [fp16s receipt](receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md) · [fp8s receipt](receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md))
  - [`qwen4-nvfp4-opt-candidates`](https://github.com/Maxrio9/basalt/tree/qwen4-nvfp4-opt-candidates) ([`ea100a1e`](https://github.com/Maxrio9/basalt/commit/ea100a1e3f91d6953ff09ce275ee7a2ed47f1c75); the 16 GB DFlash2 fields below were measured on the previous pin [`6278d542`](https://github.com/Maxrio9/basalt/commit/6278d54247f615a6103b7b917b87d6d173cfa13d) with `85d2c8607e` + profile `2a49b086…` + external RadixArk drafter) — 16 GB RTX 5060 Ti Wave-8 + `basalt main` (`9de6226b`) 8K DFlash2 recipe (128K MTP recipe measured on prior pin [`9e738488`](https://github.com/Maxrio9/basalt/commit/9e73848824f1dee1f1fdd4bbc0feed39036e488d))

---

## Copy-Pasteable Per-Card Launch Recipes

> [!NOTE]
> The `sm_120` recipes below show `--dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2` as measured on earlier packs. With `63b439c9` (RTX 5090), `27d7d9038` (PRO 4000–5000), `a012d6df` (PRO 6000), or `5095a549d` (DGX Spark GB10) and a bundled-DF2 pack (default Pack B-Q6K or alternative `85d2c8607e`), drop `--dflash2`: `tools/start.sh` uses the bundled `dflash2-nvfp4` drafter (`--spec 8` auto-selected on `sm_120`, `--spec 8 --drafter dflash2-nvfp4` on `spark`). Keep `--dflash2` for the legacy `4c3f4dbf3b` pack, on 16 GB (`ea100a1e`, no auto-default), or as an explicit override. On a bundled pack, MTP needs an explicit `--drafter mtp` (as `tools/start.sh --mode mtp` and the 16 GB default do).

> [!TIP]
> **Zero-compile `--ple-io ram` recipe win for `>= 64 GB` host RAM (no rebuild, no sudo):** on a discrete Blackwell host with at least 64 GB of system RAM, replace `--ple-io direct` with **`--ple-io ram`** in the `sm_120` recipes below. Basalt stages the **~20.3 GiB** PLE table in transparent-huge-page host RAM at startup (**~3–9 s** extra load; `mlock` soft-fails with a harmless warning at the default `ulimit -l 8192`, pages stay resident). Output is bit-exact.
> - **RTX PRO 6000 96 GB** (RTX PRO 6000 box, stock 600 W / clocks, 8K int8 cold ABBA vs `--ple-io direct`, every 95% CI > 0, [receipt](receipts/rtxpro6000-callita-ple-io-ram-4e74c440-20261205/RESULTS.md), **`15,104/15,104`** exact): DFlash2 `c=1/4/8/16/32/64` **`+3.33%` / `+4.92%` / `+3.05%` / `+3.51%` / `+2.60%` / `+1.85%`**; Plain **`+1.71%` / `+3.28%` / `+3.08%` / `+3.89%` / `+3.01%` / `+1.92%`** decode (**`+1.85%..+4.92%`** across all 12 cells).
> - **RTX 5090 32 GB** (stock clocks, power limit 450 W (default 600 W), [receipt](receipts/rtx5090-callita-ple-io-ram-20261205/RESULTS.md), **`11,264/11,264`** exact): smaller gains (`+0.5%` plain `c=1`, `+0.5..+1.1%` DF2 `c=4..32` stream decode, E2E flat) on a host whose page cache already held most of the table.
> - **`tools/start.sh --ple-io auto`** (default) does this for you: on the `16gb`, `32gb-5090`, `32gb-pro4500` and `96gb` tiers it picks `ram` when `/proc/meminfo` `MemTotal >= 60 GiB` (a 64 GB+ host) and `direct` otherwise; `--tier spark` (DGX Spark GB10 unified memory) always keeps **`--ple-io mapped`**. Force either mode with `--ple-io ram|direct|mapped`. Keep `--ple-io direct` on `< 64 GB` hosts.
> - Lever credit: **[`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab)** (MIT License, commit `132aba88`); we run it **without** the upstream `sudo -n prlimit --memlock=unlimited` line.

### 1. RTX 5090 32 GB (`sm_120`)

**Pinned engine `63b439c9` (branch `qwen4-nvfp4-rtx5090`; RC3 `96d5198d` + 5 host-only upstream M-RoPE / `slot_read` fixes for concurrent image+text requests at long context — zero kernel edits, bit-exact on text, speed-neutral), `tools/start.sh --tier 32gb-5090`:** measured on `96d5198d` against `d3ddafb4` on the same setup (pack `85d2c8607e`, profile `2a49b086…`, 8K prompts, cold ABBA), with drafts **+2.0 to +3.0%** at one request (stream decode prose / code / conv / structured **584.92 / 585.74 / 595.90 / 538.31 tok/s**, `+3.01` / `+2.64` / `+2.01` / `+2.81%`) and **+6.3 to +8.7% per stream** at eight requests (**160.01 / 154.63 / 154.49 / 151.62 tok/s** per stream, `+6.82` / `+8.68` / `+8.11` / `+6.25%`); plain (`--spec 0`) unchanged; at the 450 W power limit (default 600 W). Greedy output identical to `d3ddafb4` ([receipt](receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md)).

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

**Pinned RC5 [`a012d6df`](https://github.com/Maxrio9/basalt/commit/a012d6dfaec1a16a9a575a8881839817410976f0) (`qwen4-nvfp4-pro6000`, stock `600 W` / `3,090 MHz` max SM, Pack B-Q6K, Tier-3 qualified vs RC4 `5cb0ac3f` — [RC5 receipt](receipts/rtxpro6000-rc5-a012d6df-qualify-20261207/RESULTS.md)):** adds `dense_tc_mtile_smem_x=1` and `native_q80_unmasked_mma=1` on top of RC4 (`hc_fused_batched=1`, `dense_tc_mtile_2cta=1,dense_tc_mtile_min_ncols=32`, and 5 host-only M-RoPE / `slot_read` fixes). `0` ptxas spills, `704/704` bit-exact greedy parity, `c=1` prose **`618.81 tok/s`**, **`+3.13%..+8.01%`** per-stream DF2 decode at `c=8..64`, **`+6.14%..+10.18%`** Plain at `c=64`, `18/18` long-context retrieval, and `218/218` 32K `c=8` 360 s soak (`0` err, drift `-2.86%`).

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

Pinned to [`5095a549d`](https://github.com/Maxrio9/basalt/commit/5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e) (`qwen4-nvfp4-gb10`: previous pin [`278683867`](https://github.com/Maxrio9/basalt/commit/278683867cb3dac94063083b5e7cd6fb46e233f2) + strictly opt-in Tier-B1 fast-lossy prefill flags `--exp prefill_p2=1` and `--exp prefill_l2_strip=1`, both default `OFF=0` and refused under `--deterministic-parity` with `rc=2`, preserving `278683867` Q6_K warp-cooperative dequant + `gdn_prompt(sm_121)` 3-CTA tiling + hybrid suffix drafter `--suffix-draft 3` ON by default with `--suffix-draft 0` opt-out, RC5 [`48f559942`](https://github.com/Maxrio9/basalt/commit/48f559942b375eec1e38e03e17e989fce727be60), Windows `fseek64` loader fix `a230e1794`, and opt-in `fp16_scaled` for `c>=8` / `fp8_scaled` for `c>=64`) with zero-copy unified-memory PLE (`--ple-io mapped`), explicit bundled `--drafter dflash2-nvfp4`, and `--exp q80p_2048=1`. Qualified at a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, `stock: false`, max SM `3,003 MHz`; [RC `5095a549d` receipt](receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)): default `OFF=0` `8/8` cells (`256/256` tokens) 100% bit-exact `KL = 0.0` vs `278683867`, `0` `ptxas` spills/stack, and `4/4` 8K/16K soak+retrieval PASS, building on previous pin RC `278683867` ([RC `278683867` receipt](receipts/gb10-basalt-rc-278683867-20261209/README.md): `736/736` exact `KL = 0.0`, 4K `+2.181%` / 8K `+0.896%` prefill ABBA, NIAH `3/3`, soak `12/12`, `basalt-bench -t struct` `246.2 tok/s`, matched copy-paste/edit `+13.24%` / `+12.12%` / `+6.15%`) and the RC5 Tier-3 qualification ([RC5 receipt](receipts/gb10-rc5-48f559942-qualify-20261207/RESULTS.md): all 16/16 DF2 cells positive, `576/576` exact parity, `12/12` 32K/128K retrieval, `110/110` 900 s `c=8` soak, `26/26` HTTP 200 on 8-slot `131K` multi-image repro).

*Engine version check:* aktor-verify may warn `engine differs from recipe` because the server reports `basalt 0.6.2` instead of the git commit. Pass `--engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)"` and confirm `git rev-parse HEAD` matches `5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e` in `ENGINE_PIN.json`.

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
*(Shared Elastic KV and prefix caching are enabled by default at `--max-context 131072` with `--kv int8` — pass `--bench` in `tools/start.sh --tier spark` for cold 8K benchmarks, or opt in to manual HTTP `VRAM` resize via `-- --vram-elastic`. For an existing legacy `4c3f4dbf3b` pack or an explicit external-drafter override, replace `--drafter dflash2-nvfp4` with `--dflash2 /absolute/path/to/RadixArk--Qwen4-35B-A3B-Dflash2`; `tools/start.sh --tier spark` handles this automatically. Solo `c=1` setting: `--exp q80p_2048=1,a3b_down_stream_min=1000000` — or `--tier spark --max-running 1` in `tools/start.sh`. **Optional fast-lossy Tier-B1 prefill (default `OFF=0`, never default, refused under `--deterministic-parity` with `rc=2`, qualified at `2,200 MHz` clock cap, [RC `5095a549d` receipt](receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)):** append `-- --exp prefill_p2=1` for W8A8 INT8 TC + BF16 `m.Rb`/`m.Dm`/GDN prefill (`4K +33.73%`, `8K +30.23%`, `32K +14.93%`, full-vocab `upper95_kl = 0.000020 nats`, `PPL = 1.00001`, `100.00%` top-1) or `-- --exp prefill_l2_strip=1` for `Tc=128` L2-resident HC strip prefill (`4K +3.00%`, `8K +1.95%`, full-vocab `max_kl = 0.005784 <= 0.01`, `max_ppl = 1.001027`, `100.00%` top-1). **Optional fast-lossy GDN state (measured KL, never default, qualified at `2,200 MHz` clock cap):** for `c>=8` batched serving, append `-- --exp gdn_state_dtype=fp16_scaled` (`+5.27%..+11.43%` at `c=8` 8K, `+21.76%..+23.90%` at `c=64` 2K [`151.7–155.7 tok/s` E2E], B2 primary `mean KL 0.0160 / up95 0.0212`; do not use at `c=1`, where DF2 `code` regresses `-5.96%` — [fp16s receipt](receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)); for high-concurrency `c>=64` only, append `-- --exp gdn_state_dtype=fp8_scaled` (`+32.88%` stream / `+7.60%` E2E at `c=64` 2K [`153.8–157.9 tok/s` E2E; `+7.91%` stream / `-900 MiB` vs `fp16_scaled`], B2_EXT primary `mean KL 0.0262 / up95 0.0368`, `prose_long` PPL `1.0580` caveat; `c=8` `-0.84%` vs `fp16_scaled`, `c=1` prose `-20.84%` vs `fp32` — [fp8s receipt](receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)).)*

### 5. RTX 5060 Ti 16 GB (`sm_120`)

The earlier slot-0 issue is fixed in engine `ea100a1e`: on `ea100a1e` + `ac2ea854…` with `--deterministic-parity`, DFlash2 (`--spec 8`) and `--spec 0` greedy tokens are identical at `c=1`, `4` and `8` in both request orders, `12,056/12,056` tokens and `49/49` streams (`6,156/6,156` + `5,900/5,900`; [gate receipt](receipts/rtx5060ti-16gb-serve-slot0-restore-fix-20261205/RESULTS.md)).

**Current pin:** `ea100a1e` (`6278d542` + two serve fixes) + expert profile `ac2ea854…` (`81,940 B`, `configs/profiles/qwen4exp-40x256-16gb.prof`). Per-workload speeds of this setup at 180 W are in the [re-pin receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md). **Quality of `ac2ea854` vs `2a49b086`:** direct forward KL against the BF16 reference (sparse top-1024 copy, engine `6278d542`, same pack `85d2c8607e`) is pooled **0.0887** (`ac2ea854`) vs **0.0894** (`2a49b086`), Δ −0.0007 [95% CI −0.0020, +0.0006]; no prose or conv regression, structured slightly better (Δ −0.0012 [−0.0025, −0.0001]); PPL ratio 0.998 ([KL receipt](receipts/rtx5060ti-16gb-ac2ea854-kl-parity-gate-20261205/RESULTS.md)). The KL was not re-measured on `ea100a1e`. That receipt's parity part (c=8 mismatch on `6278d542`) is the slot-0 bug fixed in `ea100a1e`; the gate above supersedes it.

**8K DFlash2, previous pin:** `c=1` **104.8 / 105.9 / 103.8 / 123.6 tok/s** decode (prose / code / conv / structured); `c=4` agg **154.4 / 152.7 / 152.5 / 165.7**; `c=8` agg **195.1 / 183.4 / 190.3 / 203.1** — measured on the previous 16 GB setup (not the current pin): official `85d2c8607e` pack + engine `6278d542` + expert profile `2a49b086…` (`40,980 B`) + external RadixArk drafter via `--dflash2`, stock clocks (180 W), 8,192-token prompts, 256 greedy tokens ([receipt](receipts/rtx5060ti-16gb-shipped-config-requalify-20261205/RESULTS.md)). E2E including the 8K prefill (`c=1`): `57.3 / 58.9 / 58.3 / 64.3 tok/s`. Parity: greedy parity vs `--spec 0`: `3,938/3,938` with `--deterministic-parity` (incl. 8 concurrent streams); the default launch (`tools/start.sh`, no `--deterministic-parity`) is exact at `c=1` (`3,072/3,072`), while `c=4` / `c=8` drift from `--spec 0` with batch windows (`9,272/11,693` / `21,810/23,102`, each mode repeatable).

The earlier, higher 16 GB DFlash2 numbers came from a different expert profile (`ac2ea854…`, `81,940 B`, on engine `6fea4593` with an earlier pre-bundled pack — [old receipt](receipts/rtx5060ti-16gb-wave8-champion-6fea4593-20261204/RESULTS.md)); the current 16 GB pin (`ea100a1e`) now uses that profile. It changes greedy output relative to `2a49b086…` on the official pack; the re-pin checks compared each profile with itself, not output quality across profiles ([re-pin receipt](receipts/rtx5060ti-16gb-repin-ea100a1e-ac2ea854-20261206/RESULTS.md)).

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

## Benchmark & Verification Hygiene

### HTTP `--answer-room 0` Hygiene

Basalt's OpenAI-compatible HTTP server (`bin/basalt serve` / `serve.server`) defaults to `--answer-room auto`. On 400-token reasoning completions with `--prompt-cache 0`, `--answer-room auto` triggers a `200`-token thinking cutoff mid-stream and forces a full `~8,392`-token re-prefill per request, distorting both TTFT and decode tok/s. Always pass **`--answer-room 0`** (or use `tools/start.sh --bench`, which sets `--prompt-cache 0 --answer-room 0` automatically) when running HTTP benchmarks, and verify no `--decode-timing` or `--profile` instrumentation is active on timed arms.

### Clocks, Power & Bit-Exact Greedy Parity Rules

Every recipe promoted into this repository satisfies:
1. **Clocks and power disclosed:** `0 MHz` core/memory overclock offsets and NVML telemetry recorded across timed arms. Earlier DGX Spark runs (`8554b537` legacy-pack `aktor-verify` and prior receipts) used a `2,200 MHz` GPU clock limit (`nvidia-smi -lgc`); the `cea5baa9` bundled-drafter Pack B-Q6K verification run had no `2,200 MHz` GPU clock limit configured (`board.csv` peak `2,190 MHz`, `--profile iterate`). RTX 5090 runs used a `450 W` power limit (default `600 W`). The other RTX cards had no clock or power limit configured.
2. **Bit-exact greedy token-ID parity (`temperature = 0`):** Every promoted engine build matches **100% of raw greedy token IDs** against both pinned control `9e738488` and its own `--spec 0` plain baseline across serial (`c=1`) and concurrent (`c=4` / `c=8`) fixtures at full residency (`10,240/10,240` slots), plus deterministic low-cache checks where applicable.
3. **Cold matched A/B/A or A/B/B/A brackets:** Candidate speedups are only promoted when they beat both flanking control legs outside run-to-run drift.
4. **Clean-release separation:** Only reproducible configs, pinned engine references, SHA-256 checksums, and independently verified receipts belong in this repository. Private quantization internals and calibration datasets stay strictly in private lab repositories.

---

## Repository Layout

- [`assets/`](assets/) — `1280×640` preview banners (`preview-banner.png`, `preview-banner-cat-b-ultraviolet.png`, `preview-banner-cat-a-inkling-qwen.png`)
- [`ENGINE_PIN.json`](ENGINE_PIN.json) — Machine-readable pinned `Maxrio9/basalt` commits per Blackwell tier (`sm_120` / `sm_121`) and verified benchmark receipts
- [`NOTICE`](NOTICE) — Component licences and third-party notices for Pack B-Q6K (Apache-2.0 for Enntity/Qwen/recipes; transparent notice for bundled RadixArk DFlash2)
- [`hf-model-cards/`](hf-model-cards/) — Hugging Face model card for [`aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4`](hf-model-cards/Qwen4-35B-A3B-Basalt-NVFP4.md)
- [`scripts/`](scripts/) — [`install.sh`](scripts/install.sh) pinned builder with per-tier SHA verification, local-weight discovery and the zero-redownload pack upgrade path (default Pack B-Q6K vs alternative `85d2c8607e` vs legacy `4c3f4dbf3b`)
- [`configs/`](configs/) — Per-card TOML/shell launch presets (latest: [`rtx5090-32gb-rc3-96d5198d.toml`](configs/rtx5090-32gb-rc3-96d5198d.toml), [`rtx5090-32gb-rc2-auto-df2-d3ddafb4.toml`](configs/rtx5090-32gb-rc2-auto-df2-d3ddafb4.toml), [`rtxpro6000-96gb-rc1-unified-4e74c440.toml`](configs/rtxpro6000-96gb-rc1-unified-4e74c440.toml), [`rtx5060ti-16gb-wave8-champion-6fea4593.toml`](configs/rtx5060ti-16gb-wave8-champion-6fea4593.toml)) and expert profile (`configs/profiles/qwen4exp-40x256.prof`)
- [`receipts/`](receipts/) — Verified speed receipts, greedy parity IDs, and NVML telemetry per card
- [`tools/`](tools/) — [`start.sh`](tools/start.sh) multi-tier launcher (`--tier 16gb|32gb-5090|32gb-pro4500|96gb|spark`), `--ple-io auto|ram|direct|mapped` (default `auto`: `ram` on `>= 64 GB` RAM `sm_120` hosts), and [`lora_resolve.py`](tools/lora_resolve.py) optional PEFT LoRA preset/cache resolver (`--lora omp|hermes`, default off)
- [`tests/`](tests/) — Unit and dry-run CLI tests ([`test_lora_flags.py`](tests/test_lora_flags.py))
- [`patches/`](patches/) — Pointers to upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`Maxrio9/basalt`](https://github.com/Maxrio9/basalt) commits
- [`gate_pass.json`](gate_pass.json) — Machine-readable verification gate manifest for `promote_release.py`
