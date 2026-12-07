# DGX Spark GB10 (`sm_121a`) Opt-In Scaled-FP16 GDN State (`--exp gdn_state_dtype=fp16_scaled`, `95ece74e7`) — Qualification Receipt

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-07

## Verdict: **PASS — Opt-In B2 (`--exp gdn_state_dtype=fp16_scaled`, `c>=8` Batched Serving Only, Never Default)**

Full qualification of the opt-in E8M0-scaled FP16 GDN recurrent state (with FP32 register accumulation) stacked cleanly onto the qualified GB10 (`sm_121a`) RC5 head (`48f559942b375eec1e38e03e17e989fce727be60`) on NVIDIA DGX Spark GB10 (48 SMs, 121 GiB unified LPDDR5X) with Pack B-Q6K (`abb82cb5…`) and bundled `dflash2-nvfp4` (`--spec 8 --drafter dflash2-nvfp4`).

- **Default (flag-off FP32 path):** **638/638 (100%) bit-exact greedy parity** with RC5 `48f559942` across `c=1, 8, 64` in `spec0`, `spec8`, and `G2`. The default `tools/start.sh --tier spark` launch remains 100% exact FP32 and does **not** pass `gdn_state_dtype=fp16_scaled`.
- **Opt-in (`--exp gdn_state_dtype=fp16_scaled`, `c>=8` only):** Qualified as **B2 (measured KL)** for high-concurrency batched serving (`c>=8`), delivering **`+5.27%..+11.43%`** stream decode at `c=8` 8K (`+1.50%..+2.40%` E2E) and **`+21.76%..+23.90%`** stream decode at `c=64` 2K (`+4.59%..+4.92%` E2E, `151.7–155.7 tok/s`), with full-panel primary `mean KL = 0.0160 / upper95 = 0.0212 <= 0.03` and `PPL = 1.0110 / upper95 = 1.0204 <= 1.05`.
- **`c=1` caveat (strictly opt-in for `c>=8`):** At `c=1`, scaled-FP16 GDN state regresses DF2 `code` by **`-5.96%`** because the extra per-step scaling overhead outweighs the state-bandwidth savings when only a single stream is active. Do **not** enable `--exp gdn_state_dtype=fp16_scaled` for single-stream (`c=1`) workloads; keep the default exact FP32 path.

> [!IMPORTANT]
> **Clocks disclosure:** All measurements in this receipt ran with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, active-median SM clock `2,177.0 MHz`, max SM clock `3,003 MHz`), identical pre- and post-run across every control and candidate leg. These are **not** stock clocks; do not cite them as stock clocks.

## Setup & Provenance

| Field | Value |
|---|---|
| Public pinned engine (`qwen4-nvfp4-gb10`) | `95ece74e7a1b17334ee373559fd5447961a04a38` (exact source tree of tested commit `300769e80` plus the 6-line host-only Windows `fseek64` loader fix `a230e1794`; zero kernel edits on Linux) |
| Tested candidate binary (`300769e80`, `sm_121a`) | SHA-256 `c3ed1cc4a3a20f638e2453c6c30f22e5134ea4fd858ffdd27858722d94db1e8b`, `186,828,416` B |
| Parent RC5 binary (`48f559942`, `sm_121a`) | SHA-256 `19472d968b43add2ce119249de906a53574f0e6d50f4df8fe78b831d19b460e2`, `185,376,352` B |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled vision/mmproj + `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Toolchain | CUDA `13.0.88`, GCC `13.3.0`, `sm_121a` (identical toolchain across control and candidate) |
| Clocks, power & thermal | **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, unaltered pre/post, **not stock clocks**); active-median SM clock `2,177.0 MHz` on all 8 ABBA legs, max SM clock `3,003 MHz`; `c=8 8K` power `42.42–43.76 W` / max temp `75–79 °C`; `c=64 2K` power `39.22–39.85 W` / max temp `75–76 °C`; `0` memory-guard kills |
| Arm A (flag-off default) | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --adapt-swaps 0 --peer-adapt-swaps 0 --expert-cache 10240 --expert-profile configs/profiles/qwen4exp-40x256.prof` (RC5 defaults on `sm_121`) |
| Arm B (opt-in flag-on) | Identical to Arm A + `--exp gdn_state_dtype=fp16_scaled` |

## Gate Summary

- **Tier-0 Build (`sm_121a`) + `ptxas`: PASS**
  - All `13` new/modified `fp16s` kernels (`gdn_step_norm_fp16s_kernel`, `rec_fp16s_split_kernel<8|16,8>`, `rec_fp16s_split_seg_kernel<8|16,8>`, `gdn_commit_fp16s_kernel`, `gdn_commit_fp16s_seg_kernel`, `gdn_state_fp16s_convert_kernel<0|1>`, `mkmid_a3b::k_mid_fp16s<1|8,...>`): **0 B stack, 0 spill stores, 0 spill loads, 0 SMEM violations**.
  - Existing FP32 kernels: **0 regressions** vs RC5 `48f559942`.
- **Tier-1 Flag-Off Exact Greedy Parity (vs RC5 `48f559942`): PASS**
  - **638/638 (100%) bit-exact greedy parity** across `c=1` (`256/256`), `c=8` (`127/127`), and `c=64` (`255/255`) in `spec0`, `spec8`, and `G2` (`spec8 == spec0`), `sha256_16 = 52e0289f541201ab`, **0 mismatches**.
  - Flag-on functional smoke (`--exp gdn_state_dtype=fp16_scaled`, `c=1, 8, 64`): **PASS** (`rc = 0`, scaled-FP16 GDN state confirmed active in startup logs).
- **Tier-3 Cold Paired ABBA (`A1 -> B1 -> B2 -> A2`, Flag-On vs Flag-Off): PASS — 16/16 Cells Separated Positive, 0 Regressions**
  - `c=8` 8K (`reps=3, max_tokens=160`): stream **`+5.27%..+11.43%`** (`pcc` mean `+8.29%`), E2E **`+1.50%..+2.40%`** (`pcc` mean `+1.97%`), **4/4 separated** on both stream and E2E.
  - `c=64` 2K (`reps=2, max_tokens=128`): stream **`+21.76%..+23.90%`** (`pcc` mean `+23.11%`), E2E **`+4.59%..+4.92%`** (`pcc` mean `+4.77%`, `151.7–155.7 tok/s`), **4/4 separated** on both stream and E2E.
- **Flag-On 32K/128K Long-Context Retrieval + 900 s `c=8` 32K Concurrent Soak: PASS**
  - **32K / 128K Retrieval:** **12/12 needles (`100%`)**, `0` loops, `4/4` prompts within tolerance, `min_memavail_mib = 55,208.6 MiB`, `0` memory-guard kills (`32K` prefill `4,400.0–4,413.8 tok/s`, decode `89.64–110.76 tok/s`; `128K` prefill `4,165.9–4,167.5 tok/s`, decode `93.42–115.46 tok/s`).
  - **900 s `c=8` 32K Concurrent Soak:** **111/111 requests OK**, **333/333 needles (`100%`)**, `0` errors, `0` loops, `0` out-of-tolerance prompts, median TTFT `7.696 s`, aggregate decode thirds `[15.07, 18.20, 18.64]` tok/s, drift **`+2.42%`** (`<= 10%` gate), `min_memavail_mib = 59,545.4 MiB`, `0` memory-guard kills, server alive after soak.
- **Full-Panel Bootstrapped KL + Worst-Slice Review (B2 Gate: `upper95 KL <= 0.03`, `upper95 PPL <= 1.05`): PASS (B2)**
  - Primary (`prose+code+conv`, 6 streams, 768 rows): `mean KL = 0.016005`, **`upper95 KL = 0.021246 <= 0.03`**, `PPL ratio = 1.010956`, **`upper95 PPL = 1.020363 <= 1.05`**, `top-1 = 97.14%`.
  - Worst KL slice (`prose`): `mean KL = 0.019774`, **`upper95 KL = 0.027915 <= 0.03`**.
  - Worst PPL slice (`conv`): `PPL ratio = 1.029135`, **`upper95 PPL = 1.031615 <= 1.05`**.
  - `structured` (info): `mean KL = 0.000070` (B1), **`100.00%`** top-1 agreement.

## Tier-3 Cold Paired ABBA (`A1 -> B1 -> B2 -> A2`, Flag-On vs Flag-Off, DF2 `--spec 8`, `2,200 MHz` Clock Limit)

Active-median SM clock `2,177.0 MHz` on all 8 legs (`nvidia-smi -lgc 300,2200`, not stock clocks).

### `c=8` 8K (`reps=3, max_tokens=160`)

| Workload | Stream A (A1/A2) | Stream B (B1/B2) | Stream Δ | A-drift | Sep | E2E A (A1/A2) | E2E B (B1/B2) | E2E Δ | A-drift | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---:|
| `prose` | 33.000 (33.10/32.90) | 34.740 (34.10/35.38) | **+5.273%** | 0.606% | yes | 62.085 (62.13/62.04) | 63.015 (62.56/63.47) | **+1.498%** | 0.145% | yes |
| `code` | 34.020 (34.03/34.01) | 36.800 (36.40/37.20) | **+8.172%** | 0.059% | yes | 62.800 (62.84/62.76) | 64.080 (63.88/64.28) | **+2.038%** | 0.127% | yes |
| `conv` | 32.760 (32.74/32.78) | 36.505 (36.33/36.68) | **+11.432%** | 0.122% | yes | 61.835 (61.71/61.96) | 63.310 (63.25/63.37) | **+2.385%** | 0.404% | yes |
| **`pcc` mean** | — | — | **+8.292%** | — | **3/3** | — | — | **+1.974%** | — | **3/3** |
| `structured` (info) | 31.295 (31.39/31.20) | 34.515 (34.32/34.71) | **+10.289%** | 0.607% | yes | 61.575 (61.68/61.47) | 63.050 (63.00/63.10) | **+2.395%** | 0.341% | yes |

### `c=64` 2K (`reps=2, max_tokens=128`)

| Workload | Stream A (A1/A2) | Stream B (B1/B2) | Stream Δ | A-drift | Sep | E2E A (A1/A2) | E2E B (B1/B2) | E2E Δ | A-drift | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---:|
| `prose` | 8.455 (8.44/8.47) | 10.295 (10.30/10.29) | **+21.762%** | 0.355% | yes | 147.725 (148.00/147.45) | 154.505 (154.35/154.66) | **+4.590%** | 0.372% | yes |
| `code` | 8.790 (8.81/8.77) | 10.870 (10.90/10.84) | **+23.663%** | 0.455% | yes | 148.590 (149.21/147.97) | 155.730 (155.75/155.71) | **+4.805%** | 0.835% | yes |
| `conv` | 8.600 (8.60/8.60) | 10.655 (10.67/10.64) | **+23.895%** | 0.000% | yes | 146.055 (146.30/145.81) | 153.235 (153.40/153.07) | **+4.916%** | 0.335% | yes |
| **`pcc` mean** | — | — | **+23.107%** | — | **3/3** | — | — | **+4.770%** | — | **3/3** |
| `structured` (info) | 8.180 (8.18/8.18) | 9.975 (10.00/9.95) | **+21.944%** | 0.000% | yes | 144.790 (145.11/144.47) | 151.730 (151.84/151.62) | **+4.793%** | 0.442% | yes |

## Full-Panel Bootstrapped KL + Worst-Slice Review (B2 Gate: `upper95 KL <= 0.03` nats, `upper95 PPL <= 1.05`)

Scored via native `basalt --serve --ppl-out` (`score=N score_top=0`), 8 model-written streams × 128 tokens (`prose`/`code`/`conv`/`structured` × `short`/`long`, 248,320 vocab, float64 forward `KL(A_fp32 || B_fp16s)`, 2,000-draw stream bootstrap):

| Slice | Streams | Rows | Mean KL (nats) | Upper95 KL | p99 KL | Max KL | Top-1 Agr | PPL Ratio | Upper95 PPL | B2 Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **primary (`prose+code+conv`)** | 6 | 768 | **0.016005** | **0.021246** | 0.2110 | 0.8031 | 97.14% | **1.010956** | **1.020363** | **PASS** |
| `prose` (worst KL slice) | 2 | 256 | 0.019774 | **0.027915** | 0.2010 | 0.8031 | 96.88% | 1.005185 | 1.006519 | **PASS** |
| `code` | 2 | 256 | 0.009195 | 0.015069 | 0.1352 | 0.7591 | 98.83% | 0.998801 | 0.999577 | **PASS** |
| `conv` (worst PPL slice) | 2 | 256 | 0.019047 | 0.023200 | 0.2309 | 0.2763 | 95.70% | 1.029135 | **1.031615** | **PASS** |
| `structured` (info) | 2 | 256 | 0.000070 | 0.000134 | 0.0023 | 0.0066 | 100.00% | 1.000478 | 1.000961 | **PASS (B1)** |
| `all` | 8 | 1,024 | 0.012022 | 0.017764 | 0.1973 | 0.8031 | 97.85% | 1.008327 | 1.015682 | **PASS** |

## Caveats & Disclosures

1. **Strictly opt-in for `c>=8` batched serving (`c=1` DF2 code `-5.96%`):** Scaled-FP16 GDN state trades a small measured B2 KL (`0.0160` mean / `0.0212` upper95) for large memory-bandwidth wins at `c>=8` (`+5.27%..+11.43%` at `c=8`, `+21.76%..+23.90%` at `c=64`), but slows `c=1` DF2 `code` by **`-5.96%`**. It is never enabled by default in `tools/start.sh --tier spark` and is omitted from the preview banner.
2. **`2,200 MHz` GPU clock limit (`not stock clocks`):** All measurements ran with `nvidia-smi -lgc 300,2200` (active-median SM clock `2,177.0 MHz` across all 8 ABBA legs; max SM clock `3,003 MHz`).
3. **`c=64` 2K prompt-token calibration:** Probe-calibrated `ctx=2048` prompts land at `~2,093–2,138` tokens (`+2.2%..+4.4%`, identical across all A and B legs); control A-drift across `A1/A2` is `0.00%–0.84%` and all 4 workloads are cleanly separated `+21.76%..+23.90%` stream / `+4.59%..+4.92%` E2E.
4. **Public pin provenance:** Public `qwen4-nvfp4-gb10` `95ece74e7a1b17334ee373559fd5447961a04a38` is the exact source tree of tested commit `300769e80` plus the 6-line host-only Windows `fseek64` loader fix (`a230e1794`), with zero kernel changes on Linux.
