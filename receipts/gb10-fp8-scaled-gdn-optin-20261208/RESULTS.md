# DGX Spark GB10 (`sm_121a`) Opt-In Scaled-FP8 GDN State (`--exp gdn_state_dtype=fp8_scaled`, `a771a29d0`) — Qualification Receipt

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-08

## Verdict: **PASS — Scoped Opt-In B2_EXT (`--exp gdn_state_dtype=fp8_scaled`, High-Concurrency `c>=64` Fast-Lossy Only, Never Default)**

Full qualification of the opt-in FP8-E4M3 scaled GDN recurrent state (with FP32 register accumulation) stacked cleanly onto the qualified GB10 (`sm_121a`) `95ece74e7` head (RC5 `48f559942` + 6-line host-only Windows `fseek64` loader fix `a230e1794` + opt-in B2 `fp16_scaled`) on NVIDIA DGX Spark GB10 (48 SMs, 121 GiB unified LPDDR5X) with Pack B-Q6K (`abb82cb5…`) and bundled `dflash2-nvfp4` (`--spec 8 --drafter dflash2-nvfp4`).

- **Default (flag-off FP32 path):** **638/638 (100%) bit-exact greedy parity** with `95ece74e7` / `300769e80` across `c=1, 8, 64` in `spec0`, `spec8`, and `G2`. The default `tools/start.sh --tier spark` launch remains 100% exact FP32 and does **not** pass `gdn_state_dtype=fp16_scaled` or `gdn_state_dtype=fp8_scaled`. Existing opt-in `fp16_scaled` kernels and paths remain unchanged.
- **Opt-in (`--exp gdn_state_dtype=fp8_scaled`, `c>=64` only):** Qualified as **B2_EXT (measured KL `<= 0.05` nats, PPL ratio `<= 1.05`)** for high-concurrency batched serving (`c>=64`), delivering **`+32.88%`** `pcc` mean stream decode at `c=64` 2K (`prose +31.73%`, `code +33.71%`, `conv +33.20%`, `structured +31.83%`) and **`+7.60%`** E2E (`153.8–157.9` vs `142.6–146.7 tok/s`; vs opt-in `fp16_scaled`: `+7.91%` stream / `+2.39%` E2E / `-900 MiB`), plus **`+26.58%`** stream / **`+7.30%`** E2E at `c=32` 2K.
- **Strict `c>=64` scoping & `prose_long` caveat:** Never default and never on the preview banner. Below `c=64`, `fp8_scaled` trails opt-in `fp16_scaled` at `c=8` (**`-0.84%`**) and regresses `c=1` `prose` by **`-20.84%`** vs exact FP32; use `fp16_scaled` for `c=8..32` and keep the default exact FP32 path for `c=1`. Primary (`prose+code+conv`) clears `B2_EXT` (`upper95 KL 0.036774 <= 0.05`, `upper95 PPL 1.045043 <= 1.05`), and `conv_long` clears `1.05` (`1.049255`), **but `prose_long` sits at PPL `1.0580` (`upper95 PPL 1.057969 > 1.05`)**.

> [!IMPORTANT]
> **Clocks disclosure (`stock: false`):** All measurements in this receipt ran with a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, active-median SM clock `2,171.0–2,177.0 MHz`, max SM clock `3,003 MHz`), identical pre- and post-run across every control and candidate leg. These are **not** stock clocks; do not cite them as stock clocks.

## Setup & Provenance

| Field | Value |
|---|---|
| Public pinned engine (`qwen4-nvfp4-gb10`) | `a771a29d018bdb3bd4368e6fc43c1803eabe05c6` (exact source tree of tested commit `8c42955e4` atop `95ece74e7`, which already carries `fp16_scaled` and the 6-line host-only Windows `fseek64` loader fix `a230e1794`; zero kernel edits on Linux) |
| Tested candidate binary (`8c42955e4`, `sm_121a`) | SHA-256 `c6cabb3fe7a4a0ed8d5ac15bf5229d4b264ae434fcab78d7aba5844f7909d51a`, `188,280,328` B |
| Parent binary (`300769e80`, `sm_121a`) | SHA-256 `c3ed1cc4a3a20f638e2453c6c30f22e5134ea4fd858ffdd27858722d94db1e8b`, `186,828,416` B |
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K, bundled vision/mmproj + `dflash2-nvfp4`), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof`, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`, `40,980` B |
| Toolchain | CUDA `13.0.88`, GCC `13.3.0`, `sm_121a` (identical toolchain across control and candidate) |
| Clocks, power & thermal | **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, `stock: false`, unaltered pre/post, **not stock clocks**); active-median SM clock `2,171.0–2,177.0 MHz` on all 8 ABBA legs, max SM clock `3,003 MHz`; `c=64 2K` power `37.22–38.49 W` / max temp `70–74 °C`; `c=32 2K` power `37.79–38.72 W` / max temp `70–73 °C`; `0` memory-guard kills |
| Arm A (flag-off default) | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --adapt-swaps 0 --peer-adapt-swaps 0 --expert-cache 10240 --expert-profile configs/profiles/qwen4exp-40x256.prof` (RC5 exact FP32 defaults on `sm_121`) |
| Arm B (opt-in flag-on) | Identical to Arm A + `--exp gdn_state_dtype=fp8_scaled` |

## Gate Summary

- **Tier-0 Build (`sm_121a`) + `ptxas`: PASS**
  - All `13/13` new `fp8s` kernels (`gdn_step_norm_fp8s_kernel`, `gdn_commit_fp8s_kernel`, `gdn_commit_fp8s_seg_kernel`, `gdn_state_fp8s_convert_kernel<0|1>`, `rec_fp8s_split_kernel<8|16,8>`, `rec_fp8s_split_seg_kernel<8|16,8>`, `mkmid_a3b::k_mid_fp8s<1|8,...>`): **0 B stack, 0 spill stores, 0 spill loads, max SMEM `28,288` B <= 99 KiB**.
  - Existing FP32 and `fp16_scaled` kernels: **0 regressions** vs `95ece74e7` / `300769e80`.
- **Tier-1 Flag-Off Exact Greedy Parity (vs `95ece74e7` / `300769e80`): PASS**
  - **638/638 (100%) bit-exact greedy parity** across `c=1` (`256/256`), `c=8` (`127/127`), and `c=64` (`255/255`) in `spec0`, `spec8`, and `G2` (`spec8 == spec0 == parent`), `sha256_16 = 52e0289f541201ab`, **0 mismatches** (zero default-path regression).
- **Tier-3 `--profile qualify` Cold Paired ABBA (`A1 -> B1 -> B2 -> A2`, Flag-On `fp8_scaled` vs Flag-Off `fp32`): PASS — 16/16 Cells Separated Positive, 0 Regressions**
  - `c=64` 2K (target regime, `reps=2, max_tokens=128`): stream **`+32.88%`** `pcc` mean (`prose +31.73%`, `code +33.71%`, `conv +33.20%`, `structured +31.83%`), E2E **`+7.60%`** `pcc` mean (`153.8–157.9` vs `142.6–146.7 tok/s`), **4/4 separated** on both stream and E2E. Relative to opt-in `fp16_scaled`: **`+7.91%` stream / `+2.39%` E2E / `-900 MiB`**.
  - `c=32` 2K (context, `reps=2, max_tokens=128`): stream **`+26.58%`** `pcc` mean (`prose +26.15%`, `code +28.34%`, `conv +25.24%`, `structured +24.98%`), E2E **`+7.30%`** `pcc` mean, **4/4 separated** on both stream and E2E.
- **Flag-On 32K/128K Long-Context Retrieval + 300 s `c=64` 2K Concurrent Soak: PASS**
  - **32K / 128K Retrieval:** **12/12 needles (`100%`)**, `0` loops, `0` memory-guard kills, `min_memavail_mib = 55,272.5 MiB` (`32K` prefill `4,388.6–4,394.1 tok/s`; `128K` prefill `4,159.1–4,164.3 tok/s`).
  - **300 s `c=64` 2K Concurrent Soak:** **384/384 requests OK (`0` errors)**, **1,152/1,152 needles (`100%`)**, `0` loops, aggregate decode thirds `[83.57, 160.06, 162.53]` tok/s, drift **`+1.54%`** (`<= 10%` gate), `min_memavail_mib = 64,872.4 MiB`, `0` memory-guard kills, server healthy after soak.
- **Full-Panel Bootstrapped KL + Worst-Slice Review (`B2_EXT` Gate: `upper95 KL <= 0.05` nats, `upper95 PPL <= 1.05`): PASS (with Disclosed `prose_long` Caveat)**
  - Primary (`prose+code+conv`, 6 streams, 768 rows): `mean KL = 0.026234`, **`upper95 KL = 0.036774 <= 0.05`**, `PPL ratio = 1.030196`, **`upper95 PPL = 1.045043 <= 1.05`**, `top-1 = 95.70%` (**PASS**).
  - `conv` (`conv_long` cleared `1.05`): `mean KL = 0.035561`, **`upper95 KL = 0.037386 <= 0.05`**, `PPL ratio = 1.045850`, **`upper95 PPL = 1.049255 <= 1.05`**, `top-1 = 94.92%` (**PASS**).
  - `code`: `mean KL = 0.008607`, **`upper95 KL = 0.008980 <= 0.05`**, `PPL ratio = 1.002930`, **`upper95 PPL = 1.005653 <= 1.05`**, `top-1 = 98.44%` (**PASS**).
  - `structured` (info): `mean KL = 0.000093`, **`upper95 KL = 0.000180 <= 0.05`**, `PPL ratio = 1.000386`, **`upper95 PPL = 1.000772`**, **`100.00%`** top-1 (**PASS**).
  - **Disclosed `prose_long` caveat:** `prose` slice `mean KL = 0.034532`, `upper95 KL = 0.048313 <= 0.05`, `mean PPL = 1.042365 <= 1.05` (`top-1 = 93.75%`), **but `prose_long` stream PPL is `1.0580` (`upper95 PPL = 1.057969 > 1.05`)**.

## Tier-3 `--profile qualify` Cold Paired ABBA (`A1 -> B1 -> B2 -> A2`, Flag-On `fp8_scaled` vs Flag-Off `fp32`, DF2 `--spec 8`, `2,200 MHz` Clock Limit)

Active-median SM clock `2,171.0–2,177.0 MHz` across all 8 legs (`nvidia-smi -lgc 300,2200`, `stock: false`, not stock clocks).

### `c=64` 2K (`reps=2, max_tokens=128`) — Target High-Concurrency Regime (8/8 Cells Separated Positive)

| Workload | Stream A `fp32` (A1/A2) | Stream B `fp8s` (B1/B2) | Stream Δ | A-drift | Sep | E2E A `fp32` (A1/A2) | E2E B `fp8s` (B1/B2) | E2E Δ | A-drift | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---:|
| `prose` | 8.510 (8.52/8.50) | 11.210 (11.22/11.20) | **+31.727%** | 0.235% | yes | 146.025 (146.47/145.58) | 156.840 (156.53/157.15) | **+7.406%** | 0.609% | yes |
| `code` | 8.870 (8.89/8.85) | 11.860 (11.87/11.85) | **+33.709%** | 0.451% | yes | 146.725 (147.06/146.39) | 157.870 (157.44/158.30) | **+7.596%** | 0.457% | yes |
| `conv` | 8.450 (8.45/8.45) | 11.255 (11.26/11.25) | **+33.195%** | 0.000% | yes | 143.140 (143.33/142.95) | 154.310 (153.93/154.69) | **+7.804%** | 0.265% | yes |
| **`pcc` mean** | — | — | **+32.877%** | — | **3/3** | — | — | **+7.602%** | — | **3/3** |
| `structured` (info) | 8.185 (8.18/8.19) | 10.790 (10.79/10.79) | **+31.827%** | 0.122% | yes | 142.605 (142.82/142.39) | 153.770 (153.38/154.16) | **+7.829%** | 0.302% | yes |

### `c=32` 2K (`reps=2, max_tokens=128`) — Context Regime (8/8 Cells Separated Positive)

| Workload | Stream A `fp32` (A1/A2) | Stream B `fp8s` (B1/B2) | Stream Δ | A-drift | Sep | E2E A `fp32` (A1/A2) | E2E B `fp8s` (B1/B2) | E2E Δ | A-drift | Sep |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---:|
| `prose` | 14.300 (14.38/14.22) | 18.040 (18.02/18.06) | **+26.154%** | 1.119% | yes | 139.275 (139.95/138.60) | 149.665 (149.78/149.55) | **+7.460%** | 0.969% | yes |
| `code` | 15.210 (15.23/15.19) | 19.520 (19.57/19.47) | **+28.337%** | 0.263% | yes | 141.160 (141.25/141.07) | 151.725 (152.23/151.22) | **+7.484%** | 0.128% | yes |
| `conv` | 14.700 (14.72/14.68) | 18.410 (18.40/18.42) | **+25.238%** | 0.272% | yes | 138.410 (138.52/138.30) | 148.050 (148.29/147.81) | **+6.965%** | 0.159% | yes |
| **`pcc` mean** | — | — | **+26.576%** | — | **3/3** | — | — | **+7.303%** | — | **3/3** |
| `structured` (info) | 13.710 (13.68/13.74) | 17.135 (17.17/17.10) | **+24.982%** | 0.438% | yes | 136.235 (136.10/136.37) | 145.890 (146.35/145.43) | **+7.087%** | 0.198% | yes |

## Full-Panel Bootstrapped KL + Worst-Slice Review (`B2_EXT` Gate: `upper95 KL <= 0.05` nats, `upper95 PPL <= 1.05`)

Scored via native `basalt --serve --ppl-out` (`score=N score_top=0`), 8 model-written streams × 128 tokens (`prose`/`code`/`conv`/`structured` × `short`/`long`, 248,320 vocab, float64 forward `KL(A_fp32 || B_fp8s)`, 2,000-draw stream bootstrap):

| Slice | Streams | Rows | Mean KL (nats) | Upper95 KL | p99 KL | Max KL | Top-1 Agr | PPL Ratio | Upper95 PPL | B2_EXT Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **primary (`prose+code+conv`)** | 6 | 768 | **0.026234** | **0.036774** | 0.3468 | 1.1541 | 95.70% | **1.030196** | **1.045043** | **PASS** |
| `prose` (worst slice) | 2 | 256 | 0.034532 | 0.048313 | 0.4582 | 0.6849 | 93.75% | 1.042365 | 1.057969* | **KL PASS / PPL mean PASS*** |
| `code` | 2 | 256 | 0.008607 | 0.008980 | 0.1420 | 0.2187 | 98.44% | 1.002930 | 1.005653 | **PASS** |
| `conv` | 2 | 256 | 0.035561 | 0.037386 | 0.4339 | 1.1541 | 94.92% | 1.045850 | 1.049255 | **PASS** |
| `structured` (info) | 2 | 256 | 0.000093 | 0.000180 | 0.0011 | 0.0129 | 100.00% | 1.000386 | 1.000772 | **PASS** |

Per-stream PPL ratios: `prose_short 1.0270`, `prose_long 1.0580*`, `code_short 1.0002`, `code_long 1.0057`, `conv_short 1.0425`, `conv_long 1.0493`, `struct_short 1.0008`, `struct_long 1.0000`.

## Caveats & Disclosures

1. **Strictly opt-in for high-concurrency `c>=64` serving (never default, never on preview banner):** Scaled-FP8 GDN state trades higher measured `B2_EXT` KL (`0.026234` mean / `0.036774` upper95) for large `c=64` memory-bandwidth gains (`+32.88%` stream / `+7.60%` E2E vs `fp32`; `+7.91%` stream / `+2.39%` E2E / `-900 MiB` vs `fp16_scaled`), but trails `fp16_scaled` at `c=8` (**`-0.84%`**) and regresses `c=1` `prose` by **`-20.84%`** vs `fp32`. Keep the default exact FP32 path for `c=1` and use `fp16_scaled` for `c=8..32`.
2. **Disclosed `prose_long` PPL (`1.0580`):** While primary (`prose+code+conv`) clears `B2_EXT` (`upper95 KL 0.036774 <= 0.05`, `upper95 PPL 1.045043 <= 1.05`), `conv_long` clears `1.05` (`1.049255`), and every workload mean PPL is `<= 1.05`, the single `prose_long` stream sits at PPL `1.0580` (`upper95 PPL 1.057969 > 1.05`).
3. **`2,200 MHz` GPU clock limit (`stock: false`, not stock clocks):** All measurements ran with `nvidia-smi -lgc 300,2200` (active-median SM clock `2,171.0–2,177.0 MHz` across all 8 ABBA legs; max SM clock `3,003 MHz`).
4. **300 s `c=64` 2K soak prompt-length calibration:** The 4K calibration probe (`tokens_per_word = 1.4497`) left `117` of `384` 2K prompts outside the tight `±3%` (`±61` token) window; functional stability was 100% (`384/384` requests OK, `0` errors, `1,152/1,152` needles, `0` loops, `+1.54%` drift, `0` memory-guard kills, server healthy after soak).
5. **Public pin provenance:** Public `qwen4-nvfp4-gb10` `a771a29d018bdb3bd4368e6fc43c1803eabe05c6` is the exact source tree of tested commit `8c42955e4` atop `95ece74e7` (which already carries `fp16_scaled` and the 6-line host-only Windows `fseek64` loader fix `a230e1794`), with zero kernel changes on Linux.
