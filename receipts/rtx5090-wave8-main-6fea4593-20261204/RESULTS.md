# RTX 5090 32 GB (`RTX 5090 box`, `sm_120`) — Wave-8 + `basalt main` (`9de6226b`) DFlash2 Champion (`6fea4593`)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **RTX 5090 32 GB Verdict: KEEP (PASS — Parity 100%, Zero Regression `c=1/4/8/32`, Fixes Baseline `c=64` SIGSEGV).**
> - **Tier-1 Exact Greedy Parity (`--deterministic-parity`)**: **100% PASS** across every supported mode vs baseline `6bd4e41480`:
>   - `--spec 0` solo + `zero_slot`: **768/768**
>   - explicit `--dflash2 <NVFP4 drafter path>` solo + `zero_slot`: **768/768** (also 768/768 vs `spec0` oracle)
>   - `--drafter dflash2 --dflash2 <NVFP4 drafter path>` solo + `zero_slot`: **768/768** (also 768/768 vs `spec0` oracle)
>   - `--drafter dflash2` alone (without `--dflash2 <dir>`): N/A — `Qwen4-35B-A3B-NVFP4.basalt` has no embedded `dflash2` section (identical error on both ref and cand)
>   - embedded MTP (`--deterministic-parity`): **768/768**
>   - `dflash2_ext` `--max-running 8` reset: **768/768**
>   - `spec0` `c=4` batch: **512/512**; `dflash2_ext` `c=4` batch: **512/512**
> - **Tier-2/3 Cold ABBA (`B1/C1/C2/B2`, 8K context, `c=1,4,8`)**:
>   - **DFlash2 (`df2_max_t=40`, fixed-prompt `bench_exact.py`)**: `c=1` stream `660.4 -> 659.8` (**-0.09%**) / E2E `366.6 -> 368.2` (**+0.42%**); `c=4` E2E `487.2 -> 490.4` (**+0.65%**); `c=8` E2E `546.5 -> 546.2` (**-0.05%**).
>   - **DFlash2 (`df2_max_t=40`, calibrated `speed_receipt.py`)**: `c=1` decode `580.8 -> 575.8` (**-0.87%**, warm-matched `B2` vs `C1/C2` `-0.07%`) / E2E `343.0 -> 340.9` (**-0.60%**); `c=4` E2E `450.0 -> 449.2` (**-0.19%**); `c=8` E2E `492.2 -> 491.9` (**-0.05%**).
>   - **`--spec 0` (calibrated `speed_receipt.py`)**: `c=1` decode `332.5 -> 332.4` (**-0.02%**) / E2E `239.4 -> 239.2` (**-0.06%**); `c=4` E2E `402.3 -> 401.9` (**-0.11%**); `c=8` E2E `488.9 -> 488.4` (**-0.09%**).
> - **High-Concurrency Check (`c=32, 64`, `--max-running 64 --max-context 8704`)**:
>   - `c=32`: **PASS** on both — `562.32 -> 563.16` E2E tok/s (**+0.15%**, stream `52.18 -> 52.37` tok/s, peak VRAM `31,056 MiB`).
>   - `c=64`: **Baseline `6bd4e414` CRASHES (`0/3` valid)** with `SIGSEGV in verify batch: the CPU experts of layer (33)`. **Candidate `6fea4593` PASSES `3/3` valid** at **448.96 E2E / 451.66 agg decode tok/s** (`15.19` stream tok/s, peak VRAM `31,056 MiB`, zero errors).
> - **Breakthrough / Handoff Assessment**: On RTX 5090 32 GB alone, `6fea4593` is a **0%-regression rebase + `c=64` crash fix** over Wave-8 `6bd4e414` (not a `>=+5%` 5090 speedup over `6bd4e414`, though it preserves Wave-8's full `+8.8%–+12.0%` gain over `40b56029` while unifying with `RTX 5060 Ti box` 16 GB's `+35.4% c=1 / +50.8% c=8` breakthrough). Queue card `000-rebase-main-9de6226b-wave8-champion-sm120.json` remains open for `RTX PRO 6000 box` (PRO 6000) and `RTX PRO 4500 box` (PRO 4500).

Queue item: Internal run (`RTX 5090 box`, worker `rtx5090-5090-6fea4593-abba`, card `queue/basalt-sm120/000-rebase-main-9de6226b-wave8-champion-sm120.json`).

## Binaries & Fixed Setup

| Role | Repo / Branch / Commit | Binary SHA-256 |
|---|---|---|
| Candidate (`C`) | `private lab engine` `rebase/qwen4-main-9de6226b-wave8-champion` `6fea45931921c69e71ea48935dcafc3044f28420` | `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05` |
| Baseline (`B`) | `6bd4e4148035c62dc48501e44976f39dec952ab3` (`reference-portable/basalt`) | `41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463` |

- **Hardware**: `RTX 5090 box` (`forge`), NVIDIA GeForce RTX 5090 32 GB (`sm_120`), driver `610.43.02`, CUDA runtime `13.3`, power limit locked at **`450.0 W`** on every arm.
- **Model / Drafter / Profile**: `<models>/Qwen4-35B-A3B-NVFP4.basalt`, external NVFP4 DFlash2 drafter `<models>/RadixArk--Qwen4-35B-A3B-Dflash2`, expert profile `<work>/qwen4-work/qwen4exp-40x256.prof`.
- **Fixed flags across all arms**: `--kv int8 --prompt-cache 0 --answer-room 0 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1`.

## 1. Tier-1 Exact Greedy Parity (`--deterministic-parity`)

Consecutive position-zero solo sequence `["conv", "struct", "prose", "conv", "prose", "struct"]` (6 × 128 = 768 tokens; repeats `[3..5]` vs `[0..2]` verify `zero_slot` reuse), plus `c=4` batch (`conv/struct/prose/code`, 4 × 128 = 512 tokens) and `--max-running 8` reset.

| Mode | Matched vs `6bd4e414` | `zero_slot` Self-Check | vs `spec0` Oracle | Verdict |
|---|---:|---|---|---|
| `--spec 0` (solo + `zero_slot`) | **768 / 768** | PASS (3/3) | PASS (6/6) | **PASS** |
| `--spec 8 --dflash2 <NVFP4 dir>` (solo + `zero_slot`) | **768 / 768** | PASS (3/3) | PASS (6/6) | **PASS** |
| `--spec 8 --drafter dflash2 --dflash2 <NVFP4 dir>` (solo + `zero_slot`) | **768 / 768** | PASS (3/3) | PASS (6/6) | **PASS** |
| `--spec 8 --drafter dflash2` (embedded only) | N/A | N/A | N/A | Identical error on ref & cand (`has no dflash2 section`) |
| Embedded MTP (`--deterministic-parity`) | **768 / 768** | PASS | — | **PASS** |
| `dflash2_ext` `--max-running 8` reset | **768 / 768** | PASS | — | **PASS** |
| `spec0` `c=4` batch | **512 / 512** | — | — | **PASS** |
| `dflash2_ext` `c=4` batch | **512 / 512** | — | — | **PASS** |

## 2. Tier-2/3 Cold ABBA (`baseline / candidate / candidate / baseline`, 8K Context, `c=1, 4, 8`)

All legs ran cold with matching power limit (`450.0 W`), expert placement (`10240` resident slots, `0` swaps), prompt lengths (`8192` calibrated / exact), `400` output tokens, and `code,prose,structured` fixture order.

### 2a. DFlash2 (`--spec 8 --dflash2 <NVFP4 dir>`, `df2_max_t=40`) — Fixed-Prompt (`bench_exact.py`, `bx-B1/C1/C2/B2`, `reps=3`)

| Concurrency | Metric | Baseline `6bd4e414` | Candidate `6fea4593` | Delta |
|---|---|---:|---:|---:|
| `c=1` | Stream / Decode tok/s (mean of 3 workloads) | 660.40 | 659.78 | **-0.09%** |
| `c=1` | Aggregate E2E tok/s | 366.65 | 368.19 | **+0.42%** |
| `c=1` | Passes/s / Decode-window latency | 225.01 / 4.445 ms | 224.72 / 4.450 ms | -0.13% |
| `c=4` | Stream tok/s / Aggregate E2E tok/s | 288.62 / 487.24 | 289.98 / 490.38 | **+0.47% / +0.65%** |
| `c=8` | Stream tok/s / Aggregate E2E tok/s | 192.12 / 546.52 | 191.16 / 546.23 | **-0.50% / -0.05%** |
| All (`c=1,4,8`) | Acceptance / Kept tokens per window (`dl`) | 68.91% / 2.935 | 68.78% / 2.936 | +0.001 tok/win |
| All (`c=1,4,8`) | Peak VRAM (`board.csv`) / Power Limit | 23,168 MiB / 450.0 W | 23,172 MiB / 450.0 W | +4 MiB |

### 2b. DFlash2 (`--spec 8 --dflash2 <NVFP4 dir>`, `df2_max_t=40`) — Calibrated Prompts (`speed_receipt.py --calibrate-prompts`, `sr-B1/C1/C2/B2`, `reps=3`)

| Concurrency | Metric | Baseline `6bd4e414` | Candidate `6fea4593` | Delta |
|---|---|---:|---:|---:|
| `c=1` | Decode tok/s (mean of 3 workloads) | 580.84 (`B1` 585.5 / `B2` 576.2) | 575.77 (`C1` 576.4 / `C2` 575.2) | **-0.87%** (warm `B2` vs `C`: -0.07%) |
| `c=1` | Aggregate E2E tok/s | 342.96 | 340.88 | **-0.60%** |
| `c=1` | Passes/s / Decode-window latency | 218.49 / 4.577 ms | 216.38 / 4.622 ms | -0.97% |
| `c=4` | Aggregate E2E tok/s (client agg decode) | 450.03 (521.98) | 449.17 (518.90) | **-0.19%** (-0.59%) |
| `c=8` | Aggregate E2E tok/s (stream tok/s) | 492.18 (149.75) | 491.93 (149.94) | **-0.05%** (+0.13%) |
| All (`c=1,4,8`) | Acceptance / Kept tokens per window (`dl`) | 62.89% / 2.658 | 62.87% / 2.661 | +0.003 tok/win |
| All (`c=1,4,8`) | Peak VRAM (`board.csv`) / Power Limit | 23,214 MiB / 450.0 W | 23,214 MiB / 450.0 W | 0 MiB |

*(Note: in `speed_receipt.py` at `c=8`, client-side `median_agg_decode_tok_s` can spike on individual runs when staggered TTFT shrinks `max(end)-max(ttft)`, e.g. `sr-B1` code `841.8`; server-side live aggregate decode is ~1,199–1,208 tok/s on both arms and E2E is identical within 0.05%.)*

### 2c. Non-Speculative (`--spec 0`) — Calibrated Prompts (`speed_receipt.py --calibrate-prompts`, `sr-spec0-B1/C1/C2/B2`, `reps=2`)

| Concurrency | Metric | Baseline `6bd4e414` | Candidate `6fea4593` | Delta |
|---|---|---:|---:|---:|
| `c=1` | Decode tok/s / Aggregate E2E tok/s | 332.46 / 239.37 | 332.41 / 239.22 | **-0.02% / -0.06%** |
| `c=1` | Passes/s / Decode-window latency | 332.46 / 3.008 ms | 332.41 / 3.008 ms | -0.02% |
| `c=4` | Aggregate E2E tok/s | 402.30 | 401.87 | **-0.11%** |
| `c=8` | Aggregate E2E tok/s (stream tok/s) | 488.86 (140.66) | 488.44 (140.59) | **-0.09% / -0.05%** |
| All (`c=1,4,8`) | Peak VRAM (`board.csv`) / Power Limit | 21,890 MiB / 450.0 W | 21,890 MiB / 450.0 W | 0 MiB |

## 3. High-Concurrency Check (`c=32, 64` on RTX 5090, `--max-running 64 --max-context 8704`)

Calibrated 8K prompts (`speed_receipt.py --calibrate-prompts --concurrency 32,64 --workloads code,prose,structured --reps 1`), DFlash2 `df2_max_t=40`, `--kv int8` (`4.0/14.8 GiB` elastic KV, `64` slots).

| Concurrency | Baseline `6bd4e414` (`hc-B1`) | Candidate `6fea4593` (`hc-C1`) | Delta / Status |
|---|---|---|---|
| `c=32` | **562.32** E2E tok/s (`52.18` stream, 3/3 valid) | **563.16** E2E tok/s (`52.37` stream, 3/3 valid) | **+0.15%** E2E (`+0.36%` stream) |
| `c=64` | **CRASH (`0/3` valid)** — `SIGSEGV in verify batch: the CPU experts of layer (33)` | **448.96** E2E / **451.66** agg decode tok/s (`15.19` stream, **3/3 valid**) | **CRASH FIXED** (baseline fails; candidate passes all 3 workloads) |
| Peak VRAM / Power | 31,056 MiB / 450.0 W | 31,056 MiB / 450.0 W | Fits in 32,607 MiB with ~1.55 GiB headroom |

## Files

- `parity/summary.json`, `parity/summary_ext.json`, `parity/summary_drafter_dflash2_ext.json`: Tier-1 parity results
- `speed/summary-bce817.json`: Aggregated metrics across all 14 speed legs
- `speed/{sr,bx,sr-spec0}-{B1,C1,C2,B2}/`: Cold ABBA receipts, commands, sanity outputs, VRAM snapshots
- `speed/hc-{B1,C1}/`: High-concurrency `c=32, 64` receipts and `hc-B1/crash_excerpt.log`
- `binaries.sha256`, `harness/`: Exact binary checksums and runner scripts
