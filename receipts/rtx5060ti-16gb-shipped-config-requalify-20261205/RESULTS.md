# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`) — internal run: re-qualify the shipped 16 GB 8K DFlash2 config

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict: CONDITIONAL.** The shipped config runs clean and exact (`--deterministic-parity` gate `3,938/3,938` tokens incl. `bgen8`, zero crashes, zero preemptions, all 968 prompts at exactly 8,192 tokens), but it does **not** reproduce the public 16 GB row.
> - **Shipped config** (pack `85d2c8607e` + engine `6278d542` + profile `2a49b086` + explicit RadixArk DFlash2): **104.8 / 105.9 / 103.8 / 123.6 tok/s** `c=1` decode (prose / code / conv / structured), **154.4 / 152.7 / 152.5 / 165.7** `c=4`, **195.1 / 183.4 / 190.3 / 203.1** `c=8`. On the public row's own three workloads (prose, code, structured) that is **111.4 / 157.6 / 193.9** against the published **127.65 / 181.43 / 218.82** (−12.7% / −13.1% / −11.4%).
> - **The gap is the expert profile.** In the same session, A→B→B→A, the previous 81,940 B profile `ac2ea854` is **+20.5% to +54.1%** faster on every prose/conv/structured cell (all 95% CIs above zero) and +4..+21% on code. Mechanism: decode expert-cache hit rate **61.5% → 76.0%** at `c=1` and **54.7% → 70.9%** at `c=8` with identical slots and VRAM. With `ac2ea854` the 3-workload means are **136.6 / 203.2 / 251.6**, at or above the public row.
> - **But `ac2ea854` changes the greedy output** on the official pack (`272/3,072` tokens match `2a49b086` at `c=1`, first diffs at token 1–48), so swapping the pin back needs a quality check (KLD vs BF16) and a DF2-vs-`--spec 0` gate on that profile first.

Queue item: Internal run (`RTX 5060 Ti box`, `lease_epoch=26`, worker `pufferfish-16gb-requalify`), requested by Release Bot. Run: `tools/gpu_run.py run --profile qualify` job `qualify`, COMPLETED in 3,363 s, 20/20 launches OK.

## Setup (exactly what users get)

| Component | Value | SHA-256 |
|---|---|---|
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` @ `85d2c8607e`, 46,176,601,478 B | `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` |
| Engine | Basalt `6278d542` (internal runs build, CAS), 187,317,000 B, CUDA 13.4.92 + g++-15, `sm_120` | `5ff94f81129f430f66fc1c5dcabb586f1bf0ceb068ec767ceeec31ecc8c74221` |
| Profile A (shipped) | `configs/profiles/qwen4exp-40x256.prof`, 40,980 B | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |
| Profile B (previous) | `qwen4exp-40x256.prof`, 81,940 B (RC2 unified `data/profiles`) | `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b` |
| Drafter | RadixArk `Qwen4-35B-A3B-Dflash2`, `model.safetensors` 790,326,352 B (+ `config.json` 2,072 B, `62812584…`), passed explicitly with `--dflash2 <dir>` on every DF2 leg | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |

- **Hardware**: `RTX 5060 Ti box` RTX 5060 Ti 16 GB, driver `595.71.05`. **Stock clocks**: no locks, no offsets, power limit **180.00 W = default** (min 150, max 180), max SM clock 3,090 MHz; in-run SM peak 2,760 MHz, board power peak 137–150 W, P0, "Applications Clocks Setting" event reason not active (`logs/clocks-*.txt`).
- **Flags** (`configs/rtx5060ti-16gb-wave8-champion-6fea4593.toml`, i.e. `tools/start.sh --tier 16gb --mode dflash2 --dflash2 <dir> --max-running c` plus `--peer-adapt-swaps 0 --suffix-draft 0`): `--serve --gpu 0 --spec 8 --kv int8 --max-running c --max-context 8704 --ple-io direct --ram-reserve-mib 6144 --prompt-cache 0 --mmap-experts --kv-resident 0 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --expert-cache 6300|6200|5600 (c=1|4|8) --pool-workers 8 --adapt-swaps 0 --peer-adapt-swaps 0 --prefill-cpu-share 0 --suffix-draft 0 --expert-profile <A|B> --dflash2 <RadixArk dir> --exp a3b_down_stream_min=65,df2_max_t=8`.
- **Method**: native `--serve` wire (same as the public row's internal run harness), one fresh process per (c, arm), one 32-token warmup, then prose / code / conv / structured × 3 reps, each an exact **8,192-token** prompt (fixture + rotated padding) + **256** greedy tokens (`temperature=0`), `c` concurrent streams via `BGEN`. Decode tok/s = sum over streams of (tokens − 1) / (last − first token wall time), the public row's definition; E2E includes the 8K prefill. Shipped numbers are the mean of the A1 and A2 arms (6 requests per cell).
- **Isolation**: rootless Docker `python:3.12-slim`, `--device nvidia.com/gpu=0`, `CUDA_VISIBLE_DEVICES=0`, asserts `/dev/nvidia0` present and `/dev/nvidia1` absent, `--read-only --network=none --memory=15g`; root-disk floor ≥16 GB and VRAM floor checked every second (never breached; min free VRAM 1,125 MiB).

## 1. Shipped config tok/s and profile ABBA (A1 → B1 → B2 → A2)

Decode tok/s (aggregate over streams). Δ = B mean vs A mean with Welch 95% CI (n = 6 + 6).

| c | Workload | A1 | B1 | B2 | A2 | **Shipped (A)** | E2E (A) | Profile B vs A |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | prose | 105.31 | 119.38 | 134.56 | 104.19 | **104.75** | 57.30 | **+21.21%** [+7.27, +35.16] |
| 1 | code | 106.44 | 125.15 | 130.21 | 105.40 | **105.92** | 58.86 | **+20.54%** [+11.71, +29.38] |
| 1 | conv | 104.02 | 144.63 | 144.21 | 103.65 | **103.84** | 58.30 | **+39.08%** [+31.47, +46.70] |
| 1 | structured | 123.36 | 154.32 | 156.20 | 123.89 | **123.62** | 64.31 | **+25.59%** [+9.91, +41.27] |
| 4 | prose | 154.41 | 228.52 | 229.14 | 154.43 | **154.42** | 64.24 | **+48.19%** [+37.26, +59.11] |
| 4 | code | 152.70 | 167.74 | 168.07 | 152.63 | **152.66** | 74.12 | **+9.99%** [+7.55, +12.42] |
| 4 | conv | 152.37 | 215.79 | 215.72 | 152.56 | **152.47** | 71.54 | **+41.51%** [+35.30, +47.71] |
| 4 | structured | 166.00 | 214.36 | 211.58 | 165.44 | **165.72** | 77.74 | **+28.51%** [+22.64, +34.38] |
| 8 | prose | 198.59 | 298.17 | 298.87 | 191.62 | **195.10** | 66.47 | **+53.01%** [+45.06, +60.95] |
| 8 | code | 183.62 | 180.42 | 201.24 | 183.14 | **183.38** | 78.86 | +4.06% [−8.69, +16.82] (n.s.; one B1 rep at 150.9) |
| 8 | conv | 191.05 | 293.00 | 293.37 | 189.56 | **190.31** | 76.03 | **+54.06%** [+46.02, +62.09] |
| 8 | structured | 203.62 | 264.91 | 265.79 | 202.58 | **203.10** | 79.59 | **+30.65%** [+25.29, +36.01] |

- **Bracket health**: A1 ≈ A2 and B1 ≈ B2 in every cell (largest same-arm drift: `c=8` prose A 198.6 vs 191.6; `c=1` prose B 119.4 vs 134.6); A1/A2 and B1/B2 outputs are token-identical (below).
- **Decode expert-cache hit rate** (engine log): A 61.5% / 60.6% / 54.7% vs B 76.0% / 75.4% / 70.9% at `c=1/4/8`. DF2 acceptance is the same for both profiles (A 0.67–0.69, B 0.66–0.72), and prefill is slightly faster with B (median 1,770–1,790 ms vs 1,918–1,950 ms). Both profiles load as "10240 ranked pairs, built for 10240 slots"; VRAM free after load is identical (1,808 / 1,878 / 2,780 MiB).
- **Against the public row** (cold single-request launches, 400 tokens, three fixtures code / structured / technical-prose, measured on `6fea4593` with the pre-#1263 pack and the 81,940 B profile): the three-workload mean of the shipped config is 111.4 / 157.6 / 193.9 tok/s vs 127.65 / 181.43 / 218.82. Profile B on the official pack gives 136.6 / 203.2 / 251.6.
- **`--spec 0` reference** (shipped config, profile A, same prompts, det=0): `c=1` 81.2 / 81.6 / 81.5 / 83.6; `c=4` 141.9 / 139.3 / 138.7 / 147.2; `c=8` 192.1 / 183.1 / 188.6 / 202.0 (prose / code / conv / structured). Shipped DF2 is +27..+48% at `c=1`, +9..+13% at `c=4` and +0.2..+1.6% at `c=8` (with `df2_max_t=8`, DF2 offers few drafts when 8 streams are active: 1,152 of 1,667 offers accepted across the whole `c=8` launch vs 5,023/7,514 at `c=4`).

## 2. Exact greedy parity (DF2 vs `--spec 0`)

| Check | Tokens matched | Streams exact | Verdict |
|---|---:|---:|---|
| `--deterministic-parity` gate, `--max-running 8`, slots 5,600: solo × 4 workloads (256 tok each) | **1,024/1,024** | 4/4 | PASS |
| same, `bgen4` (4 × 8K prompts, 256 tok) | **1,024/1,024** | 4/4 | PASS |
| same, **`bgen8`** (8 × 8K prompts, 256 tok; one stream stops at 98 in both arms) | **1,890/1,890** | 8/8 | PASS |
| **Gate total** | **3,938/3,938** | **16/16** | **PASS** |
| User config (det=0), `c=1`, 12 requests | **3,072/3,072** | 12/12 | PASS |
| User config (det=0), `c=4`, 12 batches × 4 | 9,272/11,693 | 35/48 | drift (known 16 GB `c=4` batch-composition drift, see below) |
| User config (det=0), `c=8`, 12 batches × 8 (`bgen8`) | 21,810/23,102 | 89/96 | drift |
| DF2 A/A repeat (A1 vs A2), `c=1 / 4 / 8` | 3,072/3,072 · 11,693/11,693 · 23,102/23,102 | 12/12 · 48/48 · 96/96 | repeatable |
| Profile B A/A repeat (B1 vs B2), `c=1 / 4 / 8` | 3,072/3,072 · 11,790/11,790 · 23,338/23,338 | all | repeatable |
| **Profile B vs profile A** (same prompts, DF2) `c=1 / 4 / 8` | 272/3,072 · 1,272/11,875 · 3,156/23,622 | 0/12 · 0/48 · 1/96 | **profile changes the output** |

Without `--deterministic-parity`, the DF2 and `--spec 0` arms schedule different batch windows. On 16 GB partial residency that changes the batched numerics, which the 6fea4593 receipt already documents (`c=4` `--spec 0` A/A 431/512). Each arm is token-identical across launches; `c=1` is exact without the flag.

## 3. Prefill step (8,194 tokens)

All 968 measured prompts are exactly **8,192 tokens** (max 8,192; 0 reused). Every request lands on the **fast side** of the step (≤ 8,193): median prefill **1,928 ms** (min 1,731, max 2,705, first request of a launch), ~4,250 tok/s. Prompts of 8,194+ tokens were not sent.

## 4. Informational: without `--dflash2` (bundled block drafter)

`tools/start.sh --tier 16gb --mode dflash2` on `6278d542` without `--dflash2` passes `--spec 8` alone. The engine then uses the pack's own in-pack DFlash2 section: the model reports 19.9 GiB instead of 18.9 GiB, and there is no external-drafter line. Same flags otherwise, profile A:

| c | prose | code | conv | structured | Drafts accepted / offered (launch) | vs `--spec 0` (det=0) |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 98.51 | 98.60 | 95.66 | 121.72 | 1,719/2,455 | 3,072/3,072 exact |
| 4 | 137.53 | 137.57 | 134.47 | 144.45 | 148/208 | 4,331/11,828 |
| 8 | 189.23 | 181.58 | 187.78 | 199.63 | 53/76 | 22,520/23,102 |

This is 2–8% below the explicit RadixArk drafter at `c=1`, and at `c=4` it is back at `--spec 0` speed because it offers almost no drafts. The `start.sh` line saying "d3ddafb4 auto-selects dflash2-nvfp4" does not apply to `6278d542`.

## Follow-ups

1. Replace the public 16 GB DF2 row with the shipped-config numbers above, or
2. Re-pin `ac2ea854` (81,940 B) for the 16 GB tier, but only after a KLD/quality comparison against `2a49b086` on the official pack and a DF2-vs-`--spec 0` gate on `ac2ea854`, because the profile changes the greedy output on this card.
3. Make `start.sh --tier 16gb --mode dflash2` pass the RadixArk drafter, or document `--dflash2` as required on `6278d542`.

## Files

- `summary.json`: all cells, CIs, parity counts, per-launch hit rate / acceptance / VRAM / power / clocks.
- `provenance.json`: hashes (pack, engine, profiles, drafter, fixtures), clocks, lease.
- `harness/`: `run337.sh` (sandbox + guards), `measure337.py` (one launch), `all337.py` (orchestration order), `analyze337.py`.
- `logs/launch-json-with-output-ids.tar.gz` (all output token ids), `logs/engine-gpu-ram-logs.tar.gz`, `logs/clocks-*`.
