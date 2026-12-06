# GB10 (DGX Spark #1, sm_121a): Qwen4 RC1 Unified `4e74c440` Tier-2/3 decode + concurrency ABBA (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

**Verdict: PASS, parity-clean and perf-neutral.** Under the redefined GB10 batched oracle (`c=4 spec-0`), RC `4e74c440` is bit-identical to base `1a4c7f07` at c=4 in spec-0, DFlash2 and MTP. Decode and concurrency throughput sits within ±2.2% of base at c=1/4/8 for both drafters. At c=4 and c=8 every delta is inside the same-binary bracket spread. At c=1 the small deltas are consistent in direction but opposite per drafter (DFlash2 −1.2%, MTP +1.6% E2E), well below the ±5% materiality bar. This is not a breakthrough (no cell reaches ≥ +5%) and not a new GB10 champion. The RC's value on GB10 is the serve-mode batched parity path itself, which the base binary lacks.

| | |
|---|---|
| Card / lane | DGX Spark #1 (DGX Spark GB10, sm_121a, 128 GB unified) |
| Candidate | `4e74c440` (basalt sha256 `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d`, pre-staged CAS, not rebuilt) |
| Baseline | `1a4c7f07` (basalt sha256 `7db2b468216bb9279a8de46dd8135465fd10a4e78fb70b73dc11355e6c27b951`, pre-staged CAS) |
| Model | `Qwen4-35B-A3B-NVFP4.basalt`, DFlash2 = `RadixArk--Qwen4-35B-A3B-Dflash2`, MTP = built-in head |
| Prefill | **Skipped**, per Owner Directive 2026-12-04 17:56 CET. There are no 32K/131K prefill speed arms. TTFT is still recorded at 8K. |
| Guard | `memguard.sh` 2.5 GiB soft / 4 s hold / 1.0 GiB hard, via `sm121-39/guard.py`. No kills. |

## 1. Batched parity: `c=4 spec-0` oracle

Base `1a4c7f07` refuses keyword `BGEN` under `--deterministic-parity`: `ERR BGEN: no such free slot (--batch 0)`. Adding the serve-mode batched parity path is exactly what the RC commit does (see `raw/c4oracle_fail_nobatch/`, `raw/c4bi_fail_detparity/`). For a like-for-like comparison, both binaries therefore ran through the engine's own `tools/batch_identity.py` from the base tree, which is how internal run ran its base check: 4 slots, 512 tokens, card flags, no deterministic mode.

| c=4 together output, RC vs base | spec-0 | DFlash2 | MTP |
|---|---|---|---|
| 4 slots (conv, struct, prose, conv) | **bit-exact** | **bit-exact** | **bit-exact** |
| 1-slot reference | bit-exact | bit-exact | bit-exact |
| Together tok/s, base → RC | 128.4 → 128.6 | 184.6 → 184.2 | 135.3 → 135.3 |

Speculative c=4 vs `c=4 spec-0`, same binary. The pattern is identical on both binaries, so it predates the RC:

| first differing token per slot | conv | struct | prose | conv |
|---|---|---|---|---|
| DFlash2 vs spec-0 (base **and** RC) | 17 | = | 475 | = |
| MTP vs spec-0 (base **and** RC) | 17 | = | = | = |

The earlier run's RC deterministic-parity BGEN runs show the same behaviour (`tier1/c4_report.json` in the internal run receipt). They are A/A-stable, and DFlash2/MTP match RC c=4 spec-0 on conv, struct and code, with prose diverging late (DFlash2 @481, MTP @507). Speculative verify windows change the batch row shape, and GB10's batched decode is not batch-invariant (internal run). This is pre-existing variance, not an RC regression. Details: `c4_oracle.json`, `raw/c4bi/`.

## 2. Decode + concurrency ABBA (cold, bracketed base / RC / RC / base)

- Calibrated 8K prompts (8198–8219 tokens), workloads code, prose and structured, 400 output tokens, temperature 0, 3 reps, c = 1, 4, 8.
- Every arm is a fresh server process.
- Flags: `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --spec 8 {--dflash2 DIR | --drafter mtp} --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40 --max-running 8 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic`. `df2_max_t=40`, the qualified GB10 width, is held constant across all arms.
- Order: DF A1, B1, B2, A2, then MTP A1, B1, B2, A2 (18:29–19:41 CET). All 8 arms rc=0, with 117/117 timed requests valid and on-length.

Base = mean(A1, A2); RC = mean(B1, B2). The aggregate is the median over workloads.

### Headline: aggregate E2E tok/s (includes 8K prefill + TTFT) and aggregate decode tok/s

| Drafter | c | E2E agg, base → RC | Δ | Decode agg, base → RC | Δ | Per-stream decode, base → RC |
|---|---|---|---|---|---|---|
| DFlash2 | 1 | 69.11 → 68.25 | −1.2% | 106.52 → 104.38 | −2.0% | 106.5 → 104.4 |
| DFlash2 | 4 | 95.59 → 96.22 | +0.7% | 111.72 → 110.62 | −1.0% | 47.3 → 48.3 |
| DFlash2 | 8 | 107.77 → 107.49 | −0.3% | 115.37 → 115.07 | −0.3% | 29.4 → 29.3 |
| MTP | 1 | 55.78 → 56.70 | +1.6% | 77.88 → 79.59 | +2.2% | 77.9 → 79.6 |
| MTP | 4 | 87.83 → 88.03 | +0.2% | 99.58 → 98.89 | −0.7% | 39.3 → 39.3 |
| MTP | 8 | 105.95 → 106.03 | +0.1% | 113.28 → 113.41 | +0.1% | 28.5 → 28.4 |

Bracket noise: at c=4 and c=8 every Δ is within the A1/A2 and B1/B2 spread. At c=1 both RC arms sit on the same side of both base arms: DFlash2 E2E A 69.19/69.03 vs B 68.88/67.62, MTP decode A 78.24/77.51 vs B 80.09/79.08. These are small, opposite-signed per-drafter shifts (≤ 2.2%), with no material regression or gain.

### Cold vs warm-steady (E2E aggregate tok/s; cold = rep 0 of each cell, warm = median of reps 1–2)

| Drafter | c | cold base → RC | warm base → RC |
|---|---|---|---|
| DFlash2 | 1 | 67.59 → 67.72 | 67.69 → 69.03 |
| DFlash2 | 4 | 95.75 → 96.89 | 96.37 → 96.02 |
| DFlash2 | 8 | 107.85 → 107.42 | 107.82 → 107.63 |
| MTP | 1 | 56.45 → 57.16 | 55.98 → 56.70 |
| MTP | 4 | 87.39 → 87.16 | 87.75 → 87.98 |
| MTP | 8 | 105.34 → 105.34 | 105.88 → 105.91 |

The "decode agg" at c=4 is noisy rep to rep (110–154 tok/s within one arm) because the four 8K prefills are staggered and the decode span starts at the first stream's first token. Use E2E agg or the engine-window rate below for c=4 comparisons.

### Engine windows (verify passes)

| Drafter | c | ms/window base → RC | passes/s | rows/window | kept tok/slot/window | engine agg tok/s | acceptance |
|---|---|---|---|---|---|---|---|
| DFlash2 | 1 | ≈24.9 → 24.8 (1000/step rate) | 40.2 → 40.3 | — | 2.56 → 2.59 | — | 38.8% → 40.0% |
| DFlash2 | 4 | 41.75 → 41.56 | 23.95 → 24.05 | 14.1 → 13.9 | 2.32 → 2.29 | 216.9 → 216.7 | 50.7% → 51.0% |
| DFlash2 | 8 | 33.74 → 34.12 | 29.65 → 29.30 | 8.05 → 8.00 | **1.00 → 1.00** | 237.1 → 235.2 | (few drafts) |
| MTP | 1 | ≈22.2 → 22.4 | 45.05 → 44.55 | — | 1.77 → 1.79 | — | 71.1% → 72.2% |
| MTP | 4 | 25.05 → 25.13 | 39.95 → 39.80 | 3.98 → 3.98 | 1.00 → 1.00 | 158.2 → 158.9 | (few drafts) |
| MTP | 8 | 34.92 → 34.84 | 28.65 → 28.70 | 7.97 → 7.96 | 1.00 → 1.00 | 228.3 → 228.4 | (few drafts) |

- **`df2_busy_slots=8` triggers at c=8.** DFlash2 windows drop to about 8 rows with 1.00 kept token per slot (window = 1, `qfn_session.cpp` busy path). At c=4 DFlash2 still drafts: 14 rows and 2.3 kept per slot.
- **MTP in batched windows (c≥4)** keeps 1.00 token per slot with rows equal to slots, so MTP drafting is effectively inactive once batched on this build, identically on base and RC. This is why MTP c=4 is about 8% behind DFlash2 c=4. At c=8 both drafters run plain windows.
- Under MTP the engine logs `--exp q80p_2048=1 ignored: the MTP draft head reads the head's Q8_0 rows`, the same on both binaries.
- At c≥4, "acceptance" in the engine-window blocks rests on very few offered drafts and is not meaningful.

### Memory, swap, fallbacks

| | DF A1 | DF B1 | DF B2 | DF A2 | MTP A1 | MTP B1 | MTP B2 | MTP A2 |
|---|---|---|---|---|---|---|---|---|
| Peak RSS (server group, GiB) | 46.73 | 46.69 | 46.69 | 46.69 | 45.78 | 45.78 | 45.78 | 45.77 |
| Min MemAvailable (GiB) | 68.1 | 68.0 | 68.1 | 68.1 | 69.0 | 69.0 | 69.0 | 69.0 |
| `pswpout` Δ (pages) | 0 | 0 | 0 | 0 | 0 | 279 | 0 | 62 |
| Mapped PLE active | yes | yes | yes | yes | yes | yes | yes | yes |
| Fallbacks / OOM / errors | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

- Server-group RSS peak is about 46.7 GiB with DFlash2 and 45.8 GiB with MTP, the same for base and RC. Host-wide peak = MemTotal 121.7 GiB − min MemAvailable 68.0 GiB ≈ 53.7 GiB of unified memory.
- Swap-out delta was **0 on 6 of 8 arms**. MTP B1 (279 pages ≈ 1.1 MiB) and MTP A2 (62 pages ≈ 0.25 MiB) saw tiny background swap-outs while MemAvailable stayed ≥ 69 GiB. That is kswapd trimming idle pages of other host processes, not engine memory pressure, and it hit one base arm and one RC arm.
- DGX Spark #1 carried about 4.7 GiB of pre-existing swap from earlier sessions (SwapFree 11.3 of 16.0 GiB).

## 3. Before → after summary for the release notes

`1a4c7f07 → 4e74c440` on GB10 DGX Spark #1, 8K calibrated, E2E aggregate tok/s:

- **DFlash2:** c=1 69.1 → 68.3, c=4 95.6 → 96.2, c=8 107.8 → 107.5
- **MTP:** c=1 55.8 → 56.7, c=4 87.8 → 88.0, c=8 106.0 → 106.0
- Parity: c=4 spec-0 oracle bit-exact RC == base (spec-0 / DFlash2 / MTP); c=1 exact (internal run).
- Breakthrough: **no**. The RC is neutral (|Δ| ≤ 2.2%, no material change). It is release-safe on GB10 and is not a new champion.

## Files

- `summary.json`: per-arm analysis (analyze.py + per-rep cold/warm) and the base vs RC table with A1/A2 and B1/B2 values.
- `c4_oracle.json`: c=4 batch_identity comparisons.
- `harness/`: `abba.sh`, `arm.sh`, `run_arm.py`, `speed_receipt.py` (adds per-rep arrays only), `analyze.py`, `summarize.py`, `c4bi.sh`, `c4bi_cmp.py`, `c4oracle.py`.
- `raw/<arm>/`: `receipt.json`, `bench.log`, `server.log`, `engine.arm.log` (the engine log trimmed to the arm's wall-clock span), `launch.json`, `engine.sha256`, meminfo/vmstat before and after, memguard log, `min_kib`, `peak_rss_kib`, `telemetry.csv`, preflight.
- `raw/c4bi/`: batch_identity logs and token reports for base and RC × spec-0, DFlash2, MTP.
- `raw/*fail*`: the two aborted oracle attempts (base has no deterministic BGEN), kept for the record.
