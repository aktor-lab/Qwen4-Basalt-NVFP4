# GB10 (DGX Spark #1, sm_121a): DecodeBench-matched c=1/2/4/8 baseline + batched DFlash2 depth sweep on RC `817913cb` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: CONDITIONAL KEEP for runtime flag `df2_c4_cap=16`.** No builds and no kernel edits: every arm ran the pre-staged CAS binary `8925618a` (RC `817913cb`).

- **DecodeBench-matched aggregate, DFlash2 default (short code/prose prompts, 400 tok, T=0):** c=1 **105.3**, c=2 **126.7**, c=4 **169.0**, c=8 **220.6** tok/s. Plain: 67.6 / 105.1 / 149.1 / 216.5.
  - Our c=4 and c=8 numbers sit inside the outside 163–242 tok/s SGLang/Sparkles range.
  - Most of the "96.2/107.5 vs 163–242" gap was the prompt length: our standard cells use 8K prompts, DecodeBench uses ~80-token prompts.
- **Breakthrough at c=4:** `df2_c4_cap=16` caps each DFlash2 batch window at 16 rows (4 per slot) when 4–7 slots run.
  - Cold A→B→B→A, short prompts, c=4: aggregate **166.9 → 181.0 tok/s (+8.45%)**, brackets separated. Per-stream 47.4 → 52.5 (+10.7%).
  - Screen (independent server): 166.5 → 178.4.
  - 8K iterate c=4: aggregate +2.61% (separated), per-stream +4.6%.
  - c=8 is neutral (−0.13% short, +0.40% 8K). c=1 is unaffected by construction.
- **Keeping DFlash2 on at c=8 loses.** With `df2_busy_slots=16`/`0`, full-depth DF2 at c=8 runs **204–205 vs 221–223 tok/s (−8%)**. `df2_max_t=64` reads 203.5, also worse. Shallow windows at c=8 (`df2_busy_window=2/3`, `df2_c8_cap=16/24`) land between −2% and +1%, so the default (drafting stands down at 8 slots) stays.
- **Parity, not bit-exact.**
  - DFlash2 is token-exact vs Plain (`--spec 0`) at c=1, but **not at c≥2 on this binary even with default flags**. Default DF2 vs Plain differs in 1 slot at each of c=2/4/8, first divergence at tokens 78 / 135 / 65 of 256. This is pre-existing: batched verify windows change the GEMM row count M, so the accumulation order differs from the M=c Plain step.
  - `df2_c4_cap=16` matches default DF2 exactly at c=1/2/8. At c=4, 1 of 4 slots diverges from default DF2 at token 135, and B diverges from Plain *later* than A does (token 149 vs 135).
  - So B stays in the same "greedy-equivalent, not bit-exact" class as default DFlash2. That is why the verdict is CONDITIONAL, not an exact-tier KEEP.

| | |
|---|---|
| Card / lane | DGX Spark #1 (DGX Spark GB10, sm_121a, 121 GiB unified) |
| Binary | `<cas>/8925618a0d99a0c38676f55f5eac693ab25de3ba5259f0125ce93edcb841b54c/basalt` = RC `817913cbee4736e5e64ea0e86ae0a529c504a163` (internal run KEEP). Zero builds. |
| Server | `serve.server --max-running 32 --max-context 8848 --expert-cache 10240 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 --kv int8 --ple-io mapped --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,<df2 flags>`; DF2 arms add `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`, Plain `--spec 0` |
| Guard | `guard.py` → `memguard.sh` 2.5 GiB soft / 4 s / 1.0 GiB hard on all 18 servers + 3 parity engines; no kills; all rc=0; lowest MemAvailable 62.9 GiB |
| Driver | 595.99.02 |
| Prefill | Not benchmarked (Owner Directive: decode + concurrency only) |

## 1. Baseline (`raw/BASE_DF`, `raw/BASE_PL`)

The DecodeBench-matched cell is `speed_receipt.py --contexts 128 --no-calibrate-prompts` with the plain short `code`/`prose` task prompts (77–87 prompt tokens, a unique nonce per stream), 400 max tokens, T=0, 3 reps. The standard cell is `--profile qualify` (8K calibrated, code/prose/structured, 3 reps, 400 tok). E2E aggregate is the median over workloads of `median_agg_tok_s`; per-stream is `median_stream_tok_s`.

| c | DF2 short agg | Plain short agg | DF2 vs Plain | DF2 8K agg | Plain 8K agg | DF2 short per-stream | Plain short per-stream |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **105.25** | 67.64 | +55.6% | 69.91 | 51.08 | 111.53 | 70.12 |
| 2 | **126.72** | 105.12 | +20.5% | 77.82 | 70.13 | 70.00 | 55.39 |
| 4 | **168.99** | 149.13 | +13.3% | 92.50 | 89.04 | 46.86 | 40.34 |
| 8 | **220.62** | 216.54 | +1.9% | 107.93 | 106.42 | 31.20 | 30.32 |

With `df2_c4_cap=16` the DF2 short-prompt line becomes about **105 / 127 / 181 / 222 tok/s** at c=1/2/4/8.

## 2. Batched DFlash2 depth screen (`raw/SCR_*`, `raw/SIDE_*`; short prompts, c=2/4/8, code+prose, 2 reps, 400 tok)

| Arm | DF2 flags (on top of the common `--exp`) | c=2 agg | c=4 agg | c=8 agg |
|---|---|---:|---:|---:|
| SCR_A0 (default) | `df2_busy_slots=8` | 128.80 | 168.03 | 223.44 |
| SCR_S16 | `df2_busy_slots=16` (DF2 stays on at c=8) | 128.82 | 167.50 | 204.30 |
| SCR_S0 | `df2_busy_slots=0` (never stand down) | 127.68 | 168.68 | 204.92 |
| SCR_W2 | `df2_busy_slots=8,df2_busy_window=2` | 127.17 | 166.81 | 222.99 |
| SCR_W3 | `df2_busy_slots=8,df2_busy_window=3` | 128.82 | 168.26 | 218.42 |
| SCR_C8x16 | `df2_busy_slots=16,df2_c8_cap=16` | 125.84 | 168.88 | 225.94 |
| SCR_C8x24 | `df2_busy_slots=16,df2_c8_cap=24` | 124.85 | 166.81 | 216.22 |
| **SCR_C4x16** | `df2_busy_slots=16,df2_c4_cap=16,df2_c8_cap=24` | 127.64 | **178.43** | 218.34 |
| SCR_MT64 | `df2_busy_slots=16,df2_max_t=64` | 128.12 | 166.56 | 203.51 |
| SCR_A1 (default) | `df2_busy_slots=8` | 127.59 | 164.93 | 220.67 |
| SIDE_C4x12 | `df2_busy_slots=8,df2_c4_cap=12` | 127.16 | 175.26 | 223.30 |
| SIDE_C4x20 | `df2_busy_slots=8,df2_c4_cap=20` | 124.00 | 166.81 | 222.50 |

`S16` and `S0` are the same configuration for c ≤ 8. Their agreement (within 0.6%) is a free A/A noise check.

## 3. Confirmation: cold A → B → B → A (`raw/ABBA_*`, `abba_summary.json`)

A is `df2_busy_slots=8` (the default). B is `df2_busy_slots=8,df2_c4_cap=16`. Each arm is a fresh server running the short-prompt screen sweep and then `--profile iterate` 8K cells at c=2/4/8.

| Sweep | c | E2E agg A1 / B1 / B2 / A2 | A → B | Δ | separated | per-stream A → B | Δ |
|---|---:|---|---|---:|---|---|---:|
| short | 2 | 128.09 / 127.63 / 123.38 / 127.90 | 127.99 → 125.51 | −1.94% | yes* | 71.28 → 70.38 | −1.27% |
| **short** | **4** | 165.69 / **181.51 / 180.53** / 168.14 | 166.91 → **181.02** | **+8.45%** | **yes** | 47.41 → 52.47 | **+10.67%** |
| short | 8 | 221.92 / 222.53 / 221.62 / 222.81 | 222.37 → 222.07 | −0.13% | no | 31.36 → 31.34 | −0.06% |
| 8K iterate | 2 | 57.42 / 56.62 / 57.14 / 57.19 | 57.30 → 56.88 | −0.74% | yes* | 59.15 → 56.41 | −4.64% |
| 8K iterate | 4 | 62.88 / 64.56 / 64.81 / 63.21 | 63.05 → 64.69 | +2.61% | yes | 43.08 → 45.08 | +4.64% |
| 8K iterate | 8 | 70.49 / 70.69 / 70.75 / 70.38 | 70.44 → 70.72 | +0.40% | yes | 30.60 → 30.81 | +0.69% |

\* `df2_c4_cap` only fires when 4–7 slots run (`QfnSession::round_rows`), so c=2 runs an identical code path in A and B. The c=2 "separation" comes from one workload, B2 prose at 120.6, and is noise. In the 8K iterate cells, per-stream c=2 is dominated by the 8K TTFT.

**Mechanism.** At c=4 the default lets each slot fill a full 8-row DFlash2 window, so a batch window has 32 verify rows. That exceeds the device-planned expert tail (`kVerifyDmMaxRows = 16`), and windows above it plan experts on the host. The cost of that extra planning round exceeds what the deeper drafts return at DF2's ~45% acceptance. Capping at 16 rows (4 per slot) keeps the window on the device-planned path, which is why 12 rows also helps (175.3 vs screen-A mean 166.5, +5.3%) while 20 rows is neutral. At c=2 the window is already 16 rows. At c=8 the cheapest option is to stand down entirely, which is the existing `df2_busy_slots=8` default.

## 4. Greedy parity (`raw/parity/`)

`harness/parity.py` drives the engine directly via `--serve`, with 8K fixture prompts, 256 tok per slot, T=0, and c=1,2,4,8 in that order inside one engine. It ran Plain `spec0`, DF2 default (`df2A`) and DF2 + `df2_c4_cap=16` (`df2B`). The table shows mismatched slots and the first differing token.

| Comparison | c=1 | c=2 | c=4 | c=8 |
|---|---|---|---|---|
| df2A vs spec0 | exact | 1/2 slots @78 | 1/4 @135 | 1/8 @65 |
| df2B vs spec0 | exact | 1/2 @78 | 1/4 @149 | 1/8 @65 |
| df2B vs df2A | exact | exact | 1/4 @135 | exact |

The run log's `exact=1` lines are a logging bug in the original `main2.sh`, which read `$?` too late. It is fixed in the harness copy here, and `cmp_*.json` `"exact": false` is authoritative.

## Follow-ups (enqueued)

1. Make the DF2 batch-window cap default to `kVerifyDmMaxRows` (16) for 4 ≤ slots < `df2_busy_slots` on sm_121. This is the same cap the non-DF2 path already applies via `dm_rows()`. Run an exact-tier ABBA on the default flip.
2. Investigate the pre-existing DF2-vs-Plain greedy divergence at c≥2 (batched verify M-dependent accumulation) if the release needs bit-exact DF2 == Plain at batch.

## Reproduction

`harness/` contains:
- `main1.sh`: baseline + screen.
- `main2.sh`: ABBA + side arms + parity.
- `arm.sh` and `run_arm.py`: one guarded server and its named sweeps.
- `parity.py` and `cmp.py`.
- `summ.py` and `analyze.py`.
- `speed_receipt.py`: private control repo copy.

Every launch went through `the internal benchmark runner run/wait --gpu DGX Spark #1 --max-wait 600` (jobs `db228-main1`, `db228-main2`; logs in `raw/job_main*.log`).
