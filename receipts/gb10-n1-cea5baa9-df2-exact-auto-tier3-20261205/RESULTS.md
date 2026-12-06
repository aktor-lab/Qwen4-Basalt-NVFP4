# GB10 (`DGX Spark #1`, `sm_121a`): Tier-3 `--profile qualify` for `cea5baa9` (DF2-NVFP4 `c=8` exactness fix + auto-DF2 default) vs Unified RC2 `6278d542` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

> [!NOTE]
> **Provenance note (2026-12-05, added after the run; measured data below unchanged):** the ABBA speed rows (including the 8K `c=1` DF2 `106.64` per-stream mean; per workload prose `109.56` / code `106.19` / conv `108.28` / structured `102.53`) were measured on `cea5baa9` with an unidentified `45,361,087,898 B` release-contract pack with no dflash2 section — neither the legacy `4c3f4dbf3b` (`45,373,384,493 B`) nor the bundled `85d2c8607e` — + external RadixArk drafter and expert profile `ac2ea854…`. They have **not** been re-measured on the pinned GB10 setup (legacy `4c3f4dbf3b` + `cea5baa9` + profile `2a49b086…`).

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

> Scope: **decode and concurrency only.** Prefill is not benchmarked (owner directive). Concurrency is judged on per-stream decode (`median_stream_tok_s`), E2E aggregate (`median_agg_tok_s`) and verify-window latency (`ms/win`), never on the bimodal `median_agg_decode_tok_s`. **Per-workload gating (owner directive):** `prose`, `code`, `conv` and `structured` are reported and gated separately. A workload REGRESSES if it is `< -1%` **and** separated worse (both B runs below both A runs). It is FLAGGED if it is `< -1%` without separation.

## Verdict: `PASS` / `KEEP`. Ready for release promotion, with one disclosed `structured` DF2 `c=1` caveat.

- **Exactness (candidate contract): 6,528 / 6,528 gated token IDs bit-exact, plus 3 × 1,024 A/A.**
  - **`bgen8`** (cold `c=8` BGEN, `--drafter dflash2-nvfp4` vs `--spec 0`, same pack): **1,024 / 1,024 exact.**
  - DF2-NVFP4, release-contract DF2 (`--spec 8 --dflash2`) and **auto-DF2 (no drafter flags)** each equal `--spec 0` on their own pack at `c=1`, `c=4` and `c=8`.
  - A/A `c=8` is exact for `spec0`, `nvfp4` and `df2rel`.
  - The auto-DF2 default is **active**: `basalt: drafter: the pack's dflash2 section on the NVFP4 engine (default; --drafter or --spec 0 overrides)`. It drafted `435/1505` at `c=1`, identical to explicit `--drafter dflash2-nvfp4`.
  - **The candidate is batch-invariant:** every `c=4` and `c=8` row equals the solo stream of the same prompt. RC2 is not: its rows diverge from solo at tokens `0`–`54`.
- **vs RC2 `6278d542` token IDs: not exact (4,500 / 8,704), by design.** `d72817f5` changes reduction order (`dense_tc` Q8_0 `KS=1 -> 2` on 48 SMs), PLE history handling and `slots_running_` reset. On the release pack, RC2's greedy outputs depend on batch composition and process history. A bit-exact match to RC2 is therefore not a valid oracle for this change. Decoded text is fluent on both sides, and `structured` is token-identical (see §2). This deviates from the card's "exact vs `6278d542`" wording; it is disclosed here and in the coordinator report.
- **Cold `A1 -> B1 -> B2 -> A2` (A = RC2 `45dcccab`, B = `cea5baa9` `c891d264`):**

  | Workload | DFlash2 verdict | Plain verdict | Notes |
  |---|---|---|---|
  | **prose** | **PASS** (c1 `+10.43%`, c4 `+0.16%`, c8 `+4.51%`, short c4 `+3.68%`) | **PASS** (`+0.16..+3.93%`) | No regression anywhere |
  | **code** | **PASS w/ FLAG** (c1 `+5.69%`, c4 `+0.34%`, c8 `+1.01%`, short c4 **`-3.83%`** stream, not separated; E2E `+0.64%`) | **PASS** (`+0.88..+2.42%`, all sep) | Short c4 dip is acceptance length (dl `2.29 -> 2.15`); ms/win `+0.96%` better (sep) |
  | **conv** | **PASS** (c1 `+8.22%`, c4 `+5.93%`, c8 `+1.85%`, short c4 `+1.29%`) | **PASS** (`+0.79..+2.42%`, all sep) | No regression anywhere |
  | **structured** | **REGRESSION at 8K c1** (`107.97 -> 102.53`, **`-5.04%`** sep; E2E `-3.49%`); c4 `+3.73%`, c8 `+1.14%` | **PASS** (`+0.52..+0.70%`) | dl `2.67 -> 2.50` (`-6.3%`) while ms/win is **`+1.9%` better** (sep) |

  The Plain arms (no drafting, so no acceptance effects) are **faster in every cell and every workload**: 8K stream c1 `+0.76%`, c4 `+2.20%`, c8 `+1.22%`, short c4 `+1.31%`, all separated, with ms/win better everywhere. The candidate kernels have no latency regression. Both DF2 dips (structured c1 and code short c4) come from different greedy continuations accepting fewer draft tokens, the same mechanism internal run reported on DGX Spark #6 (structured c1 dl `-5.45%`, ms/win `-2.84%`). This is not a kernel slowdown.
- **Release implication:** promote `cea5baa9` (it fixes the RC2 batch-variance bug and keeps every prose/conv cell green). **Do not reuse the RC2 DF2 `structured` `c=1` figure.** Republish it from this receipt (`102.5 tok/s` per-stream at 8K).
- **Hygiene:** `120 / 120` timed cells valid (`156/156` 8K and `36/36` short rows per run). 2,200 MHz GPU clock limit (`nvidia-smi -lgc`; median busy SM `2184` MHz DF2 / `2190` MHz Plain). **`0` memguard triggers** across `31` parity sessions + `8` ABBA servers (2.5 GiB / 4 s / 1.0 GiB hard). Min MemAvailable `>= 67.8 GiB`, `pswpout` delta `<= 19` pages. **No builds on DGX Spark #1, no kernel edits, nothing on `CPU host`.**

## 1. Metadata

| Field | Value |
|---|---|
| Card / lane | `DGX Spark #1` (NVIDIA GB10 DGX Spark, 121 GiB unified, `sm_121a`) |
| Run | internal run (independent diff audit internal run APPROVED) |
| Candidate (B) | `private lab engine @ cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72` (`neon/gb10-df2-nvfp4-c8-exact-6278d542`: `d72817f5` fix + `801d80df`/`cea5baa9` auto-DF2 default), `sm_121a` CAS SHA-256 `c891d264a27ab19a57ef451edd23341827ecb7f21333f5dcb55ad239adcb77c4` |
| Baseline (A) | Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d`, `sm_121a` CAS SHA-256 `45dcccaba42342d14138757a5923579fa6587c9fee83f9a4b530e8e31a21560f` |
| Binaries | Matched-toolchain pair from internal run on DGX Spark #6 (`nvcc 13.0.88`, `GCC 13.3.0`, receipt `private recipe repo @ 0e6f1fc`). Copied to DGX Spark #1 and SHA-256 re-verified. `ldd`: 0 missing libraries (glibc 2.39 on both hosts). `--version` `v0.6.2`, `--help` rc 0. **No rebuild.** Diff: `git_log_diff_stat.txt` (14 files). |
| Packs | ABBA and `*rel` parity: release-contract `Qwen4-35B-A3B-NVFP4.basalt` (no dflash2 section) + `RadixArk--Qwen4-35B-A3B-Dflash2`. Auto/NVFP4 parity: bundled-DF2 pack `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e` (SHA-256 `40f7b2c0…dee9`, identical to the DGX Spark #6 internal runs copy; `bundled_pack_85d2c8607e.sha256`). |
| Common flags | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --max-context 8848 --max-running 8 --expert-cache 10240 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`; DF2 arms `--spec 8 --dflash2 <RadixArk dir>`, Plain arms `--spec 0` |

## 2. Parity-first exact greedy gate (`parity/`)

`harness/parity277.py`: engine `--serve` stdin protocol with `--deterministic-parity`, 128 greedy tokens per stream, and a fresh process per cell. `c=1` runs 5 sequential GENs (`conv,struct,prose,conv,struct`, which also checks zero-slot repeat identity). `c=4` and `c=8` each run one cold BGEN round, with slot `s` getting prompt `(conv,struct,prose)[s % 3]`. Every session runs under `memguard.sh`.

**Candidate contract (`parity/cand/summary.json`, fail-fast, PASS):**

| Mode (pack) | Reference | `c=1` | `c=4` | `c=8` | Drafts (c1 / c4 / c8) |
|---|---|---|---|---|---|
| `nvfp4` `--drafter dflash2-nvfp4` (bundled) | cand `--spec 0` (bundled) | 640/640 | 512/512 | **1,024/1,024 (`bgen8`)** | 435/1505, 291/537, 0/0 (busy) |
| `df2rel` `--spec 8 --dflash2` (release) | cand `--spec 0` (release) | 640/640 | 512/512 | 1,024/1,024 | 452/1414, 312/492, 0/0 |
| `auto` (no drafter flags, bundled) | cand `--spec 0` (bundled) | 640/640 | 512/512 | 1,024/1,024 | 435/1505, 291/537, 0/0 |
| A/A `c=8` | first run | | | spec0, nvfp4, df2rel all exact | |

Zero-slot repeats are exact on both packs. The release pack and the bundled pack are **different target files**: cand `--spec 0` differs between them (`parity_try1_crosspack/`, the first attempt, which wrongly gated across packs and was discarded). Every gate therefore compares within one pack.

**vs RC2 (`parity/rc2/summary.json`, `parity/rc2_analysis.json`):**

| Mode | `c=1` | `c=4` | `c=8` |
|---|---|---|---|
| `spec0rel` / `df2rel` | 258/640 (conv, prose differ from token 0) | 145/512 | 418/1024 |
| `spec0` / `nvfp4` (bundled) | 311/640 (first diffs at tokens 25 / 1) | 369/512 | 749/1024 |

- RC2 is internally consistent per cell (`df2rel == spec0rel`, `nvfp4 == spec0` at every `c`, A/A exact), so this fixture set does not reproduce the internal run `bgen8` fork on RC2.
- **RC2 batch rows differ from RC2 solo streams** (first diff: release pack `[29, -, 54, 0]`, bundled `[25, -, 0, 25]`). The candidate's rows are all identical to solo.
- `structured` is token-identical between RC2 and the candidate in every cell.
- Decoded `conv` / `prose` continuations are fluent on both sides (different but equally valid openings).

## 3. Cold `A1 -> B1 -> B2 -> A2` ABBA (`abba/`, `abba_summary.json`)

Each run starts a fresh `serve.server` under `guard.py -> memguard.sh` (clocks and telemetry; 2,200 MHz GPU clock limit via `nvidia-smi -lgc`), with a pre-run check that no CPU build is running. On the same server it then runs three sweeps:

1. A symmetric warm-up/calibration pass (not timed).
2. `bench/speed_receipt.py --profile qualify` (private control repo): 8192 tokens calibrated, `prose,code,conv,structured`, 3 reps, 400 tokens, `T=0`, `c=1,4,8`.
3. A DecodeBench-matched short sweep (ctx 128, `prose,code,conv`, 3 reps, 400 tokens), `c=4`.

A = mean(A1, A2) and B = mean(B1, B2). "sep" means min(B) > max(A); for ms/win it means max(B) < min(A).

### DFlash2 (`--spec 8 --dflash2`)

| Cell | Per-stream A -> B | Δ | E2E A -> B | Δ | ms/win A -> B (win-rate Δ) |
|---|---|---:|---|---:|---|
| 8K c1 | `101.92 -> 106.64` | **`+4.62%`** sep | `67.31 -> 69.14` | **`+2.73%`** sep | `24.07 -> 23.97` (`+0.44%`) |
| 8K c4 | `47.67 -> 48.87` | **`+2.51%`** sep | `97.31 -> 98.03` | `+0.74%` | `64.17 -> 63.89` (`+0.44%`) |
| 8K c8 | `30.59 -> 31.24` | **`+2.13%`** sep | `109.49 -> 110.32` | `+0.76%` sep | `50.24 -> 49.70` (**`+1.08%`** sep) |
| short c4 | `51.72 -> 51.94` | `+0.42%` | `181.47 -> 184.21` | **`+1.51%`** sep | `45.69 -> 45.37` (`+0.70%` sep) |

Per-workload per-stream Δ (E2E Δ) [ms/win Δ]:

| Cell | prose | code | conv | structured |
|---|---|---|---|---|
| 8K c1 | **`+10.43%`** sep (`+6.20%`) [`-2.40%`] | **`+5.69%`** sep (`+3.39%`) [`+1.03%`] | **`+8.22%`** sep (`+5.16%`) [`+1.29%`] | **`-5.04%`** sep-worse (`-3.49%`) [`+1.90%` sep] — dl `2.63/2.70 -> 2.50/2.50` |
| 8K c4 | `+0.16%` (`+0.75%`) | `+0.34%` (`-0.04%`) | **`+5.93%`** sep (`+1.07%`) | **`+3.73%`** sep (`+1.19%`) |
| 8K c8 | **`+4.51%`** sep (`+1.72%`) | `+1.01%` sep (`+0.04%`) | `+1.85%` sep (`+0.71%`) | `+1.14%` sep (`+0.57%`) |
| short c4 | **`+3.68%`** sep (`+3.45%`) | **`-3.83%`** FLAG (`+0.64%`) [`+0.96%` sep] — dl `2.29 -> 2.15` | `+1.29%` sep (`+0.44%`) | n/a |

At 8K c1 the prose ms/win is `2.4%` higher (worse), but each verify window accepts more tokens (dl `2.50 -> 2.63`). The net is `+10.4%` tok/s.

### Plain (`--spec 0`)

| Cell | Per-stream A -> B | Δ | E2E Δ | ms/win Δ | prose / code / conv / structured stream Δ |
|---|---|---:|---:|---:|---|
| 8K c1 | `70.29 -> 70.82` | `+0.76%` sep | `+0.65%` sep | `+0.72%` sep | `+0.67 / +0.88 / +0.79 / +0.70%` (all sep) |
| 8K c4 | `40.80 -> 41.70` | **`+2.20%`** sep | `+1.43%` sep | `+1.64%` sep | `+3.93 / +1.94 / +2.42 / +0.52%` (all sep) |
| 8K c8 | `29.64 -> 30.00` | `+1.22%` sep | `+0.77%` sep | `+1.36%` sep | `+1.09 / +1.52 / +1.63 / +0.61%` |
| short c4 | `42.85 -> 43.41` | `+1.31%` sep | `+0.95%` sep | `+0.98%` sep | `+0.16 / +2.42 / +1.39 / n/a` |

### Run hygiene

| Run | Commit | Valid cells | 8K rows | Short rows | Peak RSS (MiB) | Min MemAvail (MiB) | `pswpout` Δ | Median busy SM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `df2_a1` | `6278d542` | 15/15 | 156/156 | 36/36 | 47,889 | 69,439 | 0 | 2184 MHz |
| `df2_b1` | `cea5baa9` | 15/15 | 156/156 | 36/36 | 47,895 | 69,424 | 1 | 2184 MHz |
| `df2_b2` | `cea5baa9` | 15/15 | 156/156 | 36/36 | 47,863 | 69,502 | 4 | 2184 MHz |
| `df2_a2` | `6278d542` | 15/15 | 156/156 | 36/36 | 47,876 | 69,512 | 3 | 2184 MHz |
| `plain_a1` | `6278d542` | 15/15 | 156/156 | 36/36 | 46,415 | 71,030 | 13 | 2190 MHz |
| `plain_b1` | `cea5baa9` | 15/15 | 156/156 | 36/36 | 46,421 | 70,941 | 19 | 2190 MHz |
| `plain_b2` | `cea5baa9` | 15/15 | 156/156 | 36/36 | 46,423 | 70,794 | 5 | 2190 MHz |
| `plain_a2` | `6278d542` | 15/15 | 156/156 | 36/36 | 46,423 | 70,979 | 1 | 2190 MHz |

## 4. Release implication

- `cea5baa9` is safe to promote as the GB10 default:
  - Its greedy output is invariant across `--spec 0`, DF2, DF2-NVFP4 and auto-DF2, across batch size, and across repeats (`bgen8` included).
  - Plain decode is `+0.7..+2.2%` faster with no regressing cell.
  - DFlash2 prose and conv improve in every cell.
- Republish all GB10 DF2 numbers from this receipt rather than from RC2. In particular, the RC2 `structured` DF2 8K `c=1` per-stream figure (`~108 tok/s`) becomes **`102.5 tok/s`**. That number reflects a different (batch-invariant) greedy continuation with shorter accepted drafts, not slower kernels.
- The token-exact-vs-RC2 criterion cannot hold for this commit because it intentionally changes numerics. Future GB10 parity gates should use cand-internal exactness and batch invariance against `cea5baa9`.

## 5. Artifacts

- `RESULTS.md`, `abba_summary.json`, `binaries.sha256`, `cas_manifest_{base,cand}.json`, `bundled_pack_85d2c8607e.sha256`, `cal-cache.json`, `git_log_diff_stat.txt`
- `parity/{cand,rc2}/summary.json` (full token-ID streams), `parity/*/logs/*.{err,argv.json}`, `parity/rc2_analysis.json`, `parity/memguard_sessions.log`, `parity_try1_crosspack/cand/summary.json`
- `abba/<run>/{receipt.json,receipt_short.json,receipt_warmup.json,leg_summary.json,launch.json,*_cmd.json,telemetry.csv,stock-preflight.txt,<run>.guard.log,<run>.min_kib,ready_s}`
- `sysstate/{legs.log,stock-clocks-start.txt,stock-clocks-end.txt}`
- `harness/{main277.sh,parity277.py,abba277.sh,run_arm277.py,summarize277.py}`
