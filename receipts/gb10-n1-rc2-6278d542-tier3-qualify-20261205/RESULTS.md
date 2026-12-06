# GB10 (`DGX Spark #1`, `sm_121a`): Tier-3 `--profile qualify` for Unified RC2 `6278d542` vs RC1 `4e74c440` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

> Scope: **decode and concurrency only.** Prefill is not benchmarked (owner directive); TTFT exists only as a side effect of the calibrated 8K prompts. GB10 concurrency is judged on per-stream decode (`median_stream_tok_s`), verify-window latency (`ms/win`) and E2E aggregate (`median_agg_tok_s`), never on the bimodal `median_agg_decode_tok_s`.

## Verdict: `PASS` / `KEEP`: Tier-3 qualify passed on GB10, ready for release `qwen4-nvfp4-gb10` promotion

- **Exact greedy parity, parity-first:** **10,496 / 10,496** token IDs bit-exact vs RC1 (`8,320 / 8,320` Plain at `c=1,4,8,16,32` + zero-slot repeat; `2,176 / 2,176` DFlash2 at `c=1,4,8`). A/A reproducibility at `c=8` is exact on both binaries in both modes. On RC2, DFlash2 output equals Plain output on all 2,176 compared tokens.
- **Plain: all 5 cells faster, with no overlap between the A runs and the B runs** (min(B) > max(A) for per-stream decode, E2E and ms/win):
  - `c=32`: per-stream **`10.45 -> 11.79 tok/s` (`+12.82%`)**, E2E **`+3.68%`**, ms/win **`+6.15%`**
  - `c=16`: per-stream **`17.88 -> 19.55 tok/s` (`+9.34%`)**, E2E **`+2.98%`**, ms/win **`+4.90%`**
  - `c=8` / `c=4` / `c=1`: per-stream **`+1.99%` / `+1.65%` / `+1.67%`**, E2E `+0.27%` / `+0.38%` / `+0.93%`
- **DFlash2:** `c=8` per-stream **`+1.63%`** and `c=4` **`+0.68%`**, both separated, with ms/win better in every cell. At `c=1` the mean per-stream rate is `-1.43%`. That cell is not separated and RC2 is not worse beyond the A1/A2 range. The whole shortfall comes from one workload in one run (`B2 prose`, see §3). RC2 has lower ms/win (`24.84 -> 24.36`, `+2.00%` win-rate) in all 6 per-workload `c=1` comparisons.
- **Hygiene:** `96 / 96` timed cells valid (`36` DF2 + `60` Plain), 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) on every run (median busy SM clock `2184 MHz`, max `2197 MHz`), `0` `memguard.sh` triggers across `32` guarded sessions (2.5 GiB soft / 4 s / 1.0 GiB hard), min MemAvailable `>= 64.8 GiB`, `pswpout <= 1` page per run.

## 1. Metadata

| Field | Value |
|---|---|
| Card / lane | `DGX Spark #1` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, 48 SMs, `sm_121a`) |
| Candidate (B) | `private lab engine @ 6278d54247f615a6103b7b917b87d6d173cfa13d` (`release/qwen4-rc2-unified`), `sm_121a` CAS SHA-256 `717907b3b6c5f14eed3bcf9179d9b8552a71f4529aaba38a4919016ee8730f54` |
| Baseline (A) | RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, `sm_121a` CAS SHA-256 `8b3b98d061d3877885a8f3a81e4912bdaa20b820762ae2cb7a8ffa37fd6b9e4a` |
| Binaries | Matched pair built on `DGX Spark #4` (internal run: CUDA 13.0.88, GCC 13.3.0, `121a-real`, `-DBASALT_MODELS=qwen4exp`). Copied to `DGX Spark #1` with SHA-256 re-verified; both hosts run Ubuntu glibc 2.39, `ldd` finds every library, and `--help` / `--version` (`v0.6.2`) run cleanly. **No rebuild and no kernel edits.** The Tier-0 `ptxas` / `cuobjdump` diff for these exact binaries is in `tier0_diff.json` (PASS, `changed_functions: []` on unchanged kernels). |
| Model & drafter | `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`, `--expert-cache 10240`, `qwen4exp-40x256.prof` |
| Common flags | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --max-context 8848 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8` |
| Modes | DFlash2: `--spec 8 --dflash2 … --max-running 8`, `c=1,4,8`. Plain: `--spec 0 --max-running 32`, `c=1,4,8,16,32` |

## 2. Parity-first exact greedy gate (`parity/`)

`harness/parity242.py`: engine `--serve` stdin protocol with `--deterministic-parity`, 128 greedy tokens per stream, a fresh process per cell and side, each session under `memguard.sh`. Every check fails fast on the first mismatching cell.

| Cell | Plain (`spec0`) RC2 vs RC1 | DFlash2 (`spec8`) RC2 vs RC1 | DF2 drafts acc/offered (RC1 -> RC2) |
|---|---|---|---|
| `c=1` (RC1 fresh per prompt; RC2 sequential `conv,struct,prose,conv,struct`) | **640 / 640 EXACT**, zero-slot repeat exact | **640 / 640 EXACT**, zero-slot repeat exact | DFlash2 actively drafting (`264/868` RC1 fresh; `456/1344` RC2 incl. repeats) |
| `c=4` simultaneous cold `BGEN` | **512 / 512 EXACT** | **512 / 512 EXACT** | `314/494 -> 314/494` (identical) |
| `c=8` simultaneous cold `BGEN` | **1,024 / 1,024 EXACT** | **1,024 / 1,024 EXACT** | `0/0` (`df2_busy_slots=8` turns drafting off by design) |
| `c=16` | **2,048 / 2,048 EXACT** | n/a (Plain only) | n/a |
| `c=32` | **4,096 / 4,096 EXACT** | n/a (Plain only) | n/a |
| A/A `c=8` rerun, fresh servers | RC1 1,024/1,024 and RC2 1,024/1,024 reproducible | RC1 and RC2 reproducible | |
| **Total** | **8,320 / 8,320 PASS** | **2,176 / 2,176 PASS** | RC2 spec8 == spec0: **2,176 / 2,176** (`parity/cross_mode.json`) |

## 3. Cold `A1 -> B1 -> B2 -> A2` ABBA, `--profile qualify` (`abba/`, `abba_summary.json`)

- **Protocol:** each run starts a fresh `serve.server` under `guard.py -> memguard.sh` (which also records clocks and telemetry; 2,200 MHz GPU clock limit via `nvidia-smi -lgc`), with no competing CPU builds (checked before every run). Prompts come from the pre-calibrated 8K cache (`cal-cache.json`). `speed_receipt.py --profile qualify`: `8192` ctx, `code,prose,structured`, `3` reps, `400` tokens, `T=0`, `--nonce-seed rc2-qualify-8k-v1`.
- A = mean(A1, A2) and B = mean(B1, B2); each run's value is the mean across the 3 workloads. "Sep" means min(B) > max(A).

| Mode | c | Per-stream `A1 / B1 / B2 / A2` (tok/s) | A -> B | Δ stream | Sep | E2E agg A -> B | Δ E2E | ms/win A -> B (win-rate Δ) |
|---|---:|---|---|---:|:---:|---|---:|---|
| DFlash2 | 1 | `106.37 / 108.31 / 101.73 / 106.71` | `106.54 -> 105.02` | `-1.43%`* | no | `68.95 -> 68.34` | `-0.89%` | `24.841 -> 24.355` (**`+2.00%`**) |
| **DFlash2** | **4** | `47.17 / 47.73 / 47.46 / 47.37` | `47.27 -> 47.59` | **`+0.68%`** | **yes** | `96.03 -> 96.44` | `+0.43%` | `65.040 -> 64.896` (`+0.22%`) |
| **DFlash2** | **8** | `29.85 / 30.41 / 30.24 / 29.83` | `29.84 -> 30.33` | **`+1.63%`** | **yes** | `107.92 -> 108.50` | `+0.54%` | `51.184 -> 50.688` (`+0.98%`) |
| **Plain** | **1** | `68.70 / 69.84 / 70.00 / 68.83` | `68.77 -> 69.92` | **`+1.67%`** | **yes** | `51.21 -> 51.69` | **`+0.93%`** (sep) | `14.547 -> 14.306` (`+1.68%`) |
| **Plain** | **4** | `39.70 / 40.51 / 40.43 / 39.93` | `39.82 -> 40.47` | **`+1.65%`** | **yes** | `88.80 -> 89.14` | **`+0.38%`** (sep) | `32.737 -> 32.317` (`+1.30%`) |
| **Plain** | **8** | `28.87 / 29.41 / 29.50 / 28.89` | `28.88 -> 29.45` | **`+1.99%`** | **yes** | `107.44 -> 107.73` | **`+0.27%`** (sep) | `52.046 -> 51.575` (`+0.91%`) |
| **Plain** | **16** | `17.89 / 19.56 / 19.55 / 17.88` | `17.88 -> 19.55` | **`+9.34%`** | **yes** | `118.09 -> 121.61` | **`+2.98%`** (sep) | `93.134 -> 88.782` (**`+4.90%`**) |
| **Plain** | **32** | `10.44 / 11.78 / 11.80 / 10.46` | `10.45 -> 11.79` | **`+12.82%`** | **yes** | `125.64 -> 130.26` | **`+3.68%`** (sep) | `172.610 -> 162.609` (**`+6.15%`**) |

\***DFlash2 `c=1` breakdown by workload and run** (per-stream tok/s, mean draft length `dl`, acceptance, ms/win):

| Run | code | prose | structured |
|---|---|---|---|
| A1 (RC1) | `98.11`, dl `2.467`, `36.3%`, `24.55` | `115.43`, dl `2.767`, `42.7%`, `24.95` | `105.56`, dl `2.700`, `40.7%`, `25.10` |
| B1 (RC2) | **`100.09`**, dl `2.467`, `36.3%`, **`24.13`** | **`117.62`**, dl `2.767`, `42.7%`, **`24.51`** | **`107.21`**, dl `2.700`, `40.7%`, **`24.59`** |
| B2 (RC2) | **`99.56`**, dl `2.467`, `36.3%`, **`24.14`** | `98.52`, **dl `2.500`, `38.3%`**, **`24.10`** | **`107.11`**, dl `2.700`, `40.7%`, **`24.66`** |
| A2 (RC1) | `98.39`, dl `2.467`, `36.3%`, `24.49` | `116.01`, dl `2.767`, `42.7%`, `24.91` | `105.72`, dl `2.700`, `40.7%`, `25.05` |

When acceptance matches, RC2 is faster in **5 of 5** workload cells (`+1.3%..+1.9%`). The only loss is `B2 prose`, where the HTTP run drew a shorter accepted-draft trajectory (`dl 2.50` vs `2.77`, acceptance `38.3%` vs `42.7%`). The verify-window latency in that same cell is still the lowest of all runs (`24.10 ms/win`). Exact c=1 DFlash2 token parity (§2) rules out a correctness change, so this is variance in draft acceptance, not a kernel regression. Internal run on DGX Spark #4 saw the same pattern at DF2 `c=4`.

### Run telemetry and memory hygiene

| Run | Commit | Valid cells | Timed rows | Peak RSS (MiB) | Min MemAvail (MiB) | `pswpout` Δ |
|---|---|---:|---:|---:|---:|---:|
| `df2_a1` | `4e74c440` | 9/9 | 117/117 | 47,818.8 | 69,521.7 | 0 |
| `df2_b1` | `6278d542` | 9/9 | 117/117 | 47,829.7 | 69,425.5 | 0 |
| `df2_b2` | `6278d542` | 9/9 | 117/117 | 47,825.9 | 69,460.9 | 1 |
| `df2_a2` | `4e74c440` | 9/9 | 117/117 | 47,779.9 | 69,435.5 | 0 |
| `plain_a1` | `4e74c440` | 15/15 | 549/549 | 50,569.5 | 66,579.5 | 1 |
| `plain_b1` | `6278d542` | 15/15 | 549/549 | 50,530.5 | 66,652.9 | 0 |
| `plain_b2` | `6278d542` | 15/15 | 549/549 | 50,530.5 | 66,678.8 | 0 |
| `plain_a2` | `4e74c440` | 15/15 | 549/549 | 50,586.6 | 66,436.1 | 0 |

- Clocks (2,200 MHz GPU clock limit, `nvidia-smi -lgc`): `sysstate/clock_summary.json`. Every run has a median busy SM clock of `2184 MHz`.
- Note: the `pdl_counts` field in `leg_summary.json` is unreliable on DGX Spark #1. The engine log copied into each run is a shared cumulative log, so the PDL counts cannot be attributed to a single run and this receipt makes no PDL claim (internal run on DGX Spark #4 measured PDL2 `129 -> 168`).

### Run integrity note

At 06:05:07 CET another worker's internal run build (`d3ddafb4`, `-j 8`) started on DGX Spark #1 by mistake; it was meant for `DGX Spark #6`. The pre-run build check in `abba242.sh` stopped the job before `plain_b1` (exit 3). `plain_a1`'s receipt had been written at 06:05:04, before the build started. The coordinator killed the build; `DGX Spark #1` was confirmed free of compilers and foreign GPU apps, and the resume-safe driver ran `plain_b1`, `plain_b2` and `plain_a2` from 06:07 to 07:42 (job `rc2-6278d542-qualify-r2`). No timed cell overlapped the build.

## 4. Artifacts

- `RESULTS.md`, `abba_summary.json`, `binaries.sha256`, `cas_stage.json`, `tier0_diff.json`, `git_log.txt`, `diff_stat.txt`, `cal-cache.json`
- `parity/{spec0,spec8}/summary.json` (full token-ID streams), `parity/cross_mode.json`, `parity/draft_acceptance_per_session.txt`, `parity/memguard_sessions.log`
- `abba/<run>/{receipt.json,leg_summary.json,launch.json,bench_cmd.json,telemetry.csv,stock-preflight.txt,<run>.guard.log,<run>.min_kib}`
- `sysstate/{legs.log,clock_summary.json,stock-clocks-*.txt}`
- `harness/{main242.sh,parity242.py,abba242.sh,run_arm242.py,summarize242.py,detail242.py}`
