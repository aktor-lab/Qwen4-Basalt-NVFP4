# GB10 (`DGX Spark #1`, `sm_121a`): Tier-3 `--profile qualify` for the default `sm_121` DFlash2 batch-window cap `736b4dec` vs Unified RC2 `6278d542` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

> Scope: **decode and concurrency only.** Prefill is not benchmarked (owner directive). GB10 concurrency is judged on per-stream decode (`median_stream_tok_s`), verify-window latency (`ms/win`) and E2E aggregate (`median_agg_tok_s`), never on the bimodal `median_agg_decode_tok_s`. Following the internal run owner directive, the decision uses the unweighted mean of the free-form workloads `prose` and `code` with a 1% regression guard on each; `structured` is informational. `conv` is not part of the `qualify` workload set.

## Verdict: `PASS` / `KEEP` (Tier-3 exact, no regression, all c=4 gains separated). The `>= +5%` c=4 breakthrough is **not** confirmed under the Tier-3 flag contract.

- **Parity-first exact greedy gate: 6,016 / 6,016 token IDs bit-exact.**
  - Candidate default vs `6278d542 + --exp df2_c4_cap=16` (DFlash2, `c=1,4,8`): **2,176 / 2,176**, with A/A `c=4` exact on both binaries.
  - Candidate default vs `6278d542` default (DFlash2, `c=1,8`): **1,664 / 1,664**. An extra informational `c=4` cell is also exact (512 / 512).
  - Plain `--spec 0` (`c=1,4,8`): **2,176 / 2,176**, with A/A `c=8` exact on both binaries.
  - Candidate DFlash2 output equals Plain output on **2,176 / 2,176** tokens.
  - At `c=4`, the candidate default drafts exactly like the parent with the flag (`313/490` vs `313/490`), while the parent default drafts `314/494`. So the cap is active by default and is equivalent to `df2_c4_cap=16`.
- **Cold `A1 -> B1 -> B2 -> A2` DFlash2 (A = RC2 `6278d542`, B = `736b4dec`):**

  | Cell | Per-stream A -> B | E2E agg A -> B | ms/win (win-rate Δ) | Free-form gate (prose+code, per-stream / E2E) |
  |---|---|---|---|---|
  | **Short `c=4`** (DecodeBench-matched) | `50.77 -> 51.94` **`+2.31%`** (sep) | `175.66 -> 179.01` **`+1.91%`** (sep) | `46.01 -> 45.17` **`+1.85%`** (sep) | **`+2.31%` / `+1.91%`**, both sep; prose `+3.66%`, code `+1.01%` |
  | **8K `c=4`** | `48.05 -> 48.19` `+0.28%` (overlap) | `96.95 -> 97.50` **`+0.57%`** (sep) | `64.30 -> 63.45` **`+1.34%`** (sep) | **`+1.16%` / `+0.69%`**, both sep; prose `+2.08%`, code `+0.28%` (structured `-1.44%`, informational) |
  | 8K `c=8` | `30.34 -> 30.45` `+0.37%` (sep) | `109.13 -> 109.28` `+0.14%` (sep) | `+0.13%` (sep) | `+0.46%` (sep) / `+0.10%` |
  | 8K `c=1` | `108.36 -> 108.62` `+0.24%` (overlap) | `69.95 -> 70.04` `+0.12%` (sep) | `+0.46%` (sep) | `+0.41%` (sep) / `+0.16%` (sep) |

  No cell is worse, and the prose/code 1% guard holds in every cell.
- **Comparison with DGX Spark #2 internal run (`+5.46%` short `c=4` E2E, `+6.99%` 8K `c=4` stream):** DGX Spark #1 reproduces the direction but not the size: `+1.91%` short `c=4` E2E and `+0.28%` (free-form `+1.16%`) 8K `c=4` stream. In absolute terms, the DGX Spark #1 candidate is faster than the DGX Spark #2 candidate (short `c=4` E2E `179.0` vs `170.0` tok/s). The smaller relative gain comes from a much stronger RC2 baseline under this contract (`175.7` vs `161.2` tok/s). Internal run served with `--max-running 32` and the default `df2_busy_slots`. The Tier-3 contract serves with `--max-running 8` and `df2_busy_slots=8`. **Hypothesis (not measured here):** the uncapped RC2 DFlash2 window grows with `batch_rows()` (driven by `--max-running`), so the cap recovers most where the server is provisioned for 32 slots. Under the `--max-running 8` release contract RC2 already wastes little at `c=4`. Measuring a DGX Spark #1 `--max-running 32` ABBA would settle this.
- **Hygiene:** `44 / 44` timed cells valid (`117/117` 8K and `24/24` short rows per run), 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) on every run (median busy SM clock `2184 MHz`, max `2197 MHz`), `0` `memguard.sh` triggers across `32` guarded sessions (28 parity + 4 ABBA; 2.5 GiB soft / 4 s / 1.0 GiB hard), min MemAvailable `>= 67.6 GiB` and `pswpout` delta `0` on every ABBA run. No builds ran on DGX Spark #1 and no kernels were edited.

## 1. Metadata

| Field | Value |
|---|---|
| Card / lane | `DGX Spark #1` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, `sm_121a`) |
| Candidate (B) | `private lab engine @ 736b4dec48bc79e4ab8f7af3b73dd498aadd1dc1` (`neon/sm121-df2-window-cap-default-on-6278d542`), `sm_121a` CAS SHA-256 `1e374e56b41fe22447b1186e895cd9f11b8b1c803ddd35579385e32cacb91bf8` |
| Baseline (A) | Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d`, `sm_121a` CAS SHA-256 `f9ed871f93ab4a319907612132646487811bea4bf60b4ba9667e36bd7beb8368` |
| Binaries | Matched pair pre-built on `DGX Spark #2` (internal run: CUDA 13.0.88, GCC 13.3.0, `121a-real`, `-DBASALT_MODELS=qwen4exp`, toolchain check `match`). Copied DGX Spark #2 -> DGX Spark #1 and SHA-256 re-verified. On both, `--help` exits 0, `--version` prints `v0.6.2`, and `ldd` reports no missing libraries. **No rebuild and no kernel edits.** The diff is host-only (6 files: `qfn_round_rows.hpp`, `qfn_session.cpp`, `qfn_engine.hpp`, `qfn_serve.cpp`, `CMakeLists.txt` and a CPU test; see `git_log_diff_stat.txt`). |
| Model & drafter | `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`, `--expert-cache 10240`, `qwen4exp-40x256.prof` |
| Common flags (both arms, identical) | `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --max-context 8848 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --spec 8 --dflash2 … --max-running 8 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8` (no `df2_c4_cap` on either ABBA arm) |

## 2. Parity-first exact greedy gate (`parity/`)

`harness/parity265.py`: engine `--serve` stdin protocol with `--deterministic-parity`, 128 greedy tokens per stream, a fresh process per cell and side, and every session under `memguard.sh`. Each suite fails fast on the first mismatching gated cell. At `c=1` the parent runs a fresh process per prompt and the candidate runs `conv,struct,prose,conv,struct` sequentially, which also checks that the zero-slot repeat is identical.

| Suite | Reference (A) | `c=1` | `c=4` | `c=8` | A/A | Total |
|---|---|---|---|---|---|---|
| `cap16` (DFlash2) | `6278d542 + df2_c4_cap=16` | **640/640**, repeat exact | **512/512** (drafts `313/490` both) | **1,024/1,024** | `c=4` both exact | **2,176/2,176 PASS** |
| `def8` (DFlash2) | `6278d542` default | **640/640**, repeat exact | info: 512/512 exact (drafts `314/494` -> `313/490`) | **1,024/1,024** | n/a | **1,664/1,664 PASS** |
| `spec0` (Plain) | `6278d542` | **640/640**, repeat exact | **512/512** | **1,024/1,024** | `c=8` both exact | **2,176/2,176 PASS** |
| Cross-mode | candidate spec8 vs spec0 | | | | | **2,176/2,176** (`parity/cross_mode.json`) |

At `c=8`, `df2_busy_slots=8` turns drafting off by design, so drafts are `0/0`. The `drafts` field in `summary.json` reads `0/0` everywhere because the parser regex does not match this log format. Use `parity/draft_acceptance_per_session.txt`, recounted from the `.err` logs.

## 3. Cold `A1 -> B1 -> B2 -> A2` ABBA (`abba/`, `abba_summary.json`)

- **Protocol:** each run starts a fresh `serve.server` under `guard.py -> memguard.sh`, which also records clocks and telemetry (2,200 MHz GPU clock limit via `nvidia-smi -lgc`). Before every run, the driver checks that no CPU build is running. Each server runs two sweeps:
  1. `speed_receipt.py --profile qualify`: `8192` ctx calibrated (`cal-cache.json`, same nonce as internal run, `rc2-qualify-8k-v1`), `code,prose,structured`, `3` reps, `400` tokens, `T=0`, `c=1,4,8`.
  2. DecodeBench-matched short: `--contexts 128 --no-calibrate-prompts --no-verify-prompt-tokens`, `code,prose`, `3` reps, `400` tokens, `T=0`, `c=4`.
- A = mean(A1, A2) and B = mean(B1, B2). "Sep" means min(B) > max(A), or the reverse for ms/win.

| Cell | Per-stream `A1 / B1 / B2 / A2` | Δ stream | Sep | E2E agg `A1 / B1 / B2 / A2` | Δ E2E | Sep | ms/win A -> B (win-rate Δ) |
|---|---|---:|:---:|---|---:|:---:|---|
| 8K `c=1` | `108.64 / 108.66 / 108.58 / 108.08` | `+0.24%` | no | `69.99 / 70.01 / 70.07 / 69.92` | `+0.12%` | yes | `24.424 -> 24.312` (`+0.46%`, sep) |
| **8K `c=4`** | `48.14 / 48.25 / 48.13 / 47.97` | `+0.28%` | no | `96.84 / 97.47 / 97.54 / 97.05` | **`+0.57%`** | **yes** | `64.304 -> 63.452` (**`+1.34%`**, sep) |
| 8K `c=8` | `30.34 / 30.44 / 30.46 / 30.34` | `+0.37%` | yes | `109.05 / 109.33 / 109.24 / 109.22` | `+0.14%` | yes | `50.472 -> 50.405` (`+0.13%`, sep) |
| **Short `c=4`** | `50.73 / 51.99 / 51.88 / 50.80` | **`+2.31%`** | **yes** | `175.19 / 179.43 / 178.59 / 176.13` | **`+1.91%`** | **yes** | `46.008 -> 45.171` (**`+1.85%`**, sep) |

**Per-workload breakdown at `c=4`** (per-stream / E2E Δ, A -> B):

| Cell | code | prose | structured (info) |
|---|---|---|---|
| 8K `c=4` | `+0.28%` / `+0.87%` | **`+2.08%` / `+0.50%`** | `-1.44%` / `+0.35%` |
| Short `c=4` | `+1.01%` / `+1.31%` | **`+3.66%` / `+2.51%`** | n/a |

`structured` 8K `c=4` per-stream (`49.17 / 48.27 / 48.01 / 48.52`) is the only negative per-workload delta. Its E2E is `+0.35%` and its ms/win is better in both B runs (`66.58 / 64.99 / 65.23 / 65.82`), so the per-stream dip comes from slightly lower accepted-draft length (dl `2.42/2.38/2.37/2.38`), not slower windows. Under the internal run directive, structured is informational.

### Run telemetry and memory hygiene

| Run | Commit | Valid cells | 8K rows | Short rows | Peak RSS (MiB) | Min MemAvail (MiB) | `pswpout` Δ | Median busy SM clock |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `df2_a1` | `6278d542` | 11/11 | 117/117 | 24/24 | 47,852.3 | 69,422.7 | 0 | 2184 MHz |
| `df2_b1` | `736b4dec` | 11/11 | 117/117 | 24/24 | 47,740.1 | 69,516.7 | 0 | 2184 MHz |
| `df2_b2` | `736b4dec` | 11/11 | 117/117 | 24/24 | 47,744.6 | 69,474.4 | 0 | 2184 MHz |
| `df2_a2` | `6278d542` | 11/11 | 117/117 | 24/24 | 47,819.5 | 69,233.4 | 0 | 2184 MHz |

The A arms reproduce the earlier run's RC2 B arms (same binary family, nonce and calibrated prompts): 8K DFlash2 `c=4` per-stream `48.05` vs `47.59`, and `c=8` `30.34` vs `30.33`.

## 4. Release implication

- `736b4dec` is a safe default for `qwen4-nvfp4-gb10`: bit-exact, host-only, no regressions, and small separated gains at `c=4` (short E2E `+1.91%`, 8K ms/win `+1.34%`).
- **Do not claim the `>= +5%` breakthrough for the GB10 release contract** (`--max-running 8`, `df2_busy_slots=8`). Tier-3 measured `+1.91%` short `c=4` E2E and `+0.57%` 8K `c=4` E2E. The `+5.46%` figure is a DGX Spark #2 Tier-2 result under `--max-running 32` and the default `df2_busy_slots`.

## 5. Artifacts

- `RESULTS.md`, `abba_summary.json`, `binaries.sha256`, `cal-cache.json`, `cas_manifest_cand.json`, `git_log_diff_stat.txt`
- `parity/{cap16,def8,spec0}/summary.json` (full token-ID streams), `parity/*/logs/*.{err,argv.json}`, `parity/cross_mode.json`, `parity/draft_acceptance_per_session.txt`, `parity/memguard_sessions.log`
- `abba/<run>/{receipt.json,receipt_short.json,leg_summary.json,launch.json,bench_cmd.json,bench_short_cmd.json,telemetry.csv,stock-preflight.txt,<run>.guard.log,<run>.min_kib}`
- `sysstate/{legs.log,clock_summary.json,stock-clocks-*.txt}`
- `harness/{main265.sh,parity265.py,abba265.sh,run_arm265.py,summarize265.py}`
