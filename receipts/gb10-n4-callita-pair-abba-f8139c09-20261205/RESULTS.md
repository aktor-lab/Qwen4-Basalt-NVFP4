# GB10 (`DGX Spark #4`, `sm_121a`, 121 GiB Unified): Internal run — Cold 8K ABBA of Promoted CallitaCrushes MIT Pair (`q80p_center_seed=1,batch_vhead_screen=1`) on `f8139c09`

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Upstream credit:** [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88301bb80d5647bf70ea5fef34e450391a`).

> Scope note: **Decode and concurrency only** — prefill is excluded per owner directive. GB10 concurrency is judged on per-stream decode (`median_stream_tok_s`), verify-window latency (`ms/win` / win-rate), and E2E aggregate (`median_agg_tok_s`), never bimodal `median_agg_decode_tok_s`. Rejected `fp4_head_evict=1` is **NOT** enabled.

## Verdict: `KEEP` — Clean Lossless DFlash2 Win Across `c=1, 4, 8`, Ready to Stack onto GB10 RC3

- **Clean, lossless, separated `ms/win` wins on 3/3 DFlash2 cells (`c=1, 4, 8`) on the identical `sm_121a` `f8139c09` binary (`da892c50...`), with zero Plain regression and 100% bit-exact greedy parity:**
  - **DFlash2 `c=8`:** per-stream decode **`30.62 -> 32.03 tok/s` (`+4.58%` vs mean A, `+4.31%` vs best A, A-spread `0.52%`, `sep=True`)**; E2E agg **`70.42 -> 71.14 tok/s` (`+1.01%`, `sep=True`)**; **`ms/win` `67.885 -> 66.655 ms/win` (`-1.230 ms/win`, `-1.81%` / `+1.84%` win-rate, `sep=True`)**.
  - **DFlash2 `c=4`:** per-stream decode **`48.42 -> 52.24 tok/s` (`+7.91%` vs mean A, `+5.50%` vs best A, A-spread `4.55%`, `sep=True`)**; engine tok/s **`+2.88%` (`sep=True`)**; E2E agg **`67.12 -> 67.80 tok/s` (`+1.01%`, `sep=True`)**; **`ms/win` `61.058 -> 59.795 ms/win` (`-1.263 ms/win`, `-2.07%` / `+2.11%` win-rate, `sep=True`)**.
  - **DFlash2 `c=1`:** acceptance-independent **`ms/win` `26.026 -> 25.300 ms/win` (`-0.726 ms/win`, `-2.79%` / `+2.87%` win-rate, `sep=True`)**. Raw per-stream mean (`126.88 -> 126.72 tok/s`, `-0.13%`) was masked by `A2 structured` drawing non-deterministic `dl=4.0 / acc=53.0%` vs `dl=3.6 / acc=48.5%` on `A1, B1, B2`; at matched `dl=2.8` (`code`), per-stream decode wins **`112.90 -> 115.36 tok/s` (`+2.18%`, `sep=True`)**, and at matched `dl=3.6` (`structured` vs `A1`), **`134.72 -> 138.07 tok/s` (`+2.49%`)**.
  - **Plain `--spec 0` (`c=1, 4, 8`):** completely neutral across all cells (`c=1` `+0.43%`, `c=4` `-0.47%`, `c=8` `-0.13%` stream; `ms/win` `-0.47% / +0.50% / -0.07%`; E2E `+0.53% / -0.09% / +0.13%`).
- **Breakthrough (`>= +5%`) & GB10 RC3 Stacking Assessment:**
  - Strictly on HTTP per-stream decode, DF2 `c=4` clears `>= +5%` (`+7.91%` vs mean A, `+5.50%` vs best A, `sep=True`) and DF2 `c=8` reaches `+4.58%` (`0.52%` A-spread, `sep=True`). On the acceptance- and cadence-independent kernel-level **`ms/win` / win-rate** metric, the true hardware speedup is **`+1.84%` to `+2.87%` win-rate (`-0.73` to `-1.26 ms/win`)** across `c=1, 4, 8` (`+2.52%..+2.95%` engine tok/s).
  - Thus this pair is a **solid, orthogonal, lossless `KEEP` win** (not an isolated `>= +5%` kernel-level breakthrough on `ms/win` alone) that is **immediately ready to stack onto GB10 RC3 (`5ca68ce9`)**: its 2 touched paths (`q80_vhead.cu` center seed + `batch_execution.cpp` `run_slot_segs` `set_head_keep`) have zero conflict with RC2/RC3 (`4cec02b5` wide M>=16 head, `62efa29d` decode fusions, `4c32380d` NVFP4 DF2 2-bit screen, `87f04e88` QSA fixes), zero VRAM overhead, and zero spills.

## 1. Metadata & Pinned Artifacts

| Field | Value |
|---|---|
| Card / Lane | `DGX Spark #4` (NVIDIA GB10 DGX Spark, 121 GiB unified LPDDR5x, 48 SMs, 273 GB/s, `sm_121a`) |
| Candidate Branch & SHA | `private lab engine` `neon/callita-5090-flags-on-4e74c440` @ `f8139c0964d6ce33706b8f04aff020a3db16ae9d` (parent `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`) |
| Identical A/B Binary (`sm_121a`) | CAS SHA-256 `da892c503a3b8bce41ac151e1ef56b7f929d0b5c318c5a46a383554dfdbddc2c` (built on `DGX Spark #4` Grace cores 12–19 via `tools/basalt_build.sh`, CUDA 13.0.88, GCC 13.3.0, Ninja, `121a-real`, `-DBASALT_MODELS=qwen4exp`, `-Xptxas=-v`) |
| Parent Reference Binary (`4e74c440`) | SHA-256 `8b3b98d061d3877885a8f3a81e4912bdaa20b820762ae2cb7a8ffa37fd6b9e4a` (used for Tier-0 `cuobjdump`/`ptxas` diff & `c=8` neutral-path parity) |
| Baseline `--exp` (`A`) | `a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40,df2_busy_window=1,df2_c4_cap=8,df2_busy_slots=8` |
| Promoted Pair `--exp` (`B`) | `a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40,df2_busy_window=1,df2_c4_cap=8,df2_busy_slots=8,q80p_center_seed=1,batch_vhead_screen=1` |
| Flags Explicitly Kept OFF | `fp4_head_evict=0` (rejected on RTX 5090 internal run), `df2_reorder_sel=0`, `df2_graph_upload=0` |
| Model & Drafter | `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`, `--expert-cache 10240`, `qwen4exp-40x256.prof` |

## 2. Independent Diff Audit Gate & Tier-0 `sm_121a` Resource Audit (`tier0_diff.json`)

- **CUDA/C++ Diff Audit (`4e74c440..f8139c09`, 4 files, `+139 / -22`):**
  - `q80p_center_seed=1` (`src/models/qwen4exp/kernels/q80_vhead.cu`): adds `unsigned long long best[8]` to `VScratch` (dynamically sized via `q80p_vhead_scratch_bytes()`), tracks per-warp/per-block max finite center score `cs` via IEEE-754 order-preserving `f32_to_ordered(cs)` packed with `row_id` into `atomicMax(&vs->best[tid], key)`, evaluates one exact `row_dot_one<B>` on the winning center row in the last block, and raises `vs->thr[c] = fmaxf(vs->thr[c], cl - eps)` (`eps = max(1e-4, |cl|*1e-5)`). Mathematically lossless for `keep == 1` (true greedy argmax always has exact logit `>= cl > vs->thr[c]`).
  - `batch_vhead_screen=1` (`src/models/qwen4exp/decode/verify/batch_execution.cpp`): in `Verifier::run_slot_segs()`, replaces unconditional `set_head_keep(0)` with exact `batch_keep` (`k = 1` when all `R <= 8` slots are greedy with no `logit_bias` or penalties; falls back to `0` otherwise). Requires `q80p_2048=1` on `n_in=2048` Qwen4-35B-A3B and must be paired with `q80p_center_seed=1` (batched columns have `seed_tok == nullptr`).
- **Exhaustive `cuobjdump --dump-resource-usage` + `ptxas -v` Diff vs `4e74c440`: PASS (`0` regressions)**
  - `cuobjdump`: `4,001 -> 4,017` functions (`+16` `q80p_screen_kernel<B={64,80}, NC=1..8, CENTER_SEED=true>` specializations), `3,982 / 3,982` unchanged kernels bit-identical (`0` changed), max static SMEM **`49,152 B <= 101,376 B`** (99 KiB ceiling), total stack `20,432 -> 20,408 B` (`-24 B`), total local `0 B`.
  - `ptxas -v`: `4,047 -> 4,063` functions, max SMEM `48,128 B`, total spill stores `36,924 -> 36,908 B` (`-16 B`), total spill loads `82,568 -> 82,552 B` (`-16 B`), total stack `20,472 -> 20,448 B` (`-24 B`), **`0` new or increased spills/stack**.

| Touched `sm_121a` Kernel (`CENTER_SEED=true`) | Regs | Static SMEM | Stack | Spill Stores / Loads |
|---|---:|---:|---:|---:|
| `q80p_screen_kernel<64, 1..4, true>` (`n_in=2048`) | `78–104` | `3,184–12,704 B` | `0 B` | `0 / 0` |
| `q80p_screen_kernel<64, 5..7, true>` (`n_in=2048`) | `108–112` | `15,872–22,208 B` | `0 B` | `0 / 0` |
| `q80p_screen_kernel<64, 8, true>` (`n_in=2048`) | `113` | `25,392 B` (2 blk/SM) | `0 B` | `0 / 0` |
| `q80p_screen_kernel<80, 1..8, true>` (`n_in=2560`) | `93–134` | `3,952–31,536 B` | `0 B` | `0 / 0` |
| `fp4_dense::kernel<BT, ...>` (unused, `fp4_head_evict=0`) | `168` | `0 B` (`<=99 KiB` dyn) | `0 B` | `0 / 0` |

## 3. Exact Greedy Parity Gate (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All 22 parity sessions ran cold under `memguard.sh` (`2.5 GiB` soft / `4 s` hold / `1.0 GiB` hard, `0` kills) with `--deterministic-parity --kv int8 --ple-io mapped --prompt-cache 0 --max-context 8848 --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0`:

| Comparison (`128` greedy tok/stream) | Cell | Streams | `spec_0` Matched | `spec_8` (DF2) Matched | Result |
|---|---|---:|---|---|---|
| Promoted Pair (`B`) vs Baseline (`A`) on `f8139c09` | `c=1` (`conv, struct, prose`, fresh/prompt) | 3 | **384 / 384** | **384 / 384** | **BIT-EXACT** |
| Promoted Pair (`B`) vs Baseline (`A`) on `f8139c09` | `c=4` simultaneous `BGEN` | 4 | **512 / 512** | **512 / 512** | **BIT-EXACT** |
| Promoted Pair (`B`) vs Baseline (`A`) on `f8139c09` | `c=8` simultaneous `BGEN` | 8 | **1,024 / 1,024** | **1,024 / 1,024** | **BIT-EXACT** |
| **`fast_gate` Exact Total (Pair vs Baseline)** | **`c=1, 4, 8`** | **15** | **1,920 / 1,920** | **1,920 / 1,920** | **100% PASS (`3,840 / 3,840`)** |
| Neutral Cross-Check: `f8139c09` (`A`) vs `4e74c440` | `c=8` simultaneous `BGEN` | 8 | **1,024 / 1,024** | **1,024 / 1,024** | **BIT-EXACT (`2,048 / 2,048`)** |

- `q80p_2048=1` confirmed active (`q80p_ignored: false`) on every `spec_8` (DFlash2) session.

## 4. Cold 8K Calibrated Decode & Concurrency ABBA (`speed_receipt.py --profile iterate`, Prefill Excluded)

- **Protocol:** Cold bracketed `A1 -> B1 -> B2 -> A2` on the identical `sm_121a` `f8139c09` binary (`da892c50...`), fresh `serve.server` process per arm under `memguard.sh`, zero competing CPU builds, pre-seeded calibrated 8K prompts (`cal-cache.json`), `--workloads code,structured`, `2` reps, `200` output tokens, `--temperature 0.0`, `--nonce-seed callita-8k-v1`.
- **Flags:** `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-context 8848 --max-running 8 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic`.

| Mode | c | Per-Stream Decode `A1 / B1 / B2 / A2` (`tok/s`) | Base -> Pair (`tok/s`) | Δ Stream (vs best A) | A-Spr | Sep | E2E Agg Base -> Pair (`tok/s`, Δ) | `ms/win` Base -> Pair (Win-Rate Δ, Sep) |
|---|---:|---|---|---:|---:|:---:|---|---|
| **DFlash2** | **1** | `123.84 / 126.87 / 126.56 / 129.92`* | `126.88 -> 126.72` | `-0.13%`* (`-2.47%`) | `4.79%` | no* | `54.79 -> 54.52` (`-0.49%`) | **`26.026 -> 25.300` (`+2.87%`, yes)** |
| **DFlash2** | **4** | `47.31 / 51.37 / 53.12 / 49.52` | `48.42 -> 52.24` | **`+7.91%`** (`+5.50%`) | `4.55%` | **yes** | **`67.12 -> 67.80` (`+1.01%`, yes)** | **`61.058 -> 59.795` (`+2.11%`, yes)** |
| **DFlash2** | **8** | `30.55 / 32.10 / 31.95 / 30.70` | `30.62 -> 32.03` | **`+4.58%`** (`+4.31%`) | `0.52%` | **yes** | **`70.42 -> 71.14` (`+1.01%`, yes)** | **`67.885 -> 66.655` (`+1.84%`, yes)** |
| Plain | 1 | `68.74 / 68.69 / 68.52 / 67.88` | `68.31 -> 68.61` | `+0.43%` (`-0.20%`) | `1.26%` | no | `40.08 -> 40.30` (`+0.53%`) | `14.646 -> 14.577` (`+0.47%`, no) |
| Plain | 4 | `38.98 / 38.65 / 36.99 / 37.02` | `38.00 -> 37.82` | `-0.47%` (`-2.99%`) | `5.18%` | no | `60.64 -> 60.59` (`-0.09%`) | `40.531 -> 40.733` (`-0.50%`, no) |
| Plain | 8 | `29.27 / 29.04 / 28.93 / 28.77` | `29.02 -> 28.98` | `-0.13%` (`-0.97%`) | `1.71%` | no | `69.55 -> 69.64` (`+0.13%`) | `69.557 -> 69.512` (`+0.07%`, no) |

*\*Note on DF2 `c=1`:* `A2 structured` drew non-deterministic `dl=4.0 / acc=53.0%` vs `dl=3.6 / acc=48.5%` on `A1, B1, B2`, inflating `A2` stream tok/s to `147.02` while its actual window latency was slower (`27.304 ms/win` vs `B1/B2 26.168/26.111 ms/win`). On `code` (identical `dl=2.8 / acc=41.5%` across all 4 arms), per-stream decode wins **`112.90 -> 115.36 tok/s` (`+2.18%`, `sep=True`)** and `ms/win` drops **`24.995 -> 24.462 ms/win` (`-2.13%`, `sep=True`)**.

### Mechanistic Roofline Physics on GB10 (`273 GB/s` LPDDR5x)

- On GB10, the `Q8_0` LM head is `540.3 MB` (`2048 × 248,320`), costing `~2.0 ms` of DRAM reads per full exact pass at `273 GB/s`.
- At `c=1` DF2, `q80p_center_seed=1` eliminates unseeded exact-pass reads on column `T-1` and rejected draft columns, saving **`0.73 ms/win` (`-2.79%`)**.
- At `c=4` (`df2_c4_cap=8`) and `c=8` (`df2_busy_slots=8`), batched rows flow through `Verifier::run_slot_segs()` with `seed_tok == nullptr`. Enabling the pair (`batch_vhead_screen=1` + `q80p_center_seed=1`) runs the 4-bit top-plane screen (~270 MB ≈ 1.0 ms) + 1 exact center-row dot product to tighten `vs->thr[c]` and skip >99% of exact rows, saving **`1.26 ms/win` at `c=4`** and **`1.23 ms/win` at `c=8`** — matching the `~1.0–1.25 ms` DRAM bandwidth roofline directly.
- Plain `--spec 0` is neutral because `run_slots()` still calls `set_head_keep(0)` and `--spec 0` without `--drafter none` keeps the embedded MTP head (`--exp q80p_2048=1 ignored`).

### Arm Telemetry & Memory Hygiene (`abba_summary.json`)

| Arm | Side | Valid Cells | Ready (s) | Peak RSS (MiB) | Min MemAvail (MiB) | `pswpout` Δ | `BWAIT` |
|---|---|---:|---:|---:|---:|---:|---:|
| `df2_a1` | `base` | 6 / 6 | 0.519 | 29,038.8 | 67,175.7 | 0 | 0 |
| `df2_b1` | `pair` | 6 / 6 | 0.515 | 35,469.2 | 67,202.8 | 0 | 0 |
| `df2_b2` | `pair` | 6 / 6 | 0.515 | 33,990.8 | 67,137.9 | 0 | 0 |
| `df2_a2` | `base` | 6 / 6 | 0.515 | 34,452.6 | 67,281.1 | 0 | 0 |
| `plain_a1` | `base` | 6 / 6 | 0.519 | 33,168.6 | 68,305.7 | 0 | 0 |
| `plain_b1` | `pair` | 6 / 6 | 0.516 | 35,733.1 | 68,509.7 | 0 | 0 |
| `plain_b2` | `pair` | 6 / 6 | 0.516 | 35,404.6 | 68,322.2 | 0 | 0 |
| `plain_a2` | `base` | 6 / 6 | 0.516 | 34,450.8 | 68,474.6 | 0 | 0 |

- `0` `memguard.sh` kills across all `30` guarded runs (`22` parity + `8` ABBA).

## 5. Files in Receipt

- `RESULTS.md`, `binaries.sha256`, `host_env.txt`, `git_log.txt`, `diff_stat.txt`, `tier0_diff.json`
- `fast_gate_tier1.json`, `parity/{spec0,spec8}/summary.json`
- `abba_summary.json`, `cal-cache.json`, `sysstate/legs.log`, `abba/<arm>/{receipt.json,leg_summary.json,launch.json,bench_cmd.json}`
- `harness/{guarded264.sh,parity_exact264.py,run_parity_gate264.sh,run_arm264.py,abba264.sh,analyze264.py}`
