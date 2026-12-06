# GB10 (DGX Spark #1, sm_121a): O(n) stable resident expert planner `849ba39e` vs RC1 `4e74c440` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

**Verdict: PASS. Parity is exact, perf is neutral, and this is not a breakthrough.**

- Candidate `849ba39e` passes Tier-0 with 0 spill delta.
- Its greedy token IDs are bit-identical to RC1 `4e74c440` at c = 1, 8, 16, 32 and 64, under both spec-0 and DFlash2. The A/A check confirms the baseline reproduces itself.
- The cold A→B→A decode run has no material change: engine ms/window is within ±1.9% at every concurrency, and E2E aggregate tok/s is within ±1.1%.
- No cell reaches +5%. The planner change is release-safe on GB10, and it does not raise decode throughput here.

| | |
|---|---|
| Card / lane | DGX Spark #1 (DGX Spark GB10, sm_121a, 121 GiB unified) |
| Candidate | `private lab engine` `opt/qwen4-rc1-resident-plan-o-n` @ `849ba39e`, "qwen4exp: plan resident expert groups in linear work". basalt sha256 `30d791a2cde963f43954e1f70e8c47a61455de7f44f65012ceca099087614a76`, built on DGX Spark #1 (Grace cores 12-19, ccache `~/qwen4-ccache`) and staged in CAS `<cas>/30d791a2…/` |
| Baseline | RC1 `4e74c440`, basalt sha256 `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d` (pre-staged CAS, not rebuilt) |
| Model | `Qwen4-35B-A3B-NVFP4.basalt`; DFlash2 = `RadixArk--Qwen4-35B-A3B-Dflash2` |
| Prefill | **Skipped**, per the owner directive to run decode and high concurrency only. TTFT is still recorded at 8K. |
| Guard | `memguard.sh` with a 2.5 GiB soft floor, 4 s hold and 1.0 GiB hard floor on every engine and server process, via `sm121-39/guard.py`. No kills. |

## 0. Change and Tier-0

The commit replaces the single-block `resident_plan_kernel` with a version that does linear work. Before, each entry compared itself against all earlier entries (O(n²) over up to 64 tokens × 10 experts = 640 entries). Now:
- warp `__match_any_sync` groups entries by expert,
- per-warp tile records and a two-level warp prefix lay out the plan,
- stable in-order ranks are kept, and
- the launch is sized to `ceil(n/32)*32` threads instead of a fixed 1024.

The old comparison scan is kept as `resident_plan_large_kernel` for `n_expert > 256`. The kernel runs only on the zero-doorbell graph, which needs every routed expert resident in VRAM. That is the GB10 card setting (`--expert-cache 10240` = 40 layers × 256 experts).

Tier-0 is a ptxas diff against the `4e74c440` log, the same `ptxas-diff.py` used for internal run (`tier0/tier0_ptxas_diff_vs_4e74c440.json`). Result: **PASS**.
- 114/114 CUDA units. Functions go from 4058 to 4059; the one added is `resident_plan_large_kernel`.
- Spill stores, spill loads and stack bytes are identical (37036 / 83128 / 20472). No record is new or increased.
- Max static smem is 48128 B, against a 101376 B (99 KiB) limit.
- New `resident_plan_kernel`: 42 registers, 19072 B smem, 0 spill. `resident_plan_large_kernel`: 58 registers, 16388 B smem, 0 spill (`tier0/resident_plan_ptxas.txt`).

Two build notes, recorded in `harness/build.sh`:
- `basalt_build.sh` needs `CUDACXX=/usr/local/cuda/bin/nvcc`, because `/usr/bin/nvcc` is CUDA 12.0 and rejects `compute_121a`.
- It also needs a pre-seeded `BASALT_MODELS=qwen4exp` cache, matching the baseline's build cache.

The tree links the binary to `src/bin/basalt`, so the script's `find` under the build dir misses it (`BUILD_RC=1` after a complete link). The binary was staged in CAS by hand together with the relative tier0 receipt, the same way as the baseline's CAS entry. The absolute 0-spill gate in `compile_stage.py` cannot pass any RC1-lineage build, because the baseline already spills 37 KB.

## 1. Exact greedy token-ID parity (parity first)

This test drives the engine directly over the stdin protocol (`--serve --max-running 64`), with:
- card flags `--kv int8 --ple-io mapped --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`,
- `--expert-cache 10240` with the 40×256 profile and `--max-context 8848`.

Every slot gets its own **8192-token** prompt: a distinct slice of `long32k.ids` followed by a bench fixture tail. All slots decode 256 tokens together at temperature 0, at c = 1, 8, 16, 32 and 64 in turn, inside one fresh engine per (binary, arm). Order per arm: base A1, candidate B1, base A2. The engine logs `100% VRAM resident: zero-doorbell graph` in all six runs, so `resident_plan_kernel` ran on every MoE layer of every window.

| Arm | c | slots | tokens compared | A1 vs A2 (A/A) | A1 vs B1 | A2 vs B1 |
|---|---|---|---|---|---|---|
| spec-0 | 1 / 8 / 16 / 32 / 64 | 1 / 8 / 16 / 32 / 64 | 256 / 1939 / 3987 / 8083 / 16275 | **exact** | **exact** | **exact** |
| DFlash2 (`--spec 8`) | 1 / 8 / 16 / 32 / 64 | 1 / 8 / 16 / 32 / 64 | 256 / 1939 / 3987 / 8083 / 16275 | **exact** | **exact** | **exact** |

Across 121 slots and 30,540 tokens per run, there are 0 mismatched slots in all 6 comparisons. Some slots stop at EOS after 147 tokens, and they do so identically on all binaries. Details are in `raw/parity/{AA,AB,A2B}_{spec0,dflash2}.json`, with the token IDs in `raw/parity/*.ids.json`.

## 2. Cold A→B→A decode + high-concurrency throughput

The server path is `serve.server` + `speed_receipt.py`, with a fresh process per arm. Settings:
- DFlash2 card config, the same flags as above plus `--answer-room 0 --vram-elastic --max-running 64`.
- Calibrated 8K prompts (8192 tokens checked per request), workloads code, prose and structured, 400 output tokens, temperature 0.
- 1 cold rep per (workload, c), at c = 1, 8, 16, 32, 64.
- Order: A1 base 20:37, B1 candidate 20:57, A2 base 21:17 CET. All arms rc=0, with 363/363 timed requests valid and on-length.

Base is the mean of A1 and A2. The aggregate is the median over workloads.

### Headline

| c | E2E agg tok/s A1 / A2 → B | Δ | engine ms/window A1 / A2 → B | Δ | engine agg tok/s (kept/window) A1 / A2 → B | per-stream decode tok/s A1 / A2 → B |
|---|---|---|---|---|---|---|
| 1 | 67.14 / 62.40 → 65.51 | +1.1% | step 41.7 / 41.1 → 40.7 windows/s (-1.7%) | — | — | 100.5 / 90.7 → 97.9 |
| 8 | 108.33 / 107.77 → 108.06 | +0.0% | 32.87 / 33.05 → 33.57 | +1.9% | 243.9 / 243.0 → 238.8 | 29.25 / 29.32 → 29.43 |
| 16 | 119.41 / 119.57 → 119.72 | +0.2% | 54.33 / 53.98 → 53.99 | -0.3% | 294.5 / 296.5 → 296.3 | 18.27 / 18.43 → 18.58 |
| 32 | 127.87 / 127.50 → 127.53 | -0.1% | 92.48 / 93.22 → 93.21 | +0.4% | 346.0 / 343.3 → 343.3 | 10.97 / 10.89 → 10.94 |
| 64 | 133.50 / 132.83 → 132.48 | -0.5% | 161.28 / 160.97 → 160.82 | -0.2% | 396.8 / 397.6 → 398.0 | 6.10 / 6.11 → 6.10 |

- **Engine ms/window** is the batched verify window from the engine's 256-window blocks, with rows = slots. It is the cleanest decode-only signal, and it sits within ±1.9% of base at every c. At c ≥ 16 the candidate is inside or at the A1/A2 bracket. At c = 8 it is 1.9% slower than both base arms: 0.6 ms on a 33 ms window. That is far below the ±5% materiality bar.
- At c = 1, DFlash2 acceptance varies between runs: base A1 and A2 differ by 10% in per-stream decode. The candidate falls between the two base arms. The verify-pass rate of 40.7 windows/s is 1.7% below the base mean.
- **The client-side "decode agg" column is unreliable at c ≥ 8 on this harness.** The decode span starts at the first stream's first token, and the 8K prefills are staggered, so single cells jump to 240–357 tok/s on both binaries (see `summary.json`, `per_wl`). It is reported raw but not used for the verdict. E2E aggregate and the engine windows are the decode metrics.
- TTFT at 8K is +0.6–0.8% for the candidate at every c (2.0 s at c=1, 128 s at c=64). This was not swept: prefill is out of scope per the directive, and the planner runs only in decode windows.

Throughput scales through c = 64 on GB10 with full residency: E2E 65 → 108 → 120 → 128 → 133 tok/s, and engine-kept aggregate up to about 398 tok/s at c=64. At c ≥ 8, `df2_busy_slots=8` turns DFlash2 into 1-token windows (rows = slots).

### Memory, swap, residency

| | A1 base | B1 cand | A2 base |
|---|---|---|---|
| Peak RSS (server group, GiB) | 57.41 | 57.41 | 57.37 |
| Min MemAvailable (GiB) | 57.1 | 57.2 | 57.2 |
| Expert cache | 10240/10240 slots for the whole arm, no elastic shrink | same | same |
| `100% VRAM resident: zero-doorbell graph` | yes | yes | yes |
| Fallbacks / OOM / memguard kills | 0 | 0 | 0 |

## 3. Why it is neutral

The resident planner is a single small block per MoE layer per window. At ≤ 640 entries, the old O(n²) shared-memory scan was already only a few microseconds. Linear work therefore removes a small slice of a 33–161 ms batched window, which is dominated by expert GEMMs and attention over 8K contexts.

The new kernel also launches only `ceil(n/32)*32` threads, which helps small windows. At c = 1 with 1–8-token DFlash2 windows, the planner's share of the window was already negligible.

The change is a correctness-preserving cleanup. It brings stable in-order ranks, 16-bit packed prefixes and a bounded fallback path. It is not a throughput lever on GB10.

## 4. Summary for the release notes

`4e74c440 → 849ba39e` on GB10 DGX Spark #1, 8K calibrated, DFlash2 card, E2E aggregate tok/s: c=1 64.8 → 65.5, c=8 108.1 → 108.1, c=16 119.5 → 119.7, c=32 127.7 → 127.5, c=64 133.2 → 132.5.

- Parity: exact token IDs at c = 1, 8, 16, 32, 64 for spec-0 and DFlash2, with A/A reproducible.
- Breakthrough: **no**, |Δ| ≤ 1.9%. Release-safe on GB10, not a new champion.

## Files

- `summary.json`: `analyze.py` output for the three arms.
- `tier0/`: the ptxas diff receipt, the resident_plan ptxas records and the full build log (`build.out.gz`).
- `harness/`: `build.sh`, `parity.py`, `cmp.py`, `main.sh`, `arm.sh`, `run_arm.py`, `speed_receipt.py` (chat timeout raised to 1200 s for c=64) and `analyze.py`.
- `raw/parity/`: per-run token IDs, commands, engine stderr and guard logs, plus the A/A and A/B comparisons.
- `raw/DF_*`: per-arm `receipt.json`, `bench.log`, `server.log`, `engine.arm.log` (the engine log trimmed to the arm's wall-clock span), launch command, engine sha256, meminfo/vmstat, memguard log and telemetry.
