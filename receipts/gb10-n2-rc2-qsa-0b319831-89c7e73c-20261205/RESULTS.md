# GB10 (`DGX Spark #2`, `sm_121a`): RC2 `6278d542` + upstream `0b319831` QSA fixes `89c7e73c` vs Unified RC2 `6278d542`: cross-arch exact gate (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

Internal run (`tier_class=exact`, `kl_bracket=exact`). It was auto-promoted from the internal run Tier-2 PASS. The same commit is KEEP on `RTX 5060 Ti box` 16 GB (internal run).

## Summary

- **Verdict: KEEP (exact parity, performance-neutral correctness fix).** No per-workload cell at c=1/4/8 shows a separated regression worse than -2% on per-stream decode or E2E aggregate. No cell shows a separated gain of +2% or more, so this is not a speed win.
- **Exact greedy parity: PASS.** All 19,456 of 19,456 tokens are bit-exact across 4 modes × 19 rows (7 solo, bgen4, bgen8). The modes are `--spec 0`, `--spec 8` (bundled BF16 DF2), default, and `--drafter dflash2-nvfp4` (which includes c=8 `bgen8`).
- **Tier-0:** 0 new or worse spills vs the parent. Totals are identical (37,036 B spill stores, 83,128 B spill loads, 20,472 B stack, max smem 48,128 B). Only the 8 QSA indexer `commit_seg`/`commit_layers` kernels change register counts (35–40 regs, 0 spill).
- `fast_gate.py` Tier-1 (`exact`) PASS and Tier-2 (`exact --parity-first`, 2% floor) PASS. Toolchain check: `match`.
- What the candidate adds over RC2 (8 commits `f2db9f75..89c7e73c`):
  - QSA indexer commit rotates kept rows by the window rotary offset (`be38786c`).
  - QSA `disk_row_cells()` override (`d2093dfd`, #1311).
  - Lazy GDN commit disabled under `--profile` (#1339).
  - `meet_held` byte-less turn markers (#1340).
  - Serve session-cache and session-header changes (`6852a1f1..89c7e73c`).

## Arms & Toolchain

| Arm | Commit | CAS SHA-256 (DGX Spark #2 `<cas>`) | Toolchain |
|---|---|---|---|
| A (A1, A2) | `6278d54247f6` (Unified RC2) | `45dcccaba42342d14138757a5923579fa6587c9fee83f9a4b530e8e31a21560f` (existing, internal run) | CUDA `13.0.88` / GNU `13.3.0` / `sm_121` |
| B (B1, B2) | `89c7e73cfc27` | `50a969032a8aa1bc0997e04fd7684df7c731b6425ee9ae4ed95ec9cdccf09d1a` (new) | CUDA `13.0.88` / GNU `13.3.0` / `sm_121` |

- B was built on DGX Spark #2 itself with `tools/basalt_build.sh --arch sm_121 --parent-commit 6278d542` (`harness/build.sh`). This used Makefiles with no ccache (none is installed on DGX Spark #2), the same as the parent build. No builds ran on CPU host or DGX Spark #1. There were zero kernel edits.
- `basalt_build.sh` exits at the absolute Tier-0 gate because of spills that already exist in RC2 (`mkmid*`, `k_mid*` etc.); the parent CAS entry has `tier0_passed=false` for the same reason. B was therefore staged with `compile_stage.py stage`, and Tier-0 is judged as a delta against the parent: `out/tier0_delta_89c7e73c_vs_6278d542_sm121.json`, made by `harness/tier0_delta281.py`, which normalizes the anonymous-namespace hashes. The parent log is the full RC2 build log from internal run (4,052 entries, 8,201 parsed kernel records, the same counts as B).
- 4 QSA `append` kernel names differ only because their signature gained one parameter (`RopeTabE` → `RopeTabES7_`). Neither version spills.
- Each arm used its own tree's `serve/` layer, because the candidate changes `serve/*.py`: `srcA` = `6278d542`, `src` = `89c7e73c`. The expert profile is byte-identical in both trees.

## Environment

- **Host / GPU:** `DGX Spark #2` (NVIDIA GB10, 121 GiB unified, `sm_121a`, 48 SMs). The median SM clock under load was 2,177 MHz in all 4 arms, with power at 42–44 W and a peak temperature of 75–77 °C.
- **Pack:** `Qwen4-35B-A3B-NVFP4.basalt` with bundled DF2 (`85d2c8607e`).
- **Engine flags (both arms):** `--kv int8 --ple-io mapped --prompt-cache 0 --max-running 8 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`.
  - Parity runs add `--deterministic-parity`.
  - ABBA runs use `serve.server --vram-elastic --answer-room 0 --drafter dflash2-nvfp4`.
- **memguard.sh 2.5 GiB / 4 s / 1.0 GiB** covered all 8 parity engines and all 4 ABBA servers, with **0 kills**. Minimum `MemAvailable` during the ABBA was 69.5 GiB or more.
- Prefill profiling was skipped.

## Step 1: Exact greedy parity (`out/parity/`, `out/fast_gate_tier1.json`)

These are raw `basalt --serve` integer-ID runs with `temperature=0 seed=42`. Each mode has 7 solo rows (`conv`/`struct`/`prose`/`code` at 512 tokens, and 8K `code`/`prose`/`structured` at 256 tokens). It also has real overlapping `BGEN … more=1` rounds at c=4 (256 tokens) and c=8 (128 tokens, including an 8K slot).

| Mode | B vs A rows | B vs A tokens |
|---|---:|---:|
| `--spec 0` | 19/19 | 4,864/4,864 |
| `--spec 8` (bundled BF16 DF2; solo `conv` 321/1,337 drafts accepted) | 19/19 | 4,864/4,864 |
| default (no flag) | 19/19 | 4,864/4,864 |
| `--drafter dflash2-nvfp4` (incl. `bgen8`) | 19/19 | 4,864/4,864 |

Notes:

- On raw `--serve`, the "default" mode does not draft (its spec counters are 0). It therefore duplicates spec0 and was not counted toward the spec8 gate. The `fast_gate` spec8 parity input is `spec8` + `df2nvfp4` (9,728 tokens).
- **Pre-existing RC2 behavior, reproduced identically in both arms:** under `--spec 8` and `dflash2-nvfp4`, the `bgen8:0:conv` row differs from `--spec 0` in both A and B. This is the internal run divergence, fixed by `d72817f5` (internal run). `d72817f5` is not part of this candidate. Neither arm introduces or removes it.

## Step 2: Cold A1 → B1 → B2 → A2 8K iterate ABBA (`out/aba/`, `out/aba_summary.json`, `out/fast_gate_tier2.json`)

The run used `gpu_run.py run --profile iterate` (job `abba-t2b`). Each arm used a fresh cold server with `--drafter dflash2-nvfp4`. Each arm ran `bench/speed_receipt.py --profile iterate --workloads prose,code,conv,structured --concurrency 1,4,8 --calibrate-prompts` with 200 tokens per request, 2 reps, T=0, and a shared nonce seed and calibration cache. Actual prompts were 8,183–8,261 tokens. Each arm took about 5.5 min.

Each table cell shows the A mean → B mean and the Δ. A = mean(A1, A2) and B = mean(B1, B2). The Sep column marks B outside the A1/A2 bracket, or "no".

### Per-stream decode tok/s

| Workload | c=1 | c=4 | c=8 | Sep (c1/c4/c8) |
|---|---|---|---|---|
| prose | 106.85 → 106.92 (+0.07%) | 50.86 → 51.44 (+1.13%) | 31.60 → 31.54 (-0.21%) | no / above / no |
| code | 93.26 → 92.81 (-0.48%) | 48.09 → 47.57 (-1.08%)* | 32.00 → 32.53 (+1.66%) | no / no / above |
| conv | 112.34 → 111.67 (-0.60%) | 51.37 → 50.22 (-2.24%)* | 31.13 → 31.37 (+0.79%) | **below (0.6%)** / no / above |
| structured | 121.02 → 120.00 (-0.84%) | 48.12 → 52.22 (+8.51%)* | 31.59 → 31.64 (+0.16%) | no / above* / no |

### E2E aggregate tok/s

| Workload | c=1 | c=4 | c=8 |
|---|---|---|---|
| prose | 51.34 → 50.92 (-0.82%) | 66.70 → 67.22 (+0.76%) | 72.15 → 72.41 (+0.35%) |
| code | 48.37 → 48.36 (-0.01%) | 66.58 → 66.41 (-0.26%) | 72.14 → 73.04 (+1.24%, sep above) |
| conv | 52.83 → 52.84 (+0.02%) | 66.89 → 67.02 (+0.19%) | 71.39 → 71.98 (+0.84%, sep above) |
| structured | 54.76 → 54.77 (+0.04%) | 66.92 → 67.66 (+1.11%, sep above) | 72.02 → 72.42 (+0.56%) |

Primary (mean of prose/code/conv):

| c | Per-stream A → B | E2E A → B |
|---|---|---|
| 1 | 104.15 → 103.80 (-0.34%) | 50.85 → 50.71 |
| 4 | 50.11 → 49.74 | 66.73 → 66.88 |
| 8 | 31.58 → 31.81 (+0.75%) | 71.89 → 72.48 (+0.81%) |

### Odd numbers flagged

- **\* c=4 per-stream is bimodal.** Single arms land near about 45 tok/s or about 51 tok/s, independent of the binary: code A1 45.25 / A2 50.93 / B1 49.95 / B2 45.19, structured A1 44.83 / others about 52, conv B1 48.44. The A spread reaches 11.8% (code) and 13.7% (structured). This is the same 8K-prefill-stagger sensitivity that internal run saw at c=4. The structured c=4 +8.51% and conv c=4 -2.24% stream figures are therefore noise, not signal. E2E c=4 is stable (A spread ≤1.6%) and within ±1.1% for all workloads.
- **code c=1 drifts in both arms.** A1/A2 are 96.27/90.24 and B1/B2 are 95.39/90.22. This tracks draft length (code c=1 `dl` 2.25 vs 2.10 run-to-run in both arms) and is not caused by the binary.
- **conv c=1 stream -0.60% is separated below**, but the A spread there is only 0.18%. It is well inside the 2% guard, and conv c=1 E2E is +0.02%.
- On the parent, draft acceptance and `dl` per workload at c=1 match the candidate: prose 41.5% / 2.50, conv 40% / 2.65, structured 44.5% / 2.95.

`fast_gate.py --tier 2 --quality-mode exact --parity-first --max-regression-pct 2` gave **PASS**:

| Metric | Champion (A) | Candidate (B) | Δ |
|---|---:|---:|---:|
| `8k_c1_tok_s` (primary per-stream) | 104.148 | 103.797 | -0.34% |
| `8k_c8_tok_s` (primary E2E aggregate) | 71.893 | 72.477 | +0.81% |

## Verdict logic

This card promotes correctness fixes: QSA rotary-offset commit and session-cache handling. The gate is therefore exact parity plus no silent per-workload regression vs RC2, not a speed threshold. This is the same criterion as the internal run `RTX 5060 Ti box` KEEP. The results meet it:

- Parity is exact in every mode.
- Tier-0 shows 0 new spills.
- There is no separated regression worse than -2% in any prose/code/conv/structured × c=1/4/8 cell, on either metric.

**→ KEEP.** The QSA fixes are carried on GB10 `sm_121a` at no speed cost.

## Files

- `out/cas_sha256.txt`, `out/stage.json` (CAS manifest summary), `out/tier0_delta_89c7e73c_vs_6278d542_sm121.json`.
- Parity: `out/parity/{A,B}_{spec0,spec8,default,df2nvfp4}/` (`rows.json` = raw integer IDs, `cmd.json`, `guard.log`), plus `parity_summary.json`, `spec0_parity.json`, `spec8_parity.json`, and `out/fast_gate_tier1.json`.
- ABBA: `out/aba/{A1_parent,B1_cand,B2_cand,A2_parent}/` (`receipt.json`, `launch.json`, `bench_cmd.json`, `leg_summary.json`, `nvsmi.csv`, `guard.log`), plus `out/aba_summary.json`, `out/perf_for_gate.json`, and `out/fast_gate_tier2.json`.
  - The `drafter_lines` in `leg_summary.json` came from the head of the shared, append-only engine log at `~/.cache/basalt/<pack>/engine.log`, so they show an older run. Each arm's own engine-log tail confirms its drafter: DFlash 2 head + scratch 719.18 MiB, loaded at 09:29 / 09:35 / 09:41 / 09:46 CET.
- `harness/`: `build.sh`, `tier0_delta281.py`, `parity281.py`, `parity_gate281.py`, `parity_t1-1bb03d.sh`, `run_arm281.py`, `aggregate281.py`, `abba_t2.sh` (adapted from internal runs).
