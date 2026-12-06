# NVIDIA GB10 DGX Spark (`sm_121a`, 121 GiB): Process-Level Grace X925 Core Pinning (`taskset -c 5-9,15-19`) vs Unpinned — internal run

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal Collaborators & Co-Authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
**Date:** 2026-12-05
**Hardware:** DGX Spark #4, NVIDIA GB10 DGX Spark (`121 GiB` unified LPDDR5x, `sm_121a`), 20-core Grace (10× Cortex-X925 + 10× Cortex-A725)
**Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`
**Binary:** pre-built CAS artifact `basalt` @ `20031013` (`sm_121a`), SHA-256 `49680e7aa98dc5d54abd0cd55dd566057b23d88b129c7abac931cd9796ba0ae8`. The **same file** served all 8 legs. **Zero code edits, zero compiles, zero sysctl/governor/system changes.**
**Origin:** Niklas one site outside survey (2026-12-04). The card targeted DGX Spark #1; it was run on DGX Spark #4, the Track 1 GB10 lane that held the lease (epoch 11).

---

## Verdict: `REJECT` (no ≥ +5% gain; pinning slightly hurts DFlash2 c=1)

- **No cell gains, and nothing comes close to the +5% bar.** The best pooled delta is `+0.23%` (Plain c=8 per-stream decode), which is not separated.
- **DFlash2 c=1 regresses with pinning, and the drop is separated:** per-stream decode `132.02 → 130.10 tok/s` (**`-1.46%`**), E2E aggregate `55.68 → 55.29 tok/s` (**`-0.70%`**), step rate `38.08 → 37.41 Hz` (**`-1.76%`**). Draft length (`dl`) is the same in both arms (`3.475 → 3.475`), so the loss is host-side step time, not acceptance. It is strongest on `code_c1`: `109.50 → 106.18 tok/s` (**`-3.04%`**) and `39.50 → 38.30 Hz` (`-3.03%`), with `dl` identical at `2.75`.
- **DFlash2 c=4 and c=8, and Plain c=1, c=4 and c=8, are flat** (every pooled delta lies within `±0.52%`; none is separated except Plain `code_c4` E2E at `-0.16%`).
- **Mechanism (hypothesis, not separately profiled):** the Linux scheduler on GB10 most likely already places the busy host threads on the X925 cores. With pinning, the server, the engine's helper threads (tokenizer, HTTP, CUDA driver) and the decode loop must share 10 cores instead of using all 20, so the decode loop now and then waits behind its own helper threads. That shows up only where the per-step host work is largest compared with GPU time (DFlash2 c=1, about 26 ms per window). At c≥4, GPU time per step is 60–95 ms and hides the difference.
- **Recommendation:** do not ship `taskset` X925 pinning in GB10 recipes. Leave serves unpinned on DGX Spark #1, DGX Spark #2 and DGX Spark #4.

---

## 1. X925 Topology Verification (`sysstate/lscpu_e.txt`)

`lscpu -e` on DGX Spark #4: CPUs **`5-9` and `15-19`** report `MAXMHZ 3900` / `MINMHZ 1378` (Cortex-X925). CPUs `0-4` and `10-14` report `MAXMHZ 2808` / `MINMHZ 338` (Cortex-A725). L3 cluster 0 = `0-9`, cluster 1 = `10-19`. **This matches the card's list `5-9,15-19`, so it was used unchanged.**

Affinity was confirmed in each leg from `/proc/<pid>/status` `Cpus_allowed_list` (`abba/*/affinity.json`):

| Leg | `python` (serve.server) | `basalt` engine |
|---|---|---|
| `df2_a1`, `plain_a1`, `plain_a2` | `0-19` | `0-19` |
| `df2_a2` | `0-19` | (not yet spawned at sample time; inherits `0-19`) |
| `df2_b1`, `df2_b2`, `plain_b1`, `plain_b2` | **`5-9,15-19`** | **`5-9,15-19`** |

The bench client (`speed_receipt.py`) was left unpinned in both arms.

---

## 2. Protocol

- Cold matched **`A1 → B1 → B2 → A2`** for DFlash2 (`--spec 8 --dflash2`), then the same order for Plain (`--spec 0`). Each leg starts a fresh `serve.server`. A = unpinned, B = `taskset -c 5-9,15-19 python -m serve.server …` (the engine child inherits the mask).
- `bench/speed_receipt.py --profile iterate`, calibrated 8K prompts (`--calibrate-prompts --cal-cache`; `code` 8,233 tok, `structured` 8,244 tok), `c = 1, 4, 8`, `reps = 2`, `max_tokens = 200`, `temperature = 0.0`, `--nonce-seed x925-8k-v1`. Decode and concurrency only; prefill was skipped.
- Serve flags: `--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --suffix-draft 0 --max-running 8 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`.
- Every leg ran under `memguard.sh` (`2.5 GiB` / `4 s` / `1.0 GiB` hard) with **`0` kills**. Before each leg the script checked for competing CPU builds (`nvcc|cc1plus|ninja|cmake|ptxas|cicc`) and foreign GPU compute apps and found **none** (load average 0.1–1.7, see `sysstate/legs.log`).
- Results: **`48 / 48` cells `valid`**, and `52 / 52` timed server rows parsed in every leg.
- Metrics follow the GB10 rule: per-stream decode (`median_stream_tok_s`) and E2E aggregate (`median_agg_tok_s`), never the bimodal `median_agg_decode_tok_s`. Step rate = engine tok/s ÷ `dl` (Plain: `dl ≡ 1`).
- "Sep" means the `[B1,B2]` range does not overlap the `[A1,A2]` range.

---

## 3. DFlash2 (`--spec 8`) — Pooled Across `code` + `structured`

| c | Metric | A1 | B1 | B2 | A2 | mean A → mean B | Δ% | A-spread | Sep |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| **1** | **Per-stream decode (tok/s)** | 131.53 | 128.93 | 131.26 | 132.52 | 132.02 → 130.10 | **-1.46%** | 0.75% | **DOWN** |
| **1** | **E2E agg (tok/s)** | 55.69 | 54.98 | 55.60 | 55.67 | 55.68 → 55.29 | **-0.70%** | 0.03% | **DOWN** |
| 1 | Step rate (Hz) | 38.18 | 37.30 | 37.52 | 37.98 | 38.08 → 37.41 | **-1.76%** | 0.53% | **DOWN** |
| 1 | Mean `dl` / accept % | 3.45 / 47.3 | 3.45 / 47.3 | 3.50 / 48.3 | 3.50 / 48.3 | 3.475 → 3.475 | 0.00% | — | overlap |
| **4** | **Per-stream decode (tok/s)** | 50.14 | 50.34 | 56.36 | 56.65 | 53.39 → 53.35 | -0.08% | 12.18% | overlap |
| **4** | **E2E agg (tok/s)** | 68.20 | 67.85 | 68.41 | 67.96 | 68.08 → 68.13 | +0.07% | 0.36% | overlap |
| 4 | Step rate (Hz) | 12.24 | 12.32 | 11.86 | 11.91 | 12.07 → 12.09 | +0.10% | 2.72% | overlap |
| 4 | Mean `dl` | 2.925 | 2.875 | 3.025 | 2.975 | 2.95 → 2.95 | 0.00% | 1.69% | overlap |
| **8** | **Per-stream decode (tok/s)** | 29.86 | 29.75 | 29.76 | 29.66 | 29.76 → 29.75 | -0.03% | 0.66% | overlap |
| **8** | **E2E agg (tok/s)** | 70.30 | 70.26 | 70.17 | 69.96 | 70.13 → 70.21 | +0.12% | 0.48% | overlap |
| 8 | Step rate (Hz) | 16.68 | 16.63 | 16.63 | 16.60 | 16.64 → 16.63 | -0.08% | 0.49% | overlap |
| 8 | Mean `dl` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 → 1.000 | 0.00% | 0.00% | — |

### DFlash2 per workload (per-stream tok/s and step rate Hz; A1 / B1 / B2 / A2)

| Cell | Per-stream | Δ% (Sep) | Step rate | Δ% (Sep) | `dl` |
|---|---|---|---|---|---|
| `code_c1` | 109.53 / 105.32 / 107.03 / 109.47 | **-3.04% (DOWN)** | 39.51 / 38.00 / 38.60 / 39.49 | **-3.03% (DOWN)** | 2.75 all |
| `structured_c1` | 153.53 / 152.54 / 155.49 / 155.56 | -0.34% (overlap) | 36.85 / 36.59 / 36.45 / 36.47 | -0.39% | 4.15 / 4.15 / 4.25 / 4.25 |
| `code_c4` | 46.91 / 47.20 / 55.51 / 55.19 | +0.60% (overlap) | 12.47 / 12.61 / 11.98 / 12.09 | +0.11% | 2.71–2.95 |
| `structured_c4` | 53.37 / 53.48 / 57.21 / 58.10 | -0.70% (overlap) | 12.01 / 12.02 / 11.73 / 11.72 | +0.09% | 3.04–3.10 |
| `code_c8` | 30.76 / 30.61 / 30.42 / 29.81 | +0.76% (overlap) | 17.03 / 16.92 / 16.81 / 16.66 | +0.15% | 1.000 |
| `structured_c8` | 28.95 / 28.88 / 29.09 / 29.51 | -0.84% (overlap) | 16.34 / 16.34 / 16.44 / 16.54 | -0.30% | 1.000 |

---

## 4. Plain (`--spec 0`) — Pooled Across `code` + `structured`

| c | Metric | A1 | B1 | B2 | A2 | mean A → mean B | Δ% | A-spread | Sep |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|
| **1** | Per-stream decode (tok/s) = step rate (Hz) | 69.25 | 69.20 | 68.46 | 69.13 | 69.19 → 68.83 | -0.52% | 0.17% | overlap |
| **1** | E2E agg (tok/s) | 40.78 | 40.75 | 40.20 | 40.38 | 40.58 → 40.47 | -0.26% | 0.99% | overlap |
| **4** | Per-stream decode (tok/s) | 38.84 | 39.01 | 36.60 | 36.66 | 37.75 → 37.81 | +0.15% | 5.79% | overlap |
| **4** | E2E agg (tok/s) | 61.29 | 61.06 | 61.01 | 60.90 | 61.09 → 61.03 | -0.09% | 0.64% | overlap |
| 4 | Step rate (Hz) | 26.77 | 26.84 | 26.68 | 26.71 | 26.74 → 26.76 | +0.07% | 0.21% | overlap |
| **8** | Per-stream decode (tok/s) | 28.25 | 28.52 | 28.65 | 28.79 | 28.52 → 28.58 | +0.23% | 1.91% | overlap |
| **8** | E2E agg (tok/s) | 69.92 | 69.93 | 69.69 | 69.74 | 69.83 → 69.81 | -0.03% | 0.25% | overlap |
| 8 | Step rate (Hz) | 16.18 | 16.23 | 16.26 | 16.33 | 16.26 → 16.25 | -0.06% | 0.92% | overlap |

Plain per workload: every cell lies within `-1.02%` (`code_c1`, overlap) to `+0.23%`. The only separated cell is `code_c4` E2E at `-0.16%`.

The c=4 per-stream medians are bimodal by rep order (A1/B1 ≈ 50 vs B2/A2 ≈ 56 tok/s on DFlash2). The split follows leg position (early legs vs late legs) and not the arm, so it hits both arms equally. Its cause was not investigated. c=4 is therefore judged on E2E aggregate and step rate.

---

## 5. Files

- `abba/abba_summary.json`: all deltas, spreads and separation flags (`harness/analyze216.py`).
- `abba/<leg>/{receipt.json,leg_summary.json,launch.json,bench_cmd.json,affinity.json}`: raw per-leg data.
- `harness/{abba216.sh,run_arm216.py,guarded216.sh}`: the exact driver used.
- `sysstate/{lscpu_e.txt,binary.sha256,legs.log}`, `guard/*.guard.log`, `binaries.sha256`, `cal-cache.json`.

## 6. Reproduction

```sh
# Arm A (unpinned)
python -m serve.server --engine-bin <CAS 49680e7a>/basalt --model Qwen4-35B-A3B-NVFP4.basalt <flags above> {--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2 | --spec 0}
# Arm B (X925 pinned)
taskset -c 5-9,15-19 python -m serve.server <identical args>
```
