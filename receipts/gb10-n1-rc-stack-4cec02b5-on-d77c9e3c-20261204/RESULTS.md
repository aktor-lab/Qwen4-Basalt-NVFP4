# GB10 (DGX Spark #1, sm_121a): stacked RC `817913cb` (4cec02b5 wide Q8_0 LM head on d77c9e3c4a slot-0 fix) vs `d77c9e3c4a` (internal run)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: PASS / KEEP (Tier-3 qualify, exact).** The stacked release candidate keeps exact greedy parity with `d77c9e3c4a` at every width tested. It also keeps (and slightly exceeds) the internal run high-concurrency plain win.

- **Plain c=32:** per-stream decode **10.61 → 12.10 tok/s (+14.07%)**. B1/B2 12.21 / 11.98 vs A1/A2 10.64 / 10.57, brackets separated. E2E aggregate +3.19%. (internal run on 4e74c440: +13.37%.)
- **Plain c=16:** per-stream decode **18.12 → 20.00 tok/s (+10.40%)**. B1/B2 20.09 / 19.91 vs A1/A2 18.21 / 18.02, brackets separated. E2E aggregate +2.61%. (internal run: +8.99%.)
- **Protected cells (qualify, c=1/4/8):** all within ±0.9%. Plain c=1 68.78 → 68.86. DFlash2 c=1 102.94 → 103.12 (+0.17%).
- **DFlash2 c=16/32:** neutral (+0.16% / +0.07%). Above `df2_busy_slots=8` the drafter stands down, so engine logs show 0 drafts at c ≥ 16 and those cells run the wide head at M=16/32 without drafting. They still read neutral, the same as internal run. DFlash2 acceptance over each whole arm is flat: A1/B1/B2/A2 = 47.84 / 47.67 / 47.51 / 47.36%.
- **Exact greedy parity:** 15,180 / 15,180 token IDs in every comparison (A1/B1, A1/A2, B1/B2, A2/B2), for both DFlash2 (`--spec 8`) and Plain (`--spec 0`), at c = 1, 4, 8, 16, 32. Each comparison uses 61 slots of 8,192-token prompts with 256 new tokens per slot. 0 mismatched slots.
- **Tier-0:** the only added ptxas record is `native_q80_mma_wide_kernel` (208 regs, 16,896 B static smem, 0 stack, 0 spill). There are 0 new or increased spill/stack records vs the matched `d77c9e3c4a` build, and max static smem stays at 48,128 B (≤ 99 KiB). CPU CTest (`-L cpu`) passed 101/101 on both binaries.
- **Release-readiness:** ready for the release breakthrough/promotion handoff (≥ +5% high-C win holds on the stacked RC, exact parity, no regressions).

| | |
|---|---|
| Card / lane | DGX Spark #1 (DGX Spark GB10, sm_121a, 121 GiB unified) |
| Candidate (B) | `private lab engine` `release/qwen4-gb10-rc-4cec02b5-on-d77c9e3c` = `817913cbee4736e5e64ea0e86ae0a529c504a163`: a clean `git cherry-pick -x 4cec02b51f78600f31088c925dfa4a4ed8fbbda9` onto `d77c9e3c4ada6f3f6efa464d5132da921ee582e6`, with a byte-identical patch (`src/kernels/cuda/native_mmvq.cu` +105, no conflicts, no edits). basalt sha256 `8925618a0d99a0c38676f55f5eac693ab25de3ba5259f0125ce93edcb841b54c` |
| Baseline (A) | `d77c9e3c4ada6f3f6efa464d5132da921ee582e6` (RC1 slot-0 deferred-commit drain parity fix). basalt sha256 `1115aa36a2d9d5d32cd918d257c336acee79988ace78fa05cc00782c47a5e07d` |
| Build | Both built on DGX Spark #1 Grace cores 12-19 with `tools/basalt_build.sh`, CUDA 13.0, GCC 13.3.0, Ninja, `-DBASALT_MODELS=qwen4exp`, `CMAKE_CUDA_ARCHITECTURES=121a-real`, `~/qwen4-ccache`. Binaries staged into `<cas>/<sha256>/basalt` (`tier0/cas_paths`). |
| Driver | 595.99.02 |
| Guard | `guard.py` → `memguard.sh` at 2.5 GiB soft / 4 s / 1.0 GiB hard on every parity engine and ABBA server. No kills. Lowest MemAvailable was 63.3 GiB. |
| Prefill | Not benchmarked (Owner Directive: decode + concurrency only). TTFT is recorded only as a side effect of the 8K requests. |

## 1. Exact parity (`raw/parity/`)

`harness/parity.py` drives the engine directly (stdin `--serve` protocol) with `--max-running 32 --max-context 8848 --expert-cache 10240 --kv int8 --ple-io mapped --prompt-cache 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`, plus `--spec 0` or `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`. One engine process runs per (binary, replica). Inside it the together runs go c = 1, 4, 8, 16, 32 in that order. Each slot gets its own 8,192-token prompt: a distinct `long32k` slice followed by a bench fixture tail. Temperature is 0 and each slot generates 256 tokens. Run order was A1 → B1 (A/B, fail fast) → A2 (A/A) → B2 (B/B, A2/B2).

| Mode | AB | AA | BB | A2B2 | tokens per comparison |
|---|---|---|---|---|---:|
| DFlash2 (`--spec 8`) | exact | exact | exact | exact | 15,180 |
| Plain (`--spec 0`) | exact | exact | exact | exact | 15,180 |

## 2. Cold A → B → B → A decode + concurrency (`raw/{DF,PL}_*`, `abba_summary.json`)

- Each arm starts a fresh `serve.server` with `--max-running 32 --max-context 8848 --expert-cache 10240 --vram-elastic --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0` and the common flags above. DFlash2 arms ran 00:53–02:01 CET and Plain arms 02:01–03:10 CET. All 8 arms finished rc=0 with 0 invalid cells.
- Sweep 1: `speed_receipt.py --profile qualify`, which is 8K calibrated prompts, c = 1, 4, 8, workloads code/prose/structured, 3 reps, 400 tokens.
- Sweep 2 (same server): the high-C cell at c = 16, 32, 8K calibrated, code/structured, 2 reps, 200 tokens. These are the internal run settings. TTFT is ≈ 32 s at c=16 and ≈ 64 s at c=32.
- Metric: per-stream decode tok/s is the median over workloads of `median_stream_tok_s`. Base = mean(A1, A2), cand = mean(B1, B2).

| Mode | c | per-stream decode A1 / B1 / B2 / A2 | base → cand | Δ | brackets separate | E2E agg base → cand | Δ |
|---|---:|---|---|---:|---|---|---:|
| DFlash2 | 1 | 103.71 / 103.10 / 103.15 / 102.18 | 102.94 → 103.12 | +0.17% | no | 67.55 → 67.55 | −0.01% |
| DFlash2 | 4 | 44.74 / 44.50 / 44.56 / 44.05 | 44.39 → 44.53 | +0.30% | no | 92.42 → 92.10 | −0.35% |
| DFlash2 | 8 | 29.99 / 29.69 / 29.87 / 30.06 | 30.02 → 29.78 | −0.82% | yes (−) | 108.72 → 107.81 | −0.85% |
| DFlash2 | 16 | 19.24 / 19.24 / 19.23 / 19.16 | 19.20 → 19.23 | +0.16% | no | 75.24 → 74.85 | −0.52% |
| DFlash2 | 32 | 11.32 / 11.30 / 11.32 / 11.29 | 11.31 → 11.31 | +0.07% | no | 78.16 → 77.74 | −0.54% |
| Plain | 1 | 68.68 / 68.91 / 68.81 / 68.89 | 68.78 → 68.86 | +0.11% | no | 51.14 → 51.20 | +0.10% |
| Plain | 4 | 39.79 / 39.96 / 39.85 / 40.19 | 39.99 → 39.91 | −0.21% | no | 89.06 → 89.00 | −0.08% |
| Plain | 8 | 29.06 / 29.21 / 29.06 / 29.18 | 29.12 → 29.13 | +0.05% | no | 107.71 → 107.91 | +0.19% |
| **Plain** | **16** | 18.21 / **20.09 / 19.91** / 18.02 | 18.12 → **20.00** | **+10.40%** | **yes** | 74.49 → 76.44 | +2.61% |
| **Plain** | **32** | 10.64 / **12.21 / 11.98** / 10.57 | 10.61 → **12.10** | **+14.07%** | **yes** | 77.43 → 79.90 | +3.19% |

DFlash2 c=8 reads −0.82% with separated brackets, but the whole spread is 0.37 tok/s (29.69–30.06). M ≤ 8 uses the unchanged narrow LM-head kernel, so this is not attributable to the candidate. The same cell in internal run was −0.55%, not separated.

## Reproduction

`harness/` contains:
- `build187.sh`: matched build, Tier-0 diff, CTest, CAS staging.
- `parity.py` and `cmp.py`: the parity check.
- `main.sh`, `arm.sh` and `run_arm.py`: the parity-first driver and the ABBA arms.
- `analyze.py`: regenerates the table.
- `speed_receipt.py`: private control repo copy with `--profile`.

Every launch went through `the internal benchmark runner run/wait --gpu DGX Spark #1 --max-wait 600` (jobs `rc187-build`, `rc187-main`). `tier0/` holds the ptxas logs for both binaries, `tier0.json` (candidate vs matched base) and `tier0_base_vs_rc1.json` (d77c9e3c vs RC1 4e74c440).
