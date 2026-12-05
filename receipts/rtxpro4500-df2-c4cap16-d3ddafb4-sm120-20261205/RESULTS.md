# RTX PRO 4500 Blackwell 32 GB (`RTX PRO 4500 box`, `sm_120a`): runtime flag `df2_c4_cap=16` on RC2 `d3ddafb4` — exact cross-arch screen of the sm_121 internal run lever (internal run)

**Equal collaborators & co-authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `DISCARD` on sm_120a (no default flip, no Neon card).** The flag is exact here, but it gives no c=4 win on this card.

- **Parity: exact.** B (`df2_c4_cap=16`) matches A (RC2 default) on **6,144 / 6,144** greedy token IDs: 3,072 / 3,072 in spec_0 and 3,072 / 3,072 in spec_8 DFlash2, at c=1/2/4/8, with every slot identical.
  - DFlash2 equals `--spec 0` bit-for-bit in both arms.
  - This is stricter than the GB10 result (internal run: 1 of 4 slots diverged at c=4). The sm_120 harness runs with `--deterministic-parity`.
- **Perf, short DecodeBench-matched prompts:** c=4 E2E aggregate **470.41 → 462.95 tok/s (−1.58 %)**. c=4 per-stream is −2.55 % (separated), c=2 −1.66 %, c=8 −0.82 %, and c=1 −0.34 %, which is noise because c=1 is untouched by construction.
- **Perf, 8K iterate:** c=4 aggregate **+0.26 %** (162.55 → 162.98, not separated). c=4 per-stream is +3.13 %: separated, but A's own run-to-run drift was 5.9 %, so it is not a usable signal. c=1/2/8 are within ±0.3 %.
- **Promotion gate:** clean exact ≥ +2 % at c=4 with no c=1/c=8 regression > 1 %. **Not met.**
  - `fast_gate` tier 1 and tier 2 both PASS. Tier 2 checks only c=1/c=8 within a 1 % budget, so it does not test the c=4 claim.

## Why the GB10 lever does not carry over

On sm_121 (GB10, internal run) capping the batched DFlash2 verify window from 40 to 16 rows at 4–7 slots gave +8.45 % at c=4 on short prompts. There, DF2 at c=4 ran at only 169 tok/s, and a 40-row verify round costs much more than the drafts it returns.

On the PRO 4500 the same cell already runs at **~470 tok/s**. DF2 acceptance at c=4 is ~61 % and barely changes with the cap: 330 / 537 drafts accepted without it, 325 / 529 with it. The 40-row window is not the bottleneck on this card, so the cap only removes useful draft rows.

The flag does what it should here:
- `QfnSession::round_rows` (`src/models/qwen4exp/serve/qfn_session.cpp:38`) caps `br = min(40, max(slots, 16))` when `4 ≤ slots < 8`.
- With `df2_busy_slots=8` it cannot act at c=1/2. At c=8 it acts only during drain.

## Setup

| | |
|---|---|
| Card / lane | `RTX PRO 4500 box`, RTX PRO 4500 Blackwell 32 GB, 82 SMs, `sm_120a`, `basalt-sm120`, internal run, lease epoch 23 |
| Commit | `private lab engine` RC2 auto-DF2 default `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c` (parent `6278d542`), zero source/kernel edits |
| Binary | CAS `4e5d07d279ef23c2a8c079514bc0b25360e5ee708647a26203a26d5eb59d0223` — **one binary for both arms** |
| Common `--exp` | `a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40` (the sm_120 harness of internal runs) |
| Arms | A = common `--exp`; B = common `--exp` + `df2_c4_cap=16` |
| Server | `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --max-running 8 --prompt-cache 0 --answer-room 0 --suffix-draft 0 --spec 8 --dflash2 <dflash2 dir>`; fresh server per leg |
| Pack | `3e69f13e` (no bundled DF2 section), so the DFlash2 drafter is passed explicitly with `--dflash2`. The lever is a scheduler cap and does not depend on the drafter flavour. |
| Guard | `gpu_run.py run` (job `df2cap-sm120`, 809 s) → `desktop-gpu --timeout 5100`; peak VRAM 22.5 GiB; all legs rc=0 and valid |
| Prefill | Not benchmarked (decode + concurrency only) |

**About the binary:**
- The RTX 5090 box CAS entry `9bb44325` for `d3ddafb4` was not reachable from Site A, so `d3ddafb4` was rebuilt on `RTX PRO 4500 box` CCD1. The build used `taskset 6-11,18-23` and `-j6`, the overlay CUDA `nvcc` with `g++-15`, `BASALT_MODELS=qwen4exp`, and `120a`. See `harness/build-176d8f.sh`.
- Tier-0 `check-ptxas` fails with 858 violations across 8,201 kernels (`tier0/ptxas_gate.json.gz`). Internal run recorded 769 violations it judged pre-existing on this same commit (`d3ddafb4`). This build changes no code, so these are taken to be the same pre-existing violations; they were not compared kernel by kernel. Both arms run the identical binary, so the A/B comparison is unaffected.

## Tier 1/2 — exact greedy token-ID parity (`harness/parity-0131fd.py`, internal run session drivers)

- **Engine flags:** `--deterministic-parity --eos-ids 2147483647` plus the card flags.
- **Workload:** c=1 is 5 × 256 tokens (conv, struct, prose, conv, struct, with zero-slot repeat). c=2/4/8 are cold BGEN runs of 128 tokens per slot on 8K and bench fixtures.
- **Total:** 3,072 tokens per arm per mode.

| Mode | c=1 | c=2 | c=4 | c=8 | Total | Slots diverged |
|---|---:|---:|---:|---:|---:|---|
| spec_0 | 1280/1280 | 256/256 | 512/512 | 1024/1024 | **3072/3072** | none |
| spec_8 DFlash2 | 1280/1280 | 256/256 | 512/512 | 1024/1024 | **3072/3072** | none |

The zero-slot repeat is OK in both arms and modes, and spec_8 equals spec_0 in both arms. `fast_gate --tier 1 --quality-mode exact --parity-first`: **PASS**.

## Bench — cold A1 → B1 → B2 → A2, DFlash2 `--spec 8`, single binary

- **`short`:** DecodeBench-matched. `speed_receipt.py --contexts 128 --no-calibrate-prompts --no-verify-prompt-tokens`, code + prose, c=1,2,4,8, 3 reps, 400 tokens, T=0.
- **`i8k`:** `--profile iterate`, 8K calibrated, code + structured, c=1,2,4,8, 2 reps, 200 tokens.
- **Metrics:** E2E aggregate is the median over workloads of `median_agg_tok_s`. Per-stream is `median_stream_tok_s`.
- `*` = separated (both B legs outside both A legs).

### Short prompts (DecodeBench-matched)

| c | A agg (A1, A2) | B agg (B1, B2) | Δ agg | A stream | B stream | Δ stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 277.62 (278.53, 276.72) | 276.69 (276.24, 277.14) | −0.34 % | 302.05 | 303.06 | +0.34 % |
| 2 | 379.17 (385.02, 373.33) | 372.89 (374.89, 370.89) | −1.66 % | 214.32 | 210.53 | −1.77 %\* |
| 4 | **470.41** (473.87, 466.95) | **462.95** (467.11, 458.80) | **−1.58 %** | 138.89 | 135.35 | −2.55 %\* |
| 8 | 644.50 (640.62, 648.39) | 639.21 (632.69, 645.74) | −0.82 % | 92.94 | 91.92 | −1.10 % |

### 8K iterate

| c | A agg | B agg | Δ agg | A stream | B stream | Δ stream |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 140.90 | 141.31 | +0.29 % | 335.61 | 339.38 | +1.12 % |
| 2 | 146.41 | 146.63 | +0.15 % | 149.82 | 149.46 | −0.24 % |
| 4 | **162.55** | **162.98** | **+0.26 %** | 115.68 | 119.30 | +3.13 %\* (A drift 5.9 %) |
| 8 | 181.56 | 181.21 | −0.19 % | 87.35 | 87.18 | −0.20 % |

**A drift (short):** c1 0.65 %, c2 3.1 %, c4 1.5 %, c8 1.2 % (agg). **A drift (8K):** ≤ 1.4 % on agg. Peak VRAM is 21.26 GiB (A) and 21.24 GiB (B).

## Reading

1. **No sm_120 default flip.** The internal run change for sm_121 (default cap = `kVerifyDmMaxRows` at 4 ≤ slots < `df2_busy_slots`) should stay gated to `BASALT_CUDA_CC == 121`, or at least it should not be extended to sm_120a without a ≥ 160-SM data point.
2. **≥ 160-SM cards:** the flag is exact and costs nothing to try on RTX PRO 6000 box / RTX 5090 box (RTX PRO 6000, 188 SMs). The PRO 4500 result points the other way, so no card is enqueued from this receipt.

## Files

- `parity/`: per-session token-ID JSONs, `parity_summary.json`, `B_c4cap16_spec{0,8}_parity.json` and `parity.log`.
- `abba/N_ARM/`: `receipt_short.json`, `receipt_i8k.json`, `board.csv`, `launch.json`, `sanity.json`, `engine.sha256` and `resident.json`.
- Gate and summary files: `abba_summary.json`, `perf_for_gate.json`, `fast_gate_tier{1,2}.json` and `cal_cache.json`.
- `tier0/`: the ptxas log (gzipped), `ptxas_gate.json.gz` and `cas-stage.json.gz`.
- `harness/`: build, parity, arm runner, aggregate, eval and `gpu_run` remote scripts.
