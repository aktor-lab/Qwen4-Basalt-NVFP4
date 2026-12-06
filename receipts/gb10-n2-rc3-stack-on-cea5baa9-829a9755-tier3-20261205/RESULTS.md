# Internal run — GB10 RC3 stack rebased on public cea5baa9 (829a9755): Tier-0 + exact gate + Tier-3 qualify + long-context retrieval + concurrent soak

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Verdict: KEEP** (exact; no separated regression >2%; prose/conv owner gate PASS; long-context retrieval and c=8 soak PASS on stack and control).

Equal collaborators: **Lasse (Maxrio9)** and **Niklas Lenz (Nipale-ai / @niklaslenz_ai)**.
Upstream credit: **CallitaCrushes/blackwell-builder-lab (MIT License, 2026)** for the `q80p_center_seed` + `batch_vhead_screen` pair.

## Why

Release rejected 5f2dc4b1 (internal run) because it sits on RC2 6278d542 and lacks what public `qwen4-nvfp4-gb10` now carries:
d72817f5 (dense_tc + mid_chain reduction order aligned across SM counts; c=8 exactness fix), 801d80df (bundled DF2 default on one-card
servers) and cea5baa9 (test include). RC2-based numbers do not carry over, so the stack was rebased and re-qualified against public cea5baa9.

## Build under test

| | commit | CAS sha256 (sm_121a) |
|---|---|---|
| A (public control) | `cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72` | `20a08797a7840c78b87c418b8f7e64df181a06d2df8a9270b0e203fd7cb1dc47` |
| B (stack) | `829a9755c1dc63b5d10a69054839212c72e9118a` | `ac20f9e8f9ef01f04e155995a8260cded2b9274fbd4071bd8da1257f53cd226c` |

`private lab engine` branch `release/qwen4-rc3-gb10-stack-on-cea5baa9` = cea5baa9 + `cherry-pick -x 23f161be` (210dfb39) + `cherry-pick -x 736b4dec` (829a9755).
Both picks applied without conflicts and without edits. `git diff cea5baa9 829a9755` equals `git diff 6278d542 5f2dc4b1` apart from one hunk-offset line
in CMakeLists.txt. Toolchain: nvcc 13.0.88, GNU 13.3.0, `-gencode arch=compute_121a,code=sm_121a`, BASALT_MODELS=qwen4exp, Release.

## Tier-0 (ptxas, full builds of both commits)

- **0 new spilling kernels, 0 kernels with more spill/stack, 0 changed resources among shared kernels**; max SMEM 48,128 B (≤ 99 KiB).
- The only changed kernel family is `q80p_screen_kernel<NC,B>`, which gains a `bool` center-seed template parameter (16 → 32 instantiations).
  All 32 new instantiations show 0 spill and 0 stack. Three parent instantiations that spilled (64/7: 8 B, 80/3: 8 B, 80/4: 16 B) are gone.
  Registers rise from 75–110 to 78–134 (`tier0_q80p_screen_regs.json`).
- Whole-build totals: spill stores 37,036 → 37,020; loads 83,128 → 83,112; stack 20,472 → 20,448 B. The absolute gate still fails on
  pre-existing spills (sampler/mmq/wgemm), identical to internal run, so the per-kernel delta is the gate.
- CPU tests (standalone g++, no GPU tests on the Spark): `df2_round_rows_test` rc=0, `drafter_default_test` all passed.

## Exact gate (greedy token IDs, --deterministic-parity, bundled-DF2 pack 85d2c8607e)

19 rows per mode: 7 solo c=1 rows, bgen4 (c=4) and the bgen8 c=8 exactness probe, 4,864 tokens per mode.

| mode | rows | tokens |
|---|---|---|
| spec0 (Plain) | 19/19 | 4,864/4,864 |
| spec8 (bundled DF2; on cea5baa9 the auto rule routes it to dflash2-nvfp4) | 19/19 | 4,864/4,864 |
| df2rel (`--spec 8 --dflash2` RadixArk BF16) | 19/19 | 4,864/4,864 |
| df2nvfp4 (`--drafter dflash2-nvfp4`) | 19/19 | 4,864/4,864 |
| default (no `--spec`/`--drafter`: 801d80df auto-DF2 path; engine logs "the pack's dflash2 section on the NVFP4 engine (default…)") | 19/19 | 4,864/4,864 |

**24,320/24,320 exact.** `fast_gate.py --tier 1 --quality-mode exact --parity-first`: **PASS**, toolchain match.

## Tier-3 --profile qualify (DGX Spark #2 GB10, 2,200 MHz GPU clock limit, cold A1 → B1 → B2 → A2)

8K context, 400 tok, 3 reps, prose/code/conv/structured reported separately (no composite), no prefill sweep. Flags on all arms:
`--kv int8 --ple-io mapped --prompt-cache 0 --answer-room 0 --max-context 8848 --expert-cache 10240 --vram-elastic
--exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`. Values are means of the two legs per side (tok/s). "sep" = both B legs above ("above")
or below ("below") both A legs.

**DF2 (--spec 8 --dflash2 RadixArk BF16, --max-running 8)**

| workload | c | stream A (cea5baa9) | stream B (stack) | Δ stream | sep | E2E agg A | E2E agg B | Δ E2E | sep |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|
| prose | 1 | 109.64 | 115.73 | +5.55% | above | 70.88 | 73.59 | +3.83% | above |
| prose | 4 | 47.03 | 51.27 | +9.00% | above | 96.64 | 98.31 | +1.73% | above |
| prose | 8 | 30.81 | 31.84 | +3.34% | above | 110.86 | 113.03 | +1.96% | above |
| code | 1 | 106.81 | 113.53 | +6.29% | above | 69.67 | 72.62 | +4.25% | above |
| code | 4 | 50.20 | 50.80 | +1.21% | above | 96.67 | 97.97 | +1.34% | above |
| code | 8 | 31.59 | 32.89 | +4.12% | above | 111.99 | 114.47 | +2.21% | above |
| conv | 1 | 111.64 | 116.09 | +4.00% | above | 71.58 | 73.60 | +2.83% | above |
| conv | 4 | 50.27 | 50.52 | +0.51% | no | 98.66 | 99.39 | +0.74% | above |
| conv | 8 | 30.88 | 32.15 | +4.11% | above | 110.58 | 113.19 | +2.35% | above |
| structured | 1 | 111.30 | 115.08 | +3.39% | above | 71.41 | 73.30 | +2.64% | above |
| structured | 4 | 49.35 | 50.61 | +2.54% | above | 99.03 | 100.31 | +1.30% | above |
| structured | 8 | 30.18 | 31.57 | +4.61% | above | 109.30 | 112.33 | +2.77% | above |

**Plain (--spec 0, --max-running 32)**

| workload | c | stream A (cea5baa9) | stream B (stack) | Δ stream | sep | E2E agg A | E2E agg B | Δ E2E | sep |
|---|---:|---:|---:|---:|:-:|---:|---:|---:|:-:|
| prose | 1 | 71.25 | 71.22 | -0.04% | no | 52.99 | 52.88 | -0.21% | below |
| prose | 4 | 41.37 | 41.48 | +0.27% | no | 92.28 | 91.87 | -0.44% | below |
| prose | 8 | 29.67 | 29.76 | +0.30% | no | 111.08 | 110.67 | -0.37% | below |
| prose | 16 | 19.39 | 19.43 | +0.21% | no | 124.79 | 124.16 | -0.51% | below |
| prose | 32 | 11.79 | 11.78 | -0.13% | no | 134.41 | 133.44 | -0.73% | below |
| code | 1 | 71.28 | 71.32 | +0.06% | no | 53.09 | 52.95 | -0.25% | below |
| code | 4 | 42.64 | 42.48 | -0.36% | below | 93.58 | 92.92 | -0.71% | below |
| code | 8 | 30.66 | 30.54 | -0.39% | below | 112.67 | 111.65 | -0.91% | below |
| code | 16 | 19.98 | 20.00 | +0.10% | no | 126.14 | 125.36 | -0.61% | below |
| code | 32 | 11.98 | 11.97 | -0.08% | no | 135.01 | 134.05 | -0.71% | below |
| conv | 1 | 71.31 | 71.34 | +0.04% | no | 53.03 | 52.91 | -0.23% | below |
| conv | 4 | 41.45 | 41.50 | +0.11% | no | 92.00 | 91.55 | -0.48% | below |
| conv | 8 | 29.83 | 29.84 | +0.02% | no | 111.03 | 110.36 | -0.61% | below |
| conv | 16 | 19.60 | 19.60 | +0.00% | no | 124.83 | 124.02 | -0.65% | below |
| conv | 32 | 11.96 | 11.96 | +0.04% | no | 134.54 | 133.57 | -0.72% | below |
| structured | 1 | 71.24 | 71.25 | +0.01% | no | 53.02 | 52.88 | -0.28% | below |
| structured | 4 | 40.78 | 40.91 | +0.29% | no | 91.34 | 91.11 | -0.26% | no |
| structured | 8 | 29.20 | 29.28 | +0.26% | no | 109.95 | 109.48 | -0.43% | below |
| structured | 16 | 19.54 | 19.56 | +0.10% | no | 124.83 | 124.02 | -0.65% | below |
| structured | 32 | 11.66 | 11.66 | -0.04% | no | 133.75 | 132.65 | -0.83% | below |

**Owner gate (prose/conv >2% separated regression vs cea5baa9): PASS.** No separated regression >2% anywhere.
DF2 gains hold on the new base: c=1 +3.4..+6.3% stream (+2.6..+4.3% E2E), c=8 +3.3..+4.6% stream (+2.0..+2.8% E2E), all separated.
c=4 runs from +0.5% (conv) to +9.0% (prose) stream.
Plain stream is flat (±0.4%). Plain E2E aggregate shows a small, consistent separated −0.2..−0.9% at every c, well inside the 2% gate.
The cause is not identified (both cherry-picked changes target the DF2 verify path); flagged for the independent diff audit, not a blocker.
Internal run saw Plain within ±0.41% for the same delta on RC2.

## Release-gate extras (`harness/longctx_soak.py`, new; one server per arm)

Server: the release default path (no `--spec`/`--drafter`, auto-DF2 dflash2-nvfp4), `--max-context 132096 --max-running 8 --prompt-cache 0
--answer-room 0`, same `--exp`/KV flags, under memguard.sh 2.5/4s/1.0. Thinking off, temperature 0.

**Long-context retrieval:** contexts 16,384 / 65,536 / 130,048 tokens (calibrated: actual 16,379–16,416 / 65,606–65,740 / 130,100–130,179),
2 unique seeded documents per context, 3 neutral "inventory code" needles at depths 0.1 / 0.5 / 0.9, one question asking for all three
codes. A needle passes when its exact 8-character code appears in the reply.

| arm | 16K | 64K | ~127K | total | result |
|---|---|---|---|---|---|
| B stack 829a9755 | 6/6 | 6/6 | 6/6 | 18/18 | PASS |
| A cea5baa9 | 6/6 | 6/6 | 6/6 | 18/18 | PASS |

The first pass (`longsoak/{A,B}/retrieval.log`) found every needle at 16K and 64K on both arms (24/24). It then aborted because the
4K-probe calibration overshot: 64K prompts came out 3.1–3.4% long, and the "128K" prompt was 136,512 tokens, over the 132,096 window (HTTP 400).
The harness now probes each context at 0.9×L and rescales; the rerun (`longsoak/retrieval_rerun/`, order B → A) is the gating result.

**Concurrent soak:** 8 concurrent workers for 900 s, each looping unique ~32K-token documents with 3 needles, a codes-first question plus a short
paragraph (max 400 tok). Gate: 0 errors, 100% needles, 0 looping replies, all prompts within ±3% of 32,768, steady-state throughput drift
(last vs middle third) ≤10%, server alive afterwards.

| arm | requests | errors | needles | loops | prompts out of tol | drift | alive | result |
|---|---:|---:|---|---:|---:|---:|---|---|
| A cea5baa9 (control, first arm) | 78 | 0 | 234/234 | 0 | 0 | +1.28% | yes | PASS |
| B stack 829a9755 | 109 | 0 | 327/327 | 0 | 0 | −2.98% | yes | PASS |

memguard trips 0; min MemAvailable about 48 GiB on both arms.

**Not a speed result:** soak request counts and prefill rates are single unbracketed legs. Prefill speed followed run order, not the binary:
in the first pass, A (first) prefilled at about 2,000–2,400 tok/s and B at about 4,300. In the reversed retrieval rerun, B (first) was the erratic
one (2,374–4,280) and A ran steady at about 4,100–4,360 tok/s, both at the same SM clock (about 2,177 MHz). Prefill is outside this card's scope.

## Notes

- `df2_A1` parsed 164 timed rows instead of 156 (8 calibration rows mixed in), so its engine-side `by_cell` telemetry is empty. The
  speed numbers above come from `receipt.json` (client-side) and are unaffected.
- `drafter_lines` in `leg_summary.json`/`arm_summary.json` come from a cached engine.log path that the serve wrapper reuses (07:58 timestamps), so they are
  stale. The drafter path is proven by the parity legs' own engine logs.
- Receipts sanitized with `tools/release_pipeline.py sanitize --apply`.
