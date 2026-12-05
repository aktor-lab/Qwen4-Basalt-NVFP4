# Internal run: P0 Wave-8 + main DFlash2 champion (`6fea459319`) on RTX PRO 4500 (RTX PRO 4500 box, sm_120)

Collaborators (equal): Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: Tier-1 PARITY PASS (9/9 cells, 9,984/9,984 token IDs). Tier-2 speed on PRO 4500 is NEUTRAL: e2e changes of −0.2% to −0.7% (DFlash2), −1.6% to +0.1% (MTP) and +0.4% to +1.1% (spec0) are all within leg-to-leg spread. This is not a PRO 4500 breakthrough. Archive verdict `CONDITIONAL`: parity-safe and speed-neutral here, so promotion depends on the `RTX 5090 box` (5090, `df2_max_t=40`) and `RTX PRO 6000 box` (PRO 6000, `c=32,64`) results.**

- **Candidate:** `private lab engine` `rebase/qwen4-main-9de6226b-wave8-champion`, commit `6fea45931921c69e71ea48935dcafc3044f28420`, CAS binary SHA-256 `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05` (Tier-0 ptxas gate PASSED, `tier0.json`).
- **Reference:** Wave-8 `6bd4e4148035c62dc48501e44976f39dec952ab3`, portable binary SHA-256 `41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463` (`rtxpro6000:/scratch/work/optbot52/reference-portable/basalt`). Both binaries were copied from RTX PRO 6000 box with zero builds, and their SHA-256 was checked on RTX PRO 4500 box (`SHA256SUMS.txt`).
- **Hardware & fixed recipe:** `RTX PRO 4500 box` RTX PRO 4500 Blackwell 32 GB (sm_120, driver 620.73.04), stock **200.0 W** power limit in every leg, `Qwen4-35B-A3B-NVFP4.basalt`, static expert placement `qwen4exp-40x256.prof --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0` (full/high residency; every parity cell asserts `expert cache 10240 slots`), `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8`, DFlash2 drafter dir `/work/qwen4-basalt/dflash2`. All GPU jobs ran wrapped in `desktop-gpu --timeout`.
- **Drafter matrix:** The queue card asked for `--drafter dflash2` (pack drafter) in addition to an explicit `--dflash2 <dir>`. This pack has no DFlash2 section (`basalt: error: ... has no dflash2 section`), so the pack-only arm cannot run on either binary. Both DFlash2 arms therefore become the explicit `--spec 8 --drafter dflash2 --dflash2 <dir>` arm. The matrix follows internal run on PRO 4500: **dflash2 (explicit dir), mtp, spec0**. Every drafter flag is passed explicitly because the default `--drafter` changed between the two binaries (candidate: dflash2 on one card; reference: mtp).

## Tier-1 exact greedy token-ID parity (`parity_summary.json`, `parity/*/rows.json`)

Each request generates 128 greedy tokens (`temperature=0 seed=42`) with `--max-context 8192`.
- **c=1:** `--deterministic-parity --max-running 1`. The run sends **6 consecutive position-zero requests on the reused solo slot**, in the order conv, struct, prose, code, conv, struct, which exercises `zero_slot`.
- **c=2 / c=8:** held batches. Each server runs **two consecutive batches**, so the second batch reuses the slots. `--deterministic-parity` is omitted for c>1 because it forces batch=0.

| Mode | c=1 | c=2 | c=8 | Result |
| --- | ---: | ---: | ---: | --- |
| `--spec 0` | 768/768 | 512/512 | 2048/2048 | PASS |
| `--spec 8 --drafter dflash2 --dflash2 <dir>` | 768/768 | 512/512 | 2048/2048 | PASS |
| `--spec 8 --drafter mtp` | 768/768 | 512/512 | 2048/2048 | PASS |

**9/9 cells exact (9,984/9,984 IDs).** At c=1, the repeated position-zero requests return identical tokens to the first run (conv#4 == conv#0, struct#5 == struct#1) on both binaries in all three modes.

**Pre-existing observation (identical on the reference, so not a candidate regression):** in held-batch mode, the slot-0 request of the *second* batch on the same server does not reproduce the first batch's slot-0 output. With mtp and dflash2 at c=8 it emits token `2` first and then diverges, and with spec0 at c=2 it diverges at position 50. mtp and spec0 at c=2 also differ between rounds, while dflash2 at c=2 does not. Slots 1–7 are identical across rounds. Both binaries produce exactly the same token sequence in every round, which is why parity holds, so this is long-standing behaviour of batched slot-0 reuse in batch mode. It needs a separate follow-up (this lane did not fix it).

## Tier-2 cold ABBA (`abba_summary.json`, `abba/<mode>_vs_6bd4e414/<leg>/`)

Each mode ran 4 cold server launches in the order `B1(ref) → C1(cand) → C2(cand) → B2(ref)`, using `speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --workloads conv,struct,prose --reps 2 --max-tokens 400 --temperature 0 --nonce-seed abba-v1` with server `--max-context 16384 --max-running 8` (the same harness as internal run). All 108 cells are valid, prompt tokens were calibrated, and the 200.0 W limit held in every leg.

### Client aggregate throughput (mean of legs; e2e tok/s | pure-decode tok/s)

| Mode | c=1 ref → cand (Δ) | c=4 ref → cand (Δ) | c=8 ref → cand (Δ) |
| --- | --- | --- | --- |
| dflash2 | e2e `165.23 → 164.88` (−0.21%) \| dec `259.71 → 260.92` (+0.47%) | e2e `237.99 → 236.79` (−0.50%) \| dec `297.18 → 313.68` (+5.55%*) | e2e `265.24 → 263.31` (−0.73%) \| dec `287.88 → 289.69` (+0.63%) |
| mtp | e2e `147.31 → 147.43` (+0.08%) \| dec `219.76 → 219.81` (+0.02%) | e2e `215.97 → 212.62` (−1.55%) \| dec `301.88 → 273.14` (−9.52%*) | e2e `260.31 → 258.76` (−0.60%) \| dec `306.70 → 295.09` (−3.79%*) |
| spec0 | e2e `133.48 → 134.88` (+1.05%) \| dec `187.96 → 191.28` (+1.77%) | e2e `222.94 → 223.90` (+0.43%) \| dec `277.26 → 282.98` (+2.06%) | e2e `268.12 → 270.78` (+0.99%) \| dec `316.52 → 308.93` (−2.40%*) |

Leg-to-leg spread within a single binary reaches 3.5% (dflash2 c=1 ref legs `162.37 / 168.08`). *As in internal run, client `median_agg_decode_tok_s` at c=4/8 is distorted by TTFT stagger across concurrent streams. Use e2e and the native engine metrics below for the decode rate.

### Native engine telemetry (`wire.log` BDONE, all 78 timed 400-token requests per leg)

| Mode | Acceptance (%) | Tokens / window | Passes / s | Decode-window latency (ms) | Peak board VRAM (MiB) | Power limit |
| --- | --- | --- | --- | --- | --- | ---: |
| dflash2 | `55.30 → 55.20` | `1.210 → 1.209` | `51.05 → 50.73` (−0.62%) | `19.595 → 19.713` (+0.60%) | 26,283–26,442 | 200.0 W |
| mtp | `69.63 → 69.06` | `1.038 → 1.038` | `56.65 → 56.01` (−1.12%) | `17.655 → 17.855` (+1.13%) | 25,760–26,214 | 200.0 W |
| spec0 | n/a | `1.000 → 1.000` | `59.97 → 60.60` (+1.05%) | `16.676 → 16.502` (−1.04%) | 25,139–25,282 | 200.0 W |

## Conclusions

1. **Parity-safe:** the main DFlash2 work rebased onto Wave-8 (`6fea459319`) produces exactly the same greedy token IDs as Wave-8 `6bd4e41480` in spec0, explicit DFlash2 and MTP at c=1/2/8. That includes repeated position-zero requests on a reused solo slot (`zero_slot`) and a second batch on reused batch slots.
2. **No PRO 4500 speed gain at `df2_max_t=8`:** with DFlash2, e2e moves −0.2% / −0.5% / −0.7% at c=1/4/8 and engine window latency +0.6%. MTP is about −1% and spec0 about +1%. All of these are inside run-to-run noise. Nothing reaches +5%, and this is **not a new PRO 4500 champion**.
3. **Promotion depends on the other lanes:** the batched context projection in `9de6226b` should pay off at larger draft widths (`df2_max_t=40` on the 5090) and higher concurrency (c=32/64 on the PRO 6000). The queue card stays open for `RTX 5090 box` and `RTX PRO 6000 box`.

## Files

- `parity_summary.json`, `parity/<binary>_<mode>_c<N>/{cmd.json,rows.json}`: Tier-1 token IDs and commands.
- `abba_summary.json`, `abba/<mode>_vs_6bd4e414/<leg>/{command.txt,receipt.json}`: Tier-2 legs.
- `harness/`: exact scripts used (`run_tier1_parity.py`, `run_abba_leg.sh`, `run_abba_all.sh`, `speed_receipt.py`, `launch_capture.py`, `summarize_abba.py`).
- `SHA256SUMS.txt`, `tier0.json`.
