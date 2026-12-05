# RTX 5090 32 GB (`RTX 5090 box`, `sm_120`): Qwen4 RC1 unified (`4e74c440`) vs `1a4c7f07`

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **RTX 5090 32 GB verdict: KEEP (RC1 qualifies on this card). Parity is clean, speed is neutral, and nothing regressed. It is not a `>=+5%` breakthrough and not a new card champion.**
> - **Tier-1 exact greedy parity (`--deterministic-parity`, full residency `--expert-cache 10240`)**: **PASS**.
>   - At `c=1`, RC cold A/A and RC vs `1a4c7f07` both match **1280/1280** token IDs in `--spec 0`, `--spec 8 --drafter mtp` and `--spec 8 --dflash2 <NVFP4 dir>`. Every spec-8 run also matches the RC `spec0` oracle, and `zero_slot` reuse passes 5/5 per mode. Each sequence includes two calibrated 32768-token int8 QSA prompts.
>   - **Real `c=4` BGEN** (slots 0–3 submitted in order, `more=1` on the first three): RC cold A/A matches **1024/1024**, and so does RC vs the RC `spec0` IDs, in `spec0`, MTP and external DFlash2. All four slots overlap in both rounds. Round-group (first-fit) histograms are nonzero and identical on A/A: `1 groups x128`, `x78` and `x59`.
>   - Drafts were observed on every spec-8 arm. Zero CPU expert misses: 100% VRAM placement, 0 GiB RAM/SSD, 0 offloaded experts.
> - **Cold ABBA 8K decode (`base/RC/RC/base`, `c=1,4,8`, DFlash2 `df2_max_t=40,df2_solo_policy=0`)**: aggregate E2E is **−0.54% / −0.25% / −0.18%**. Acceptance and kept tokens per window are identical, and ms/window is within +0.1–0.4%. All of this is within run-to-run noise.
> - **Cold ABBA long prefill (`c=1`, `--max-tokens 1`)**: engine prompt processing is **+0.05% at 32K** (18348 → 18358 tok/s) and **0.00% at 131K** (17771 → 17770 tok/s). TTFT is identical. **131072 fits** in 32 GB with a 22,820 MiB peak (9,787 MiB free).

Queue item: Internal run (`RTX 5090 box`, worker `rtx5090-5090-rc1-unified-4e74c440`, `lease_epoch=29`, card `queue/basalt-sm120/000-release-qwen4-rc1-unified-sm120.json`).

## Binaries and fixed setup

| Role | Repo / branch / commit | Binary SHA-256 (verified on `RTX 5090 box`) |
|---|---|---|
| RC (`C`) | `private lab engine` `release/qwen4-rc1-unified` `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| Baseline (`B`) | `1a4c7f073aabe5f684a9faf156c2b479f0999675` (internal run KEEP; already cached on `RTX 5090 box`) | `0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be` |

- **RC contents** (5 commits ahead of `1a4c7f07`, 0 behind):
  - `2d9a6600` ports the A3B expert width fixes and the device-planned tail.
  - `9d5fbcdc` allows matched-window MoE planner comparisons.
  - `3dab9449` adds a test comparing the A3B tail with an independent host plan.
  - `1fc11cdf` keeps pinned A3B misses on the CPU across batch widths.
  - `4e74c440` fixes round grouping for batched parity runs.
- **No builds on `RTX 5090 box`.** The RC came from CAS `rtxpro6000:/scratch/cas/72cc3331…/basalt` over `RTX PRO 6000 box → RTX PRO 4500 box → RTX 5090 box` and was SHA-256 verified on arrival. The baseline was the internal run copy, re-verified. Tier-0 (`tier0.json`, RTX PRO 6000 box) passed with byte-identical stack, spill and shared-memory records against the parent.
- **Hardware**: `RTX 5090 box` (`forge`), NVIDIA GeForce RTX 5090 32 GB (`sm_120`). The power limit was **450.0 W** on every arm (`board.csv`).
- **Pinned across arms**:
  - Model, drafter and profile: `<models>/Qwen4-35B-A3B-NVFP4.basalt`, the external NVFP4 DFlash2 drafter `<models>/RadixArk--Qwen4-35B-A3B-Dflash2`, and expert profile `qwen4exp-40x256.prof`.
  - The same serve layer (`src-rebase1263`) and `speed_receipt.py`, with the same fixtures, fixture order, nonce seed (`abba-v1`), seed 42 and token counts.
- **Common flags**: `--kv int8 --prompt-cache 0 --answer-room 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --ple-io direct --expert-cache 10240 --resident-experts --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0`.
- **Expert placement**: all 10,240 slots resident (16.9 GiB, 100% VRAM, 0 GiB RAM, 0 GiB SSD) with 0 swaps. The engine logs `the device-planned MoE tail is off: every expert is resident`, so the RC's new A3B tail and CPU-miss paths are not active at full residency on this card.

## 1. Tier-1 exact greedy parity

`harness/tier1_parity.py`, 128 greedy tokens per request.

**c=1** (`--max-running 1 --max-context 34816`). There is one reused solo slot, and the sequence is `conv, struct, prose, code, 32k, conv, struct, prose, code, 32k` (10 × 128 = 1280 tokens). `32k` is exactly 32768 chat-templated tokens (`fixtures/32k.ids`, the same file as internal run). Order per mode: RC `rc-a`, RC `rc-b` (cold A/A), then baseline.

| Mode | RC cold A/A | RC vs `1a4c7f07` | RC vs RC `spec0` oracle | `zero_slot` reuse | Drafts accepted / offered | Verdict |
|---|---|---:|---|---|---:|---|
| `--spec 0` | 1280/1280 | **1280 / 1280** | (oracle) | 5/5 | — | **PASS** |
| `--spec 8 --drafter mtp` | 1280/1280 | **1280 / 1280** | 1280/1280 | 5/5 | 748 / 3794 | **PASS** |
| `--spec 8 --dflash2 <NVFP4 dir>` | 1280/1280 | **1280 / 1280** | 1280/1280 | 5/5 | 902 / 2828 | **PASS** |
| `--spec 8 --drafter dflash2` | — | — | — | — | — | N/A: `.basalt has no dflash2 section` |
| `--spec 8 --drafter dflash2-nvfp4` | — | — | — | — | — | N/A: `.basalt has no dflash2 section (--drafter dflash2-nvfp4; or --dflash2 <dir>)` |

The pinned pack has no internal DFlash2 section, so the engine refuses `--drafter dflash2` and `--drafter dflash2-nvfp4` at start. That is expected for this pack and is not a parity failure. The NVFP4 DFlash2 path runs through the explicit `--dflash2 <dir>` arm.

**c=4 real BGEN** (`--max-running 4 --max-context 16384`). Slots 0–3 (`conv, struct, prose, code`) are submitted in order with `more=1` on the first three commands. That is done for two rounds on the same slots: 8 × 128 = 1024 tokens per session.

| Mode | RC cold A/A | RC vs RC `c=1 spec0` IDs | Slot overlap (all 4 admitted before first BDONE) | Round-group (first-fit) histogram, rc-a = rc-b | Drafts (BDONE) | Verdict |
|---|---:|---:|---|---|---:|---|
| `--spec 0` | 1024/1024 | **1024 / 1024** | yes / yes (both rounds) | `1 groups x128` (nonzero, identical) | — | **PASS** |
| `--spec 8 --drafter mtp` | 1024/1024 | **1024 / 1024** | yes / yes | `1 groups x78` (nonzero, identical) | 460 / 562 | **PASS** |
| `--spec 8 --dflash2 <NVFP4 dir>` | 1024/1024 | **1024 / 1024** | yes / yes | `1 groups x59` (nonzero, identical) | 653 / 976 | **PASS** |

The baseline `1a4c7f07` cannot serve this arm. With `--max-running 4 --deterministic-parity` it answers `ERR BGEN: no such free slot (--batch 0) or a bad max_new`, which is the batched parity round-grouping path that RC commit `4e74c440` fixes. The card requires RC `c=4` parity against the RC `spec0` IDs, and that passes. The `c=4` batched IDs also equal the `c=1` solo IDs bit for bit.

CPU expert misses: every BDONE line reports 0 offloaded experts. Every session logs `experts live in VRAM 16.9 GiB (100%) … RAM 0.0 GiB … SSD 0.0 GiB` and `spill_experts=0`.

Overall Tier-1: **PASS** (`parity/summary.json`).

## 2. Cold ABBA 8K decode (`B1/C1/C2/B2`, `c=1,4,8`)

These legs used `speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --max-tokens 400 --temperature 0 --reps 3 --workloads code,prose,structured`.
- Production scheduling: `--max-context 16384 --max-running 8 --spec 8 --dflash2 <NVFP4 dir>`.
- Prompt tokens were 8225–8236 on every leg.
- `speed_receipt.py` was patched only to keep the per-rep values (`cells[].reps`). **Cold** is rep 0 of each cell; **warm-steady** is the mean of reps 1–2.
- Acceptance, `dl` (kept tokens per window), ms/window and passes/s come from the server's per-request `done` telemetry for the 117 `tg=400` requests per leg, split by concurrency block.

| Conc. | Metric (mean of 3 workloads) | B1 | C1 | C2 | B2 | Base | RC | Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Aggregate E2E tok/s (median) | 346.5 | 343.8 | 342.4 | 343.5 | 344.96 | 343.09 | −0.54% |
| 1 | Aggregate E2E, cold / warm-steady | 343.6 / 345.9 | 342.6 / 343.7 | 342.0 / 343.2 | 344.6 / 343.3 | 344.1 / 344.6 | 342.3 / 343.5 | −0.52% / −0.32% |
| 1 | Decode tok/s (stream), median | 582.2 | 577.0 | 574.8 | 578.1 | 580.1 | 575.9 | −0.72% |
| 1 | Decode tok/s, cold / warm-steady | 574.9 / 580.9 | 571.4 / 578.8 | 571.0 / 577.6 | 577.6 / 577.9 | 576.3 / 579.4 | 571.2 / 578.2 | −0.88% / −0.22% |
| 1 | TTFT s (cold / warm) | 0.465 / 0.468 | 0.467 / 0.473 | 0.468 / 0.473 | 0.466 / 0.473 | 0.466 / 0.471 | 0.468 / 0.473 | +0.4% |
| 1 | Prompt processing (prompt/TTFT tok/s) | 17617 | 17429 | 17401 | 17417 | 17517 | 17415 | −0.58% |
| 1 | Acceptance / kept tokens per window | 58.2% / 2.811 | 58.2% / 2.833 | 58.4% / 2.800 | 58.3% / 2.844 | 58.3% / 2.827 | 58.3% / 2.817 | flat |
| 1 | ms/window / passes/s | 4.902 / 204.0 | 4.965 / 201.4 | 4.924 / 203.1 | 4.978 / 200.9 | 4.940 / 202.5 | 4.944 / 202.3 | +0.08% / −0.10% |
| 4 | Aggregate E2E tok/s (median) | 452.1 | 451.2 | 450.1 | 451.4 | 451.79 | 450.67 | −0.25% |
| 4 | Aggregate E2E, cold / warm-steady | 447.4 / 454.0 | 445.2 / 452.8 | 445.3 / 451.2 | 443.6 / 451.9 | 445.5 / 452.9 | 445.3 / 452.0 | −0.06% / −0.20% |
| 4 | Server per-stream decode tok/s | 183.4 | 183.1 | 182.2 | 183.2 | 183.3 | 182.7 | −0.35% |
| 4 | TTFT s (median) | 1.844 | 1.845 | 1.853 | 1.693 | 1.768 | 1.849 | +4.6%* |
| 4 | Acceptance / kept tokens per window | 61.3% / 2.753 | 61.1% / 2.753 | 61.3% / 2.753 | 61.1% / 2.756 | 61.2% / 2.755 | 61.2% / 2.753 | flat |
| 4 | ms/window / passes/s per stream | 15.01 / 66.6 | 15.04 / 66.5 | 15.11 / 66.2 | 15.05 / 66.5 | 15.03 / 66.5 | 15.07 / 66.4 | +0.3% / −0.3% |
| 8 | Aggregate E2E tok/s (median) | 495.8 | 494.5 | 494.0 | 494.4 | 495.13 | 494.26 | −0.18% |
| 8 | Aggregate E2E, cold / warm-steady | 493.8 / 496.7 | 492.9 / 495.0 | 492.3 / 494.6 | 492.4 / 494.7 | 493.1 / 495.7 | 492.6 / 494.8 | −0.11% / −0.18% |
| 8 | Server per-stream decode tok/s | 102.0 | 101.5 | 101.5 | 101.7 | 101.9 | 101.5 | −0.38% |
| 8 | TTFT s (median) | 3.677 | 3.687 | 3.690 | 3.691 | 3.684 | 3.688 | +0.1% |
| 8 | Acceptance / kept tokens per window | 65.3% / 2.638 | 65.2% / 2.638 | 65.2% / 2.638 | 65.2% / 2.636 | 65.2% / 2.637 | 65.2% / 2.638 | flat |
| 8 | ms/window / passes/s per stream | 25.87 / 38.7 | 26.00 / 38.5 | 25.99 / 38.5 | 25.91 / 38.6 | 25.89 / 38.6 | 26.00 / 38.5 | +0.4% / −0.4% |
| all | Peak VRAM / min free VRAM / power limit | 23,218 / 9,389 MiB | 23,220 / 9,387 | 23,222 / 9,385 | 23,218 / 9,389 | 450 W | 450 W | 0 |

\* The `c=4` TTFT delta comes from leg B2 alone: 1.693 s against 1.844–1.853 s on B1, C1 and C2. It is a staggered-admission timing artifact. B1 vs the mean of C is +0.3%. The client `median_agg_decode_tok_s` values (for example 520.6 / 723.4 / 518.4 / 596.5 at `c=4`) show the same spiky client-side artifact documented in internal runs. They are kept in `speed/summary-9b3db1.json` but are not used for the verdict. Aggregate E2E and server telemetry are the reliable throughput metrics.

**Fallbacks**: none. The only server warnings on all 8 legs were `the device-planned MoE tail is off: every expert is resident` (expected at full residency) and one `max tokens reached while thinking` for the warmup/sanity prompt.

**Decode reading.** The `c=1` decode median is −0.72%, with both RC legs below both baseline legs on the median. Warm-steady decode is −0.22% and overlaps (C1 578.8 > B2 577.9). Acceptance, `dl` and ms/window are identical within 0.1%. That is inside the ±1% band seen between B1 and B2 (582.2 vs 578.1), so it is not a reproducible regression. The RC's code changes are inactive at full residency, which also points to noise.

## 3. Cold ABBA long prefill (`B1/C1/C2/B2`, `c=1`, `--max-tokens 1`)

These legs used `speed_receipt.py --calibrate-prompts --contexts 32768,131072 --concurrency 1 --max-tokens 1 --reps 3`.
- Server settings: `--max-context 135168 --max-running 1`, with the same spec-8 external DFlash2 setting.
- Prompt tokens were 32799/32843/32810 and 131080/131070/131037 on all four legs.

| Context | Metric | B1 | C1 | C2 | B2 | Base | RC | Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32768 | Engine pp tok/s (server log median) | 18345.0 | 18360.5 | 18355.5 | 18351.0 | 18348.0 | 18358.0 | +0.05% |
| 32768 | TTFT s, cold / warm-steady | 1.794 / 1.795 | 1.793 / 1.794 | 1.794 / 1.794 | 1.794 / 1.794 | 1.794 / 1.794 | 1.793 / 1.794 | −0.06% / 0.00% |
| 32768 | Prompt tokens / TTFT | 18285 | 18299 | 18290 | 18291 | 18288 | 18294 | +0.03% |
| 131072 | Engine pp tok/s (server log median) | 17779.5 | 17773.0 | 17767.5 | 17762.0 | 17770.8 | 17770.3 | 0.00% |
| 131072 | TTFT s, cold / warm-steady | 7.379 / 7.383 | 7.385 / 7.386 | 7.383 / 7.387 | 7.389 / 7.388 | 7.384 / 7.386 | 7.384 / 7.386 | 0.00% |
| 131072 | Prompt tokens / TTFT | 17755 | 17745 | 17744 | 17738 | 17747 | 17744 | −0.01% |
| all | Peak VRAM / min free VRAM / power | 22,820 / 9,787 MiB | 22,820 / 9,787 | 22,820 / 9,787 | 22,820 / 9,787 | 450 W | 450 W | 0 |

## Breakthrough assessment

There is **no `>=+5%` parity-clean breakthrough on RTX 5090, and no new card champion.** RC1 unified is bit-identical to `1a4c7f07` in every full-residency mode tested at `c=1`, including two 32K int8 QSA prompts per sequence. Its batched deterministic parity path works at `c=4` on real overlapping BGEN slots, which `1a4c7f07` could not run. Speed is flat at 8K `c=1/4/8` and at 32K/131K prefill. The RC's functional changes (A3B expert width, device-planned tail, pinned CPU misses, batched-parity round grouping) target partial-residency and 16 GB cards. On a fully resident 32 GB RTX 5090 they leave decode and prefill unchanged, as expected. **RC1 is qualified for RTX 5090 (KEEP).** Release Bot and Home Chat should treat this as a clean qualification, not a speed headline.

The queue card stays open for `RTX PRO 6000 box` (PRO 6000), `RTX 5060 Ti box` (RTX 5060 Ti S128) and `RTX PRO 4500 box` (PRO 4500).

## Files

- `parity/summary.json`, `parity/run.log` (`run1.log` is the first pass, which stopped when the baseline refused `c=4` BGEN before that arm was made baseline-optional), and `parity/{rc-a,rc-b,base}-c{1,4}-{spec0,mtp,dflash2_ext}/{cmd.json,rows.json,wire.log,engine.log,board.csv}`. These hold the Tier-1 token IDs, wire protocol and engine logs.
- `fixtures/32k.ids`: the calibrated 32768-token parity prompt.
- `speed/summary-9b3db1.json`: ABBA aggregates (cold and warm-steady, server telemetry, VRAM, power, fallbacks).
- `speed/{dec,pf}-{B1,C1,C2,B2}/`: `command.txt`, `receipt.json` (with per-rep values), `server.log`, `board.csv`, `harness.log`, `sanity.json` and `vram_end.txt`.
- `harness/`: `tier1_parity.py`, `run_leg.sh`, `run_all.sh`, `aggregate.py` and the patched `speed_receipt.py`.
- `binaries.sha256` and `tier0.json`.
