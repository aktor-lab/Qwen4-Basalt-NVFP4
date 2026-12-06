# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`): Internal run, re-pin gate for expert profile `ac2ea854`

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict: FAIL.** The pass rule requires (b) to be exact, and it is not. The quality side (a) passes.
> - **(a) KL vs the Showdown #1 BF16 reference: pass.** `ac2ea854` is not worse than `2a49b086` on any workload. Pooled KLD is **0.0887 vs 0.0894**, Δ **−0.0007** [95% CI −0.0020, +0.0006].
>   - No prose or conv regression: prose Δ −0.0001 [−0.0039, +0.0037], conv Δ −0.0013 [−0.0042, +0.0014].
>   - Structured is significantly better: Δ −0.0012 [−0.0025, −0.0001].
>   - The Tier-1 KLD increment is negative, so it is well under +0.030.
>   - The PPL ratio of `ac2ea854` against `2a49b086` is **0.998**.
> - **(b) `--deterministic-parity` DF2 vs `--spec 0` inside `ac2ea854`: not exact.** `c=1` and `c=4` match token for token. At `c=8`, using the same launch as the internal run gate, two streams diverge: **3,764/3,974** tokens, 14/16 streams. The two streams are `bgen4` stream 0 at token 245 and `bgen8` stream 0 at token 57.
>   - The divergence repeats bit-for-bit across launches.
>   - In the same session, `2a49b086` stays exact: 3,938/3,938, reproducing internal run.
> - **Follow-up: the `c=8` split is not a near-tie, and it is not caused by the profile.** It is history-dependent state in batch slot 0 of `--serve`, the slot that doubles as the solo session, and **`2a49b086` has it too**. With two `bgen8` rounds in a row, `2a49b086` diverges at token 1 of the second round. The gate's request order simply hides it for `2a49b086`; see §3.
>   - So the failing (b) result is an engine bug that both profiles share. It is not a property of `ac2ea854`.
>   - Recommendation: fix the bug, then re-run (b) on both profiles before re-pinning `ac2ea854`.

Internal run (`RTX 5060 Ti box`), requested in review (Niklas's agent). Release is informed.

## Setup

All hashes were verified on RTX 5060 Ti box before the first launch.

| Component | Value | SHA-256 |
|---|---|---|
| Pack | `Qwen4-35B-A3B-NVFP4.basalt` @ `85d2c8607e`, 46,176,601,478 B | `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` (full re-hash, `logs/pack.sha256.verify`) |
| Engine | Basalt `6278d542` (CAS), 187,317,000 B, `sm_120` | `5ff94f81129f430f66fc1c5dcabb586f1bf0ceb068ec767ceeec31ecc8c74221` |
| Profile A (pinned) | `qwen4exp-40x256.prof`, 40,980 B | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |
| Profile B (candidate) | `qwen4exp-40x256.prof`, 81,940 B | `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b` |
| Drafter | RadixArk `Qwen4-35B-A3B-Dflash2` `model.safetensors`, passed explicitly with `--dflash2 <dir>` | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| KL reference | `bf16-ref-sparse-top1024.tar` (not published) (internal run sparse copy of the Showdown #1 BF16 reference) | `f1fd77ef3ee0e512c7733ecb3db1ad9c147dc68a09c34e6d2119ec5e04e407f9` |

- **Hardware and limits**
  - `RTX 5060 Ti box` only. Each container sees `/dev/nvidia0` and asserts `/dev/nvidia1` is absent, with `CUDA_VISIBLE_DEVICES=0`. GPU 1 was never queried.
  - Stock clocks: power limit 180.00 W = default, no locks, "Applications Clocks Setting" not active.
  - The root disk stayed at ≥ 16.42 GB free (floor 16.0 GB, checked every second).
  - The minimum free VRAM during scoring was 2,661 MiB.
- **Sandbox**: The earlier run's (`harness/run349.sh` is `run337.sh` with paths renamed): rootless Docker `python:3.12-slim`, `--read-only --network=none --memory=15g`, glibc 2.44 overlay.
- **Reference transfer**: the tar was not on RTX 5060 Ti box.
  - It was copied **DGX Spark #4 → RTX 5060 Ti box directly**, after DGX Spark #4 was released on the board (internal run done, 21:04). Nothing went through CPU host.
  - The sha was verified on arrival.

## 1. (b) Exact greedy parity inside `ac2ea854`

Method and prompts follow internal run (`harness/measure349.py`, `gate349.py`):
- `--deterministic-parity` on both arms, DF2 (explicit RadixArk drafter) vs `--spec 0`.
- Profile `ac2ea854`, shipped 16 GB flags.
- Exact 8,192-token prompts, 256 greedy tokens.

| Launch (`--max-running`, slots) | Rounds | Tokens matched | Streams exact | DF2 accepted / offered |
|---|---|---:|---:|---:|
| `c=1` (6300) | solo × 4 | **1,024/1,024** | 4/4 | 653/2,509 |
| `c=4` (6200) | solo × 4 + `bgen4` | **2,048/2,048** | 8/8 | 1,082/3,217 |
| `c=8` (5600), same launch as the internal run gate | solo × 4 + `bgen4` + `bgen8` | **3,764/3,974** | **14/16** | 1,200/3,369 |
| | solo × 4 | 1,024/1,024 | 4/4 | |
| | `bgen4` | 1,013/1,024 | 3/4 (stream 0 splits at token 245) | |
| | `bgen8` | 1,727/1,926 | 7/8 (stream 0 splits at token 57) | |
| **Total** | | **6,836/7,046** | **26/28** | |

"Matched" counts tokens up to the first split.

**Repeats** (`parity/repeats349.json`):

| Comparison (`c=8` launch) | Result |
|---|---|
| `ac2ea854` DF2 vs DF2 repeat | 3,974/3,974 tokens |
| `ac2ea854` `--spec 0` vs `--spec 0` repeat | 3,974/3,974 tokens |
| `ac2ea854` DF2 vs `--spec 0`, second pair | 3,764/3,974 again, same streams and same split tokens |
| `2a49b086` control, same session, DF2 vs `--spec 0` | **3,938/3,938** (16/16), reproducing internal run |

The split is deterministic.

## 2. (a) KL vs the Showdown #1 BF16 reference (internal run metric)

### Method

- **Engine path**: the Showdown #1 / internal run NVFP4 path (`score_pack.py`):
  - raw `basalt --serve`, `--spec 0 --kv fp16`, EOS disabled;
  - one `GEN 1 score=<first row> score_top=0 ppl_t=16` per conversation;
  - full-vocab f32 log-prob rows through `--ppl-out`; the row file restarts past 8 GiB, as in `score_pack.py`.
- **The one necessary change**: the 16 GB card cannot hold all 10,240 experts, so expert residency follows the shipped 16 GB tier:
  - `--mmap-experts --expert-cache 6300 --ple-io direct --vram-reserve-mib 1024 --ram-reserve-mib 6144 --pool-workers 8 --exp a3b_down_stream_min=65`;
  - default resident mode, so cache misses run on the CPU and the profile decides which experts sit in VRAM;
  - engine `6278d542` instead of `d3ddafb4`.
- **Score**: The earlier run's sparse formula (`score_fitq.py --sparse`).
  - KLD = Σ_kept p (log p − log q) + P_tail · log(P_tail / Q_tail), where the kept set is the top-1024 + target ids.
  - Top-1 compares the pack's full-row argmax with the reference argmax.
  - The vectorised implementation was checked against the row loop on the first conversation: max difference 0.
- **Aggregation**: Showdown #1 `harness/compare.py` (sha `68496d5b…`), unchanged.
  - Conversation bootstrap: 2,000 resamples, stratified by workload, seed 0.
  - KLD 95% CI = mean ± 1.96 SE; Δ CIs are paired bootstrap percentiles.
- **Session**: both profiles were scored on RTX 5060 Ti box in one session (34,884 rows, 96 conversations each).
  - 2a49b086: 787 s. ac2ea854: 593 s.
  - Decode expert-cache hit rate: 61.5–61.8% for `2a49b086`, 68.4–73.3% for `ac2ea854`.

### Results

| Workload (rows) | `2a49b086` KLD [95% CI] | top-1 | PPL ratio | `ac2ea854` KLD [95% CI] | top-1 | PPL ratio | **Δ KLD (ac2e − 2a49) [95% CI]** | Δ top-1 |
|---|---|---:|---:|---|---:|---:|---|---:|
| prose (8,890) | 0.1612 [0.1261, 0.1963] | 87.50% | 1.1812 | 0.1612 [0.1263, 0.1960] | 87.62% | 1.1807 | −0.0001 [−0.0039, +0.0037] (−0.0%) | +0.11 pp |
| code (9,216) | 0.0197 [0.0164, 0.0231] | 97.18% | 1.0195 | 0.0196 [0.0163, 0.0230] | 97.24% | 1.0185 | −0.0001 [−0.0008, +0.0005] (−0.6%) | +0.07 pp |
| conv (11,271) | 0.1222 [0.1015, 0.1430] | 90.48% | 1.1312 | 0.1209 [0.1006, 0.1412] | 90.68% | 1.1280 | −0.0013 [−0.0042, +0.0014] (−1.1%) | +0.20 pp |
| structured (5,507) | 0.0229 [0.0126, 0.0332] | 97.58% | 1.0246 | 0.0217 [0.0121, 0.0313] | 97.46% | 1.0231 | **−0.0012 [−0.0025, −0.0001]** (−5.4%) | −0.13 pp |
| **pooled (34,884)** | **0.0894** [0.0776, 0.1012] | **92.61%** | **1.0955** | **0.0887** [0.0770, 0.1004] | **92.70%** | **1.0938** | **−0.0007 [−0.0020, +0.0006]** (−0.8%) | +0.09 pp [−0.07, +0.25] |

- **PPL ratio is vs BF16.**
  - Pack-to-pack, `ac2ea854` / `2a49b086` = exp(ΔNLL) = **0.9984** [0.9962, 1.0005] pooled.
  - Δ NLL per workload: prose −0.0004, code −0.0010, conv −0.0029, structured −0.0015 (all CIs include 0).
- **Reproduction of the internal run row (0.0879): close, but not exact.**
  - RTX 5060 Ti box gives 0.0894 / 92.61% / PPL 1.0955 for `2a49b086`; internal run gave 0.0879 / 92.66% / 1.0929 for the same pack.
  - That is +1.7% pooled (prose +1.1%, code +0.8%, conv +2.3%, structured +3.7%). It is well inside one SE (±0.0060), but larger than the stated sparse under-read (≤0.5% per workload), and it goes the other way.
  - So the 16 GB scoring path does not reproduce the full-residency row bit-for-bit.
  - Likely cause: CPU-computed cache misses on 16 GB versus all experts GPU-resident on the PRO 6000, plus the `6278d542` vs `d3ddafb4` engine. Separating those two would need a full-residency run on a larger card, which was not done here.
  - The profile comparison is unaffected, because both profiles were scored on the same path in the same session.

### Pass rule

| Criterion | Result |
|---|---|
| No worse than `2a49b086` pooled | **pass** (Δ −0.0007, CI includes 0) |
| No prose regression with a CI excluding 0 | **pass** (Δ −0.0001 [−0.0039, +0.0037]) |
| No conv regression with a CI excluding 0 | **pass** (Δ −0.0013 [−0.0042, +0.0014]) |
| Tier-1: KLD increment ≤ 0.030 vs `2a49b086` | **pass** (−0.0007) |
| Tier-1: PPL ratio ≤ 1.05, read as `ac2ea854` vs `2a49b086` | **pass** (0.998) |
| | Read as vs BF16, both profiles fail (1.094 / 1.096). That is a property of the pack, not of the profile: Internal run already has the same pack at 1.093. |
| (b) exact | **FAIL** (`c=8`: 3,764/3,974) |

## 3. Follow-up: why `ac2ea854` leaves the exact path only at `c=8`

The coordinator asked for this after (a). The run variant adds `logprobs=5` to every request (`harness/measure349lp.py`, `split349.py`, `lp2.sh`).

- `logprobs` reads each pick's row as a log-softmax of the raw fp32 head logits, after the forward pass.
- The output ids are identical to the gate runs without `logprobs` in all six checked launches.
- Every A/A repeat is bitwise identical in every logprob.

### 1. The split is not a near-tie

| Split | DF2 arm | `--spec 0` arm | Other rows |
|---|---|---|---|
| `bgen8` stream 0, token 57 | 12 (lp −0.631) over 11046 (−0.876): gap **0.245** | 11046 (−0.521) over 12 (−1.168): gap **0.647** | **All 57 earlier rows differ**, from row 0 on: max \|Δlp\| 0.215 on the pick, 1.73 in the top-5 |
| `bgen4` stream 0, token 245 | gap 0.143 | gap 0.815 | Rows 243–244 differ first |

- The same token's lp moves by **0.54** between arms. That is one to four bf16 steps of the logit, depending on its unknown magnitude, but the whole distribution has shifted.
- The rows were already different 57 tokens earlier. This is not two equal logits rounding apart in a multi-row vs one-row reduction, which is the FITQ class.
- The other 7 streams of the same `bgen8` round are bitwise identical in both arms.

### 2. Only batch slot 0 is affected, and the effect depends on the slot's history, not on the arm or the profile

Stream 0 always sits in slot 0, which the engine logs as "slot 0 on CUDA0 is the solo session". Its prompt is the same as the solo `prose` request. Row 0 of slot 0 (lp of token 332):

| Launch history | Arm | Row 0 after a fresh admission (first batch round) | Row 0 after a previous batch round |
|---|---|---:|---:|
| `ac2ea854`, `bgen8` → `bgen8` | DF2 | −0.373966 (= solo) | −0.373966 |
| | `--spec 0` | −0.373966 | **−0.408235** |
| `ac2ea854`, `bgen4` → `bgen8` | DF2 | −0.373966 | −0.373966 |
| | `--spec 0` | −0.373966 | **−0.408235** |
| `2a49b086`, `bgen8` → `bgen8` | DF2 | −0.432898 (= solo) | −0.432898 |
| | `--spec 0` | −0.432898 | **−0.351512** |
| `2a49b086`, gate order (solo × 4, `bgen4`, `bgen8`) | both | −0.432898 | **−0.351512** in both arms (so they agree, and the gate passes) |

- The first batch round after admission always reproduces the solo row.
- From the second batch round on, slot 0's first row can change. The prefill reports "0 reused", so it should start from scratch.
- Whether a given arm picks up the changed row depends on what that slot ran before. In the gate order, `2a49b086` happens to get it in both arms. `ac2ea854` gets it in only one.
- **`2a49b086` takes the same path.** In the `bgen8` → `bgen8` launches, its second round diverges between DF2 and `--spec 0` at **token 1** of stream 0.
- It is deterministic: identical across repeated launches. No race was seen.
- It is not caused by expert residency or placement:
  - `--deterministic-parity` holds decode residency static;
  - slots 1–7 are unaffected;
  - with the same profile and the same arm, the row changes only with the slot's request history.
- `c=4` is not truly bitwise either. In the `c=4` launch, `bgen4` stream 0 has lp rows 246–255 that differ between arms (max \|Δlp\| 0.028), but the token ids happen not to flip within 256 tokens. That is the same slot-0 stream.

### Verdict and location

- **Verdict: an engine bug, not a near-tie.** Slot 0 carries state from a previous batch round into the next request it admits.
- It is in the hand-off between the solo session and batch slot 0, under `slot0_solo()`. Likely places:
  - `src/program/serve/request_restore.cpp`: the slot-0 restore branch, around lines 123–142 (`if (runtime_.slot0_solo() && !in_slot && … bs[0].cached …)`, `slot_draft_in(0)`) and `solo_draft_back`;
  - `src/program/serve/request_finish.cpp:158`: `live_ok = false` when "the batch windows move the state on". This invalidates only the bookkeeping, not device-side state.
- With `--prompt-cache 0`, nothing is reused at the bookkeeping level, so the state that leaks has to be device-side session state the first prefill reads. Candidates are the GDN or convolution state, or the draft K/V.
- I could not name the exact buffer without instrumenting the engine.
- **Minimal repro**: `--serve --deterministic-parity --max-running 8`, two consecutive 8-stream `BGEN` rounds with the same prompts; compare slot 0's first `BP` row of round 2 with round 1. Prompts are from `harness/measure349lp.py`, plan `b8b8`.

## Follow-ups

1. Fix the slot-0 state hand-off in Basalt `--serve`. Then add a parity test of two consecutive batch rounds to the det-parity gate. The current gate order (solo × 4, `bgen4`, `bgen8`) can hide it, as it does for `2a49b086`.
2. After the fix, re-run (b) on both profiles. The (a) result already supports `ac2ea854` (quality equal or better, and +20..+54% decode in internal run).
3. To settle why the 16 GB scoring path reads +1.7% vs the internal run row, score `2a49b086` with full residency on a ≥ 48 GB card with engine `6278d542`. That isolates the engine version from the 16 GB CPU-miss residency.

## Files

- `quality/`
  - `P2a49/` and `Pac2e/`: `per_row.npz`, `score_summary.json`, engine and docker commands;
  - `compare349.json`: `compare.py` output;
  - `analysis349.json`: table and pass-rule checks;
  - `sparse_meta.json`.
- `parity/`
  - `parity349.json`: the (b) counts;
  - `repeats349.json`: A/A repeats and the `2a49b086` control.
- `followup/split349.json`: split rows, gaps and per-row lp differences.
- `harness/`
  - internal run-derived: `run349.sh`, `measure349.py`, `gate349.py`, `parity349.py`, `repeats349.py`;
  - KL: `score349.py`, `analyze349.py`, `compare.py`;
  - follow-up: `measure349lp.py`, `run349lp.sh`, `lp2.sh`, `split349.py`.
- `logs/`
  - gate JSON with output ids;
  - follow-up JSON with logprobs;
  - engine, GPU, RAM and root-disk logs;
  - clocks;
  - pack re-hash.
- `provenance.json`: all hashes, lease, clocks and the reference transfer.
