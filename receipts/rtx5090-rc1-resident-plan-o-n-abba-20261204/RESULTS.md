# RTX 5090 RC1 O(n) resident planner: cold decode A/B/A (internal run)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators are Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Tier 2 REJECT (neutral).** The candidate `849ba39e` resident planner was within the baseline's run-to-run noise in every decode and concurrency cell. No cell reached +3%, and the result is not a +5% breakthrough. The candidate was not added to the RTX PRO 6000 box promotion queue.

Correctness was not re-run here. Internal run already showed exact matched-build greedy parity for these same two binaries: 16,512/16,512 IDs for spec0 at c=1/8/16/32/64, and 2,176/2,176 IDs for DFlash2 at c=1/8. See `../rtx5090-rc1-resident-plan-o-n-20261204/`.

| Context | Mode | c | A1 (4e74c440) | B (849ba39e) | A2 (4e74c440) | B vs faster A | A1/A2 spread | Residency |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 8192 | plain | 1 | 333.22 | 331.38 | 332.54 | -0.55% | 0.20% | spills (see below) |
| 8192 | plain | 8 | 1064.91 | 1058.11 | 1106.24 | -4.35% | 3.74% | spills |
| 8192 | plain | 16 | 1430.75 | 1422.54 | 1401.88 | -0.57% | 2.02% | spills |
| 8192 | plain | 32 | 1673.64 | 1666.08 | 1671.61 | -0.45% | 0.12% | spills |
| 8192 | plain | 64 | 1501.49 | 1488.38 | 1488.28 | -0.87% | 0.88% | spills |
| 8192 | DFlash2 | 1 | 631.07 | 635.12 | 638.63 | -0.55% | 1.18% | fully resident |
| 2048 | plain | 32 | 1721.86 | 1734.12 | 1721.12 | +0.71% | 0.04% | fully resident |
| 2048 | plain | 64 | 1925.08 | 1939.50 | 1897.92 | +0.75% | 1.41% | fully resident |

The rates are decode tok/s summed across streams. Each cell is the median over the code and structured workloads, with two repetitions each. A stream's rate is its generated tokens after the first token, divided by the time from the first token to the last. The batch-span rate is in the per-arm JSON. It depends on how staggered the first tokens are and was not used for the verdict.

The 8K c=8 drop of -4.35% comes from a fast closing baseline. The two baseline legs differed by 3.74% at that cell, and the candidate was 0.64% below A1. The 8K c=1, c=32 and c=64 cells had baseline spreads below 1%, and the candidate fell by 0.45% to 0.87% there. The fully resident 2K c=32 and c=64 cells improved by +0.71% and +0.75%. That is the size of the baseline noise at 2K c=64 and well below the +3% Tier-2 bar.

## Residency

| Arm | Minimum expert slots | Maximum CPU experts per layer | Peak VRAM (MiB, 200 ms board) |
|---|---:|---:|---:|
| A1-plain-8192 | 9813 | 4.77 | 31086 |
| B-plain-8192 | 9811 | 4.13 | 31088 |
| A2-plain-8192 | 9811 | 4.13 | 31088 |
| A1/B/A2-df2-8192 | 10240 | none | 21328 |
| A1-plain-2048 | 10240 | 0.0 | 26512 |
| B-plain-2048 | 10240 | 0.0 | 26512 |
| A2-plain-2048 | 10240 | 0.0 | 26522 |

Every 8K plain arm gave up about 430 expert slots at its widest width and ran CPU experts, so those cells include eviction noise. The 2K plain and 8K DFlash2 arms kept all 10,240 experts on the GPU with zero CPU expert work. The resident 2K bracket therefore isolates planner speed at c=32 and c=64, and it is neutral.

Accepted DFlash2 drafts were 560/885 (A1), 566/904 (B) and 566/902 (A2). These totals include calibration and sanity requests.

## Method

- Host RTX 5090 box, RTX 5090 32 GB, sm_120. The sweep was launched with `the internal benchmark runner run --profile iterate`.
- Binaries are the pre-staged CAS builds that internal run cached on RTX 5090 box. Their SHA-256 digests matched before the run (`binaries.sha256`). Both run natively; both were built with GCC 13.3 and CUDA 13.0.88 for sm_120a.
- Each arm started a fresh Basalt process. Each context and mode ran in the order A1, B, A2. Server flags were `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts`. Plain arms used `--spec 0`, and the DFlash2 arms used `--spec 8` with `df2_max_t=40`. Engine context caps were 8,704 and 2,560 tokens (`server-command-A1-plain-8192.txt`).
- The bench used the internal run copy of `bench/speed_receipt.py` (`harness/`): `--profile iterate`, temperature 0, a 200-token cap, calibrated prompts within 1% of target, and nonce seed `resplan-abba-v1`, shared across arms. The 2K panel used the variant with clipped padding (`harness/speed_receipt_2k.py`).
- Prefill was not measured or evaluated, per the owner's policy.
