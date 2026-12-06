# RTX 5090 RC2 high-C fix (dense_tc one_ok SMEM + hc_fused wide lbar, T>=25 gate): cold decode A/B/A (internal run)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators are Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Tier 2 REJECT (regressed).** Candidate `bded1f50` (internal run) passed exact matched-launch greedy parity against RC1 `4e74c440`. Decode regressed at width 32 in both the 8K panel (-3.94%) and the fully resident 2K panel (-3.16%), with baseline A1/A2 spreads under 0.8%. No cell reached +3%, so this is not a +5% breakthrough. The candidate was not promoted to RTX PRO 6000 box.

## Exact greedy parity: PASS

| Mode | Width | Candidate = baseline IDs |
|---|---:|---:|
| spec 0 | 1 | 128/128 |
| spec 0 | 8 | 1,024/1,024 |
| spec 0 | 16 | 2,048/2,048 |
| spec 0 | 32 | 4,096/4,096 |
| spec 0 | 64 | 8,192/8,192 |
| DFlash2 (spec 8) | 1 | 128/128 |

Both builds also matched themselves across two launches: baseline A/A and candidate A/A were each 15,488/15,488 spec-0 IDs. Every round admitted all slots before the first completion, with zero slot waits. DFlash2 accepted 85 drafts on both builds. The baseline offered 141 drafts and the candidate 146. `the internal quality gate --quality-mode exact --parity-first` returned PASS (`gate_pass.json`). The spec-0 cross-width check failed on both builds identically. This is the known slot-0 fixture divergence from internal run, and it is outside this gate.

## Cold decode A/B/A

| Context | Mode | c | A1 (4e74c440) | B (bded1f50) | A2 (4e74c440) | B vs faster A | A1/A2 spread | Residency |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 8192 | plain | 1 | 332.82 | 335.89 | 332.83 | +0.92% | 0.00% | spills |
| 8192 | plain | 8 | 1040.16 | 1017.09 | 1036.23 | -2.22% | 0.38% | spills |
| 8192 | plain | 16 | 1393.98 | 1404.82 | 1406.83 | -0.14% | 0.91% | spills |
| 8192 | plain | 32 | 1666.76 | 1601.02 | 1654.13 | **-3.94%** | 0.76% | spills |
| 8192 | plain | 64 | 1469.98 | 1487.00 | 1469.88 | +1.16% | 0.01% | spills |
| 8192 | DFlash2 | 1 | 634.31 | 643.80 | 634.94 | +1.40% | 0.10% | fully resident |
| 2048 | plain | 32 | 1718.41 | 1664.07 | 1715.39 | **-3.16%** | 0.18% | fully resident |
| 2048 | plain | 64 | 1896.57 | 1876.46 | 1891.05 | -1.06% | 0.29% | fully resident |

The rates are decode tok/s summed across streams. Each cell is the median over the code and structured workloads, with two repetitions each. A stream's rate is its generated tokens after the first token, divided by the time from the first token to the last.

The width-32 regression appears in both workloads at both contexts: 8K code -3.33%, 8K structured -4.55%, 2K code -2.46% and 2K structured -3.86%. The resident 2K panel has no expert eviction, so this is a kernel effect, not residency noise. The most likely cause is the new `a.T >= 25` gate. It routes width-32 decode to `hc_fused_wide_kernel`, which now stages lbar through 100,864 B of dynamic SMEM and so allows only one CTA per SM. This was not confirmed with a profiler. The compiler difference between the two builds could also contribute. At width 64 the change is +1.16% at 8K and -1.06% at 2K. Both are small, and they point in opposite directions.

The 8K c=8 result of -2.22% is not conclusive. Per workload, the two baseline legs differed by 5.2% (code) and 4.4% (structured). The candidate was 0.5% above the slower leg in code and 0.3% above A1 in structured. The c=1 (+0.92%) and DFlash2 c=1 (+1.40%) gains are below the +3% bar.

## Residency

| Arm | Minimum expert slots | Maximum CPU experts per layer |
|---|---:|---:|
| A1 / B / A2 plain 8192 | 9813 / 9835 / 9815 | 4.05 / 3.97 / 4.03 |
| A1 / B / A2 DFlash2 8192 | 10240 | none |
| A1 / B / A2 plain 2048 | 10240 | 0.0 |

The 8K plain arms gave up about 410 to 430 expert slots at the widest width and ran CPU experts, so those cells include eviction noise. The 2K plain and 8K DFlash2 arms kept all 10,240 experts on the GPU.

## Method

- Host RTX 5090 box, RTX 5090 32 GB, sm_120. Parity and the sweep were launched with `the internal benchmark runner run --profile iterate`.
- Binaries came from RTX PRO 6000 box CAS: baseline `72cc3331…` (GCC 13.3, CUDA 13.0.88, Ubuntu 24.04 container) and candidate `d632192c…` (GCC 15.2, CUDA 13.1, host build). Both digests matched before the run (`binaries.sha256`). The candidate needs glibc 2.43, which RTX 5090 box (Debian, glibc 2.41) does not provide. Both builds therefore ran under the same isolated glibc 2.43 loader that internal run used (`runtime.sha256`). As in internal run, the binaries came from different compilers, and compiler-version effects are not separated out.
- Parity used the internal runs 8,192-token BGEN fixture panel (`fixtures.json`): 128 greedy IDs per stream, seed 42, `--kv int8 --ple-io direct --prompt-cache 0 --deterministic-parity`, 10,240 resident experts. The run order was baseline A/A, then candidate against baseline, then candidate A/A, then DFlash2 c=1 (`harness/parity.py`).
- Every arm started a fresh Basalt process, in the order A1, B, A2 for each context and mode. Server flags were `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts`. Plain arms used `--spec 0`. DFlash2 arms used `--spec 8` with `df2_max_t=40`. The engine context caps were 8,704 and 2,560 tokens.
- The bench was `bench/speed_receipt.py --profile iterate` (`harness/`): temperature 0, a 200-token cap, calibrated prompts within 1% of target and nonce seed `hc115-dense118-v1`, shared across arms. The 2K panel used the clipped-padding variant.
- Prefill was not measured, per the owner's policy.
