# RTX 5090 RC1 dense/shared wide-M decode gate

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators are Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Tier 2 REJECT.** Wide concurrency fell at 8K, and the resident 2K bracket did not recover a gain. The supplied binaries did not establish a +5% breakthrough. The candidate stayed off the RTX PRO 6000 box promotion queue.

**Matched-build exact greedy parity PASS.**

| Mode | Width | Matching IDs |
|---|---:|---:|
| spec0 | 1 | 128/128 |
| spec0 | 8 | 1,024/1,024 |
| spec0 | 16 | 2,048/2,048 |
| spec0 | 32 | 4,096/4,096 |
| spec0 | 64 | 8,192/8,192 |
| df2 | 1 | 128/128 |

DFlash2 accepted 85/142 drafts on the baseline and 85/142 on the candidate.

| Context | Mode | c | A1 | Candidate | A2 | Change vs faster baseline |
|---:|---|---:|---:|---:|---:|---:|
| 8192 | plain | 1 | 332.99 | 335.63 | 332.91 | +0.80% |
| 8192 | plain | 8 | 1044.99 | 1036.32 | 1047.65 | -1.08% |
| 8192 | plain | 16 | 1429.06 | 1392.50 | 1447.78 | -3.82% |
| 8192 | plain | 32 | 1692.02 | 1625.71 | 1707.56 | -4.79% |
| 8192 | plain | 64 | 1506.38 | 1478.45 | 1512.88 | -2.28% |
| 8192 | df2 | 1 | 645.56 | 643.88 | 644.96 | -0.26% |
| 2048 | plain | 32 | 1715.72 | 1655.33 | 1720.93 | -3.81% |
| 2048 | plain | 64 | 1911.30 | 1803.65 | 1910.42 | -5.63% |

Rates sum the decode tok/s of each stream, then take the median across code and structured workloads with two repetitions each. Each stream uses generated tokens after the first token divided by the time from the first to last token. The individual receipts also include the batch-span rate, which is sensitive to staggered first-token delivery. The comparison uses the faster of A1 and A2.

| Arm | Minimum expert slots | Maximum CPU experts per layer | Peak VRAM (MiB) |
|---|---:|---:|---:|
| A1-df2-8192 | 10240 | None | 21328 |
| A1-plain-2048 | 10240 | 0.0 | 26522 |
| A1-plain-8192 | 9811 | 3.88 | 31088 |
| A2-df2-8192 | 10240 | None | 21328 |
| A2-plain-2048 | 10240 | 0.0 | 26520 |
| A2-plain-8192 | 9813 | 3.68 | 31050 |
| B-df2-8192 | 10240 | None | 21328 |
| B-plain-2048 | 10240 | 0.0 | 26494 |
| B-plain-8192 | 9821 | 3.92 | 31086 |

Baseline `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, candidate `5e7b1b1438057bb9fad0088d0aadbc05176e4e02`. Both CAS digests matched before testing. The candidate’s native launch required glibc 2.43. Both builds were rerun under the same isolated glibc 2.43 loader and shared libraries.

Parity used the internal run 8,192-token fixture panel with 128 greedy IDs per stream, static decode residency, int8 KV, direct PLE and zero prompt cache. Width and slot were held fixed within each build comparison. The previously documented cross-width slot-0 divergence was outside this gate.

Timed arms started a fresh Basalt process for each configuration. They used `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0`, requested 10,240 resident experts, and ran at temperature zero with a 200-token cap. Plain decode used `--spec 0`. Solo DFlash2 used `--spec 8` and `df2_max_t=40`. Engine context caps were 8,704 and 2,560 tokens for the 8K and 2K panels. Prompt calibration required every stream to be within 1% of its target. The same per-stream nonces were used across builds.

The initial 2K bracket exceeded the prompt-length guard by up to 4.05% from target. The reported 2K bracket was rerun from A1 with clipped padding and calibrated lengths that exclude the task suffix. The candidate engine log rotated at launch. Its complete new log was recovered before resuming the closing baseline arm.

The supplied CAS builds used GCC 13.3 for the baseline and GCC 15.2 for the candidate. Their CUDA architecture flags matched. The candidate passed the scoped projection `ptxas` gate. Its CAS manifest records a failed whole-binary wrapper gate and deferred CPU tests. These measurements compare the supplied binaries, with compiler-version effects unresolved.
