# Internal run — `MADV_WILLNEED` on the RTX 5060 Ti 16 GB

**REJECT for deployment.** The opt-in startup advice did not deliver a clean ≥5% improvement on first-request latency. Across six cells, median H0 decode rose **3.37%** and warm decode rose **5.73%**. Startup took **15.93%** longer. From process launch, the first token took **3.15%** longer and the last token took **1.21%** longer. The descriptive 95% bootstrap interval for the median launch-to-completion change was **−7.47% to +2.90%** across cells. See the arm-level ranges below and in `abba-summary.json`.

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai) are equal collaborators.

The candidate added `--exp mmap_willneed=1` for single-GPU profiled mmap mode. It asks for the hottest file-backed CPU expert pages absent from the GPU and any resident RAM copy. Each candidate launch issued advice for 1,213 experts covering 2,047 MiB in **0.206–1.075 s**. It rechecks cgroup-aware available RAM against the configured reserve every 32 MiB and caps requested expert bytes at 2 GiB.

Tier 0 reused **115 CUDA objects** with an identical linked CUDA payload and **zero new or increased spills**. The C++-only build took 8.109 s on `RTX PRO 4500 box`. Host tests and `ldd` passed. Tier 1 matched **1,536/1,536** exact greedy IDs at c=4, with 512 IDs each for spec 0, MTP, and DFlash2 at S128 under `--deterministic-parity`. The benchmark completed all **24** launches and **144** warm batches. Every input had 2,048 prompt tokens and zero prefix reuse. Benchmark timing used the ordinary scheduling path.

## ABBA timings

Values are baseline → candidate. The two arm medians use the same chat prompt for H0 and the same panel of six warm batches. H0 TTFT measures from request submission. The last two columns include engine startup. [Setup and build details](SETUP.md)

| Drafter | Streams | Startup s | Hint s | H0 TTFT s | H0 decode tok/s | Warm decode tok/s | Launch to first token s | Launch to completion s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MTP | 1 | 3.75 → 4.22 | 0.00 → 0.29 | 3.82 → 3.78 | 55.13 → 60.28 | 51.66 → 60.73 | 7.57 → 8.00 | 9.87 → 10.11 |
| MTP | 4 | 3.65 → 4.17 | 0.00 → 0.46 | 13.35 → 13.18 | 37.09 → 50.28 | 54.22 → 58.74 | 17.00 → 17.35 | 29.33 → 26.39 |
| MTP | 8 | 3.88 → 5.02 | 0.00 → 0.78 | 25.90 → 25.61 | 49.17 → 52.16 | 55.84 → 57.10 | 29.78 → 30.62 | 49.70 → 49.71 |
| DFlash2 | 1 | 4.97 → 4.42 | 0.00 → 0.23 | 3.66 → 3.55 | 37.26 → 33.72 | 48.84 → 48.96 | 8.63 → 7.96 | 13.24 → 12.59 |
| DFlash2 | 4 | 4.59 → 5.40 | 0.00 → 0.66 | 13.31 → 13.35 | 42.22 → 42.50 | 48.18 → 49.69 | 17.90 → 18.76 | 29.04 → 29.89 |
| DFlash2 | 8 | 4.83 → 5.89 | 0.00 → 0.99 | 26.03 → 26.03 | 41.59 → 40.29 | 59.54 → 68.35 | 30.85 → 31.93 | 54.24 → 55.81 |

## Memory

Peak and low-water measurements across each pair of arms, baseline → candidate.

| Drafter | Streams | Peak engine RSS MiB | Peak cgroup RAM MiB | Min host available MiB | Min GPU 0 free VRAM MiB |
|---|---:|---:|---:|---:|---:|
| MTP | 1 | 17058 → 16973 | 5749 → 2874 | 14465 → 14927 | 11993 → 11993 |
| MTP | 4 | 17348 → 17611 | 7020 → 6637 | 14155 → 14224 | 11551 → 11551 |
| MTP | 8 | 17824 → 17910 | 10810 → 10115 | 13973 → 13511 | 11003 → 11003 |
| DFlash2 | 1 | 16821 → 16874 | 5173 → 3962 | 14682 → 14583 | 11501 → 11501 |
| DFlash2 | 4 | 17830 → 17640 | 7768 → 12060 | 14553 → 13731 | 11011 → 11013 |
| DFlash2 | 8 | 17803 → 17708 | 10205 → 11068 | 13987 → 14411 | 10347 → 10347 |

GPU 0 free VRAM stayed at or above 10,347 MiB. Host available RAM stayed above 13,510 MiB and the root filesystem retained at least 16,497,504,256 bytes free. Engine and cgroup swap stayed at 0 MiB. Host-global swap counters advanced during both versions. Those counters cover the whole host. The last engine exited and GPU 0 returned to 2 MiB used.

## Repeatability and cache state

### What the bracket shows

- The hint did not eliminate the slow first request. The second DFlash2 c=1 candidate launch decoded H0 at 19.18 tok/s and its later chat batches at 56.73 and 58.66 tok/s. All four DFlash2 c=1 H0s generated identical IDs. Its two baseline arms spanned 18.22–56.29 tok/s.
- MTP c=4 was the strongest positive median for launch-to-completion at 29.33 → 26.39 s. The two candidate times were 24.85 and 27.94 s. The latter was only 1.93% faster than the faster baseline at 28.49 s. On the regular, timing-driven path, one candidate H0 differed by two IDs, and only one of six warm batches matched between baseline launches. The c=8 MTP warm path also varied within the baseline. The deterministic Tier 1 checks were exact.
- Every A and B started a new process. Linux `mincore()` sampled the expert mapping before each launch and found a partially resident cache. Shared ZFS ARC counter deltas differed across launches, and they include other host activity. The bracket measures process startup and first requests under those observed cache conditions. A fully cold ARC effect remains unmeasured.

Before launch, 75.89–85.54% of sampled Linux expert pages were resident. All DFlash2 timed batches matched IDs across arms. DFlash2 c=8 warm decode rose 14.78%, with H0 decode down 3.13% and launch-to-completion up 2.88%.

Candidate commit `2c8481f6bdd5900d4ae16a300d39fc69fb17478b` and control `7e145fe3aa5707d58eb8101a3e5d321945d6995c` have their binary digests in `tier0.json` and `drained.txt`. [Summary JSON](abba-summary.json). The raw logs are not published; they record machine-specific paths.
