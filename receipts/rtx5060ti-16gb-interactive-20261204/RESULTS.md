# RTX 5060 Ti 16 GB interactive and concurrent decode

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)

Pinned engine `9e738488`, stock 180 W, INT8 device KV, direct PLE I/O and memory-mapped experts. Each row uses fresh engine processes and exact native token-ID prompts. The code, technical prose and structured prompts use the speed receipt workload text. Concurrent streams use different rotations of the context filler. Decode is the sum of per-stream first-to-last-token rates. TTFT is the median across streams, then across launches. Prefill divides actual tokens read by the sum of engine prompt times.

| Input tokens | Streams | Spec | Expert slots | Workload | Cold runs | Decode tok/s | TTFT s | Prefill tok/s | Accepted % | Peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | 1 | 0 | 7000 | extended-code | 2 | 70.90 | 2.38 | 3484 | — | 14454 |
| 8192 | 1 | 0 | 7000 | extended-prose | 2 | 71.70 | 2.32 | 3574 | — | 14454 |
| 8192 | 1 | 0 | 7000 | structured | 2 | 73.74 | 2.36 | 3512 | — | 14454 |
| 8192 | 1 | 0 | 7000 | technical-prose | 2 | 70.10 | 2.41 | 3456 | — | 14454 |
| 8192 | 1 | 8 | 6400 | code | 2 | 115.35 | 2.47 | 3418 | 85.8 | 13896 |
| 8192 | 1 | 8 | 6400 | extended-code | 1 | 142.69 | 2.44 | 3462 | 91.9 | 13896 |
| 8192 | 1 | 8 | 6400 | structured | 2 | 128.79 | 2.44 | 3460 | 88.5 | 13896 |
| 8192 | 1 | 8 | 6400 | technical-prose | 1 | 82.36 | 2.60 | 3242 | 65.9 | 13896 |
| 8192 | 4 | 0 | 6800 | code | 2 | 117.64 | 8.29 | 3996 | — | 14680 |
| 8192 | 4 | 0 | 6800 | structured | 2 | 123.59 | 8.27 | 4005 | — | 14680 |
| 8192 | 4 | 0 | 6800 | technical-prose | 2 | 113.42 | 8.27 | 4005 | — | 14680 |
| 8192 | 4 | 8 | 5600 | code | 2 | 128.88 | 8.72 | 3813 | 92.7 | 13124 |
| 8192 | 4 | 8 | 5600 | structured | 2 | 135.88 | 8.54 | 3893 | 88.3 | 13128 |
| 8192 | 4 | 8 | 5600 | technical-prose | 2 | 129.46 | 8.64 | 3849 | 91.9 | 13128 |
| 32768 | 1 | 0 | 7000 | code | 2 | 70.35 | 7.97 | 4134 | — | 14726 |
| 32768 | 1 | 0 | 7000 | extended-prose | 2 | 70.38 | 7.86 | 4187 | — | 14726 |
| 32768 | 1 | 0 | 7000 | structured | 2 | 73.16 | 7.88 | 4177 | — | 14726 |
| 32768 | 1 | 8 | 6000 | code | 2 | 139.20 | 8.39 | 3951 | 96.9 | 13602 |
| 32768 | 1 | 8 | 6000 | extended-prose | 1 | 82.61 | 8.10 | 4086 | 66.6 | 13602 |
| 32768 | 1 | 8 | 6000 | structured | 2 | 101.60 | 8.06 | 4104 | 81.9 | 13602 |
| 32768 | 1 | 8 | 6000 | technical-prose | 1 | 89.34 | 8.21 | 4029 | 73.7 | 13602 |
| 32768 | 4 | 0 | 6400 | code | 2 | 101.67 | 30.74 | 4278 | — | 14726 |
| 32768 | 4 | 0 | 6400 | structured | 2 | 105.14 | 30.97 | 4247 | — | 14726 |
| 32768 | 4 | 0 | 6400 | technical-prose | 2 | 99.37 | 30.81 | 4268 | — | 14726 |
| 32768 | 4 | 8 | 5600 | code | 2 | 115.94 | 31.65 | 4159 | 92.4 | 14440 |
| 32768 | 4 | 8 | 5600 | structured | 2 | 133.60 | 31.34 | 4202 | 97.0 | 14434 |
| 32768 | 4 | 8 | 5600 | technical-prose | 2 | 116.16 | 31.51 | 4178 | 84.5 | 14444 |
| 131072 | 1 | 0 | 5700 | code | 2 | 64.50 | 32.92 | 3987 | — | 13690 |
| 131072 | 1 | 8 | 5700 | code | 2 | 103.12 | 32.87 | 3998 | 83.6 | 14376 |

Each cold and long row above required 400 actual output IDs per stream and verified engine prompt counts. The screening probes use 64 outputs. The compressed samples contain the command arguments, output IDs, prompt hashes and native protocol timings. The failure receipt captures capacity refusals, guard stops and incomplete generations.

## Natural stop lengths

These single-user-turn cells included a completion shorter than 400 tokens. The measured rates here include early stops and are kept separate from the fixed-length table.

| Input | Streams | Spec | Fixture | Cold runs | Min output | Max output | Decode tok/s |
|---|---|---|---|---|---|---|---|
| 8192 | 1 | 0 | code | 2 | 73 | 73 | 68.25 |
| 8192 | 1 | 8 | extended-code | 2 | 154 | 400 | 115.49 |
| 8192 | 1 | 8 | extended-prose | 2 | 250 | 250 | 76.31 |
| 8192 | 1 | 8 | technical-prose | 2 | 101 | 400 | 80.43 |
| 32768 | 1 | 0 | technical-prose | 2 | 141 | 141 | 69.05 |
| 32768 | 1 | 8 | extended-prose | 2 | 270 | 400 | 83.71 |
| 32768 | 1 | 8 | technical-prose | 2 | 231 | 400 | 87.01 |

Initial native prefix probes used repeated Basalt prefill IDs, which include chat delimiters. The interactive rows above use exactly one user turn with plain technical padding, a task suffix and the assistant generation header. The raw sample protocol field distinguishes these inputs; older synthetic probes omit that field.

## Expert placement and worker probes

| Input | Streams | Spec | Slots | Workers | Swaps | Profile | Decode tok/s | Min free MiB |
|---|---|---|---|---|---|---|---|---|
| 131072 | 1 | 0 | 6000 | 8 | 0 | on | 59.91 | 1659 |
| 131072 | 1 | 8 | 6000 | 8 | 0 | on | 73.61 | 1085 |
| 131072 | 1 | 0 | 6400 | 8 | 0 | on | 61.84 | 1125 |
| 131072 | 1 | 8 | 6400 | 8 | 0 | on | 81.72 | 1085 |
| 131072 | 1 | 0 | 6700 | 8 | 0 | on | 64.22 | 1125 |
| 131072 | 1 | 8 | 6700 | 8 | 0 | on | 81.79 | 1085 |
| 131072 | 1 | 0 | 7000 | 8 | 0 | on | 65.06 | 1125 |
| 32768 | 1 | 8 | 6000 | 4 | 0 | on | 64.6 | 2253 |
| 32768 | 1 | 8 | 6000 | 6 | 0 | on | 69.14 | 2253 |
| 32768 | 1 | 4 | 6000 | 8 | 0 | on | 69.75 | 2305 |
| 32768 | 1 | 8 | 6000 | 8 | 8 | on | 69.65 | 2253 |
| 8192 | 1 | 8 | 6400 | 4 | 0 | on | 72.73 | 1959 |
| 8192 | 1 | 8 | 6400 | 6 | 0 | on | 77.69 | 1959 |
| 8192 | 1 | 4 | 6400 | 8 | 0 | on | 75.33 | 2009 |
| 8192 | 1 | 8 | 6400 | 8 | 8 | on | 77.7 | 1959 |
| 32768 | 1 | 0 | 7000 | 4 | 0 | on | 64.81 | 1125 |
| 32768 | 1 | 0 | 7000 | 6 | 0 | on | 68.36 | 1125 |
| 32768 | 1 | 0 | 7000 | 8 | 0 | on | 68.39 | 1125 |
| 32768 | 1 | 0 | 7000 | 8 | 8 | on | 67.89 | 1125 |
| 8192 | 1 | 0 | 7000 | 4 | 0 | on | 64.53 | 1401 |
| 8192 | 1 | 0 | 7000 | 6 | 0 | on | 68.89 | 1401 |
| 8192 | 1 | 0 | 7000 | 8 | 0 | on | 70.23 | 1401 |
| 8192 | 1 | 0 | 7000 | 8 | 8 | on | 70.43 | 1401 |
| 32768 | 1 | 0 | 6500 | 8 | 0 | on | 63.66 | 1949 |
| 32768 | 1 | 0 | 7000 | 8 | 0 | on | 66.05 | 1125 |
| 32768 | 1 | 8 | 6000 | 8 | 0 | on | 69.37 | 2253 |
| 32768 | 1 | 8 | 6400 | 8 | 0 | on | 68.37 | 1579 |
| 32768 | 1 | 8 | 6700 | 8 | 0 | on | 68.4 | 1087 |
| 32768 | 4 | 0 | 5700 | 8 | 0 | on | 82.03 | 1883 |
| 32768 | 4 | 0 | 6400 | 8 | 0 | on | 85.32 | 1125 |
| 32768 | 4 | 0 | 6800 | 8 | 0 | on | 81.36 | 1125 |
| 32768 | 4 | 8 | 5000 | 8 | 0 | on | 153.63 | 2457 |
| 32768 | 4 | 8 | 5600 | 8 | 0 | on | 161.12 | 1445 |
| 32768 | 4 | 8 | 6200 | 8 | 0 | on | 147.38 | 1133 |
| 8192 | 1 | 0 | 6500 | 8 | 0 | on | 63.37 | 2245 |
| 8192 | 1 | 0 | 7000 | 8 | 0 | on | 64.54 | 1401 |
| 8192 | 1 | 8 | 6000 | 8 | 0 | on | 67.33 | 2633 |
| 8192 | 1 | 8 | 6400 | 8 | 0 | on | 74.59 | 1959 |
| 8192 | 1 | 8 | 6700 | 8 | 0 | on | 71.96 | 1453 |
| 8192 | 4 | 0 | 5700 | 8 | 0 | on | 86.49 | 3043 |
| 8192 | 4 | 0 | 6400 | 8 | 0 | on | 95.01 | 1863 |
| 8192 | 4 | 0 | 6800 | 8 | 0 | on | 95.63 | 1187 |
| 8192 | 4 | 8 | 5000 | 8 | 0 | on | 158.87 | 3765 |
| 8192 | 4 | 8 | 5600 | 8 | 0 | on | 174.02 | 2753 |
| 8192 | 4 | 8 | 6200 | 8 | 0 | on | 118.8 | 1735 |

## Greedy identity

The engine ran the three native fixtures through `greedy_identity.py`, requesting 128 IDs each. A pass requires 384 IDs across both arms and exact equality on each fixture. Each comparison uses cold engine processes. Offsets are zero-based in conversation, structured and prose order.

| Comparison | Exact 384 | First differing offsets | Output lengths |
|---|---|---|---|
| ref-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 0fd2eba9787d-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| det-repeat-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 514b6d67d18a-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 7162d8ac6d50-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 71d1ea9e3a0d-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| a43255925ec5-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| a9e11097b3d2-e128-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| ref-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| adapt-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 0fd2eba9787d-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| det-repeat-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 514b6d67d18a-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 7162d8ac6d50-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 71d1ea9e3a0d-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| a43255925ec5-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| a9e11097b3d2-e7000-s0 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| ref-e128-s8 | no | [20, 2, 3] | [[128, 128, 128], [128, 128, 128]] |
| 0fd2eba9787d-e128-s8 | no | [20, 2, 0] | [[128, 128, 128], [128, 128, 128]] |
| det-repeat-e128-s8 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 514b6d67d18a-e128-s8 | no | [20, 2, 0] | [[128, 128, 128], [128, 128, 128]] |
| 7162d8ac6d50-e128-s8 | no | [20, 2, 0] | [[128, 128, 128], [128, 128, 128]] |
| 71d1ea9e3a0d-e128-s8 | no | [20, 2, 5] | [[128, 128, 128], [128, 128, 128]] |
| a43255925ec5-e128-s8 | no | [20, 2, 0] | [[128, 128, 128], [128, 128, 128]] |
| a9e11097b3d2-e128-s8 | no | [20, 2, 0] | [[128, 128, 128], [128, 128, 128]] |
| ref-e6700-s8 | no | [9, 1, 8] | [[128, 128, 128], [128, 128, 128]] |
| 0fd2eba9787d-e6700-s8 | no | [9, 3, 2] | [[128, 128, 128], [128, 128, 128]] |
| det-repeat-e6700-s8 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| 514b6d67d18a-e6700-s8 | no | [10, 1, 9] | [[128, 128, 128], [128, 85, 128]] |
| 7162d8ac6d50-e6700-s8 | no | [9, 1, 1] | [[128, 128, 128], [128, 128, 128]] |
| 71d1ea9e3a0d-e6700-s8 | no | [9, 1, 0] | [[128, 128, 128], [128, 128, 128]] |
| a43255925ec5-e6700-s8 | no | [9, 1, 8] | [[128, 128, 128], [128, 128, 128]] |
| a9e11097b3d2-e6700-s8 | no | [9, 1, 1] | [[128, 128, 128], [128, 128, 128]] |
| ref-e6000-s8 | no | [21, 2, 0] | [[128, 128, 128], [128, 128, 128]] |
| ref-e6400-s8 | no | [14, 1, 10] | [[128, 128, 128], [128, 101, 128]] |

## Wave-4 speed gates

Each 8K microbenchmark had 30 seconds from engine readiness. Candidate and control used the same placement and fixture. Qualification requires complete rates within 2% of the control and repeatable, identical 384-ID results at both placements and both speculative modes.

| Candidate | Arm | Control tok/s | Candidate tok/s | Speed gate | ABBA qualified |
|---|---|---|---|---|---|
| 0fd2eba9787d | c1-e128-s0 | 35.67 | 44.75 | pass | no |
| 0fd2eba9787d | c1-e7000-s0 | 60.55 | 64.24 | pass | no |
| 0fd2eba9787d | c4-e6800-s0 | 83.19 | 88.23 | pass | no |
| 0fd2eba9787d | c1-e128-s8 | 37.53 | 44.0 | pass | no |
| 0fd2eba9787d | c1-e6400-s8 | 74.13 | 77.69 | pass | no |
| 0fd2eba9787d | c4-e5600-s8 | 141.89 | 144.71 | pass | no |
| 514b6d67d18a | c1-e128-s0 | 35.67 | 36.69 | pass | no |
| 514b6d67d18a | c1-e7000-s0 | 60.55 | 63.03 | pass | no |
| 514b6d67d18a | c4-e6800-s0 | 83.19 | 85.41 | pass | no |
| 514b6d67d18a | c1-e128-s8 | 37.53 | 40.44 | pass | no |
| 514b6d67d18a | c1-e6400-s8 | 74.13 | 74.77 | pass | no |
| 514b6d67d18a | c4-e5600-s8 | 141.89 | 143.46 | pass | no |
| 7162d8ac6d50 | c1-e128-s0 | 35.67 | 38.78 | pass | no |
| 7162d8ac6d50 | c1-e7000-s0 | 60.55 | 64.56 | pass | no |
| 7162d8ac6d50 | c4-e6800-s0 | 83.19 | 86.08 | pass | no |
| 7162d8ac6d50 | c1-e128-s8 | 37.53 | 41.18 | pass | no |
| 7162d8ac6d50 | c1-e6400-s8 | 74.13 | 72.52 | hold | no |
| 7162d8ac6d50 | c4-e5600-s8 | 141.89 | 142.5 | pass | no |
| 71d1ea9e3a0d | c1-e128-s0 | 35.67 | 42.38 | pass | no |
| 71d1ea9e3a0d | c1-e7000-s0 | 60.55 | 65.14 | pass | no |
| 71d1ea9e3a0d | c4-e6800-s0 | 83.19 | 85.54 | pass | no |
| 71d1ea9e3a0d | c1-e128-s8 | 37.53 | 44.32 | pass | no |
| 71d1ea9e3a0d | c1-e6400-s8 | 74.13 | 71.76 | hold | no |
| 71d1ea9e3a0d | c4-e5600-s8 | 141.89 | 143.11 | pass | no |
| a43255925ec5 | c1-e128-s0 | 35.67 | 39.63 | pass | no |
| a43255925ec5 | c1-e7000-s0 | 60.55 | 65.01 | pass | no |
| a43255925ec5 | c4-e6800-s0 | 83.19 | 87.55 | pass | no |
| a43255925ec5 | c1-e128-s8 | 37.53 | 11.0 | hold | no |
| a43255925ec5 | c1-e6400-s8 | 74.13 | 72.13 | hold | no |
| a43255925ec5 | c4-e5600-s8 | 141.89 | 139.29 | pass | no |
| a9e11097b3d2 | c1-e128-s0 | 35.67 | 38.12 | pass | no |
| a9e11097b3d2 | c1-e7000-s0 | 60.55 | 63.28 | pass | no |
| a9e11097b3d2 | c4-e6800-s0 | 83.19 | 87.35 | pass | no |
| a9e11097b3d2 | c1-e128-s8 | 37.53 | 45.28 | pass | no |
| a9e11097b3d2 | c1-e6400-s8 | 74.13 | 74.33 | pass | no |
| a9e11097b3d2 | c4-e5600-s8 | 141.89 | 137.2 | hold | no |

## Hardware and reproduction

GPU 0 peak usage across the complete samples was 14,766 MiB. The observed root filesystem floor across those samples was 16,482,664,448 bytes. The read-only, network-isolated container requested only GPU 0 through CDI, asserted that GPU 1 was absent, and used a 15 GiB memory and memory-plus-swap limit. GPU 1 compute PID and memory were checked before and after each run. Its before/after snapshots matched in 222 of 222 complete samples. Sampled peaks can miss brief transients.

The scripts, fixtures and compressed protocol records live beside this report. `run.sh` runs one cold engine with GPU telemetry, `campaign.py` sweeps cache placement and runs the workload panel, and `gates.py` and `fast.py` perform identity and speed comparisons. Prompt SHA-256 covers comma-separated token IDs. Peak power and SM clocks are in the compressed samples.
