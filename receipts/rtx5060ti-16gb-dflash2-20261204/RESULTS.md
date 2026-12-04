# RTX 5060 Ti 16 GB DFlash2 (`86e1b56d`) qualification and experimental hold

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)

> [!WARNING]
> **Status: `experimental_hold` (do NOT promote to public).** On 16 GB partial-residency (`--mmap-experts`, `--ple-io direct`), `86e1b56d` `--spec 0` plain passes 100% greedy parity (`384/384` solo `e128`/`e6300`, `512/512` `c=4 e5600`) and beats `9e738488` plain by `+7.0%` to `+17.4%`, **but DFlash2 (`--dflash2`) is held by two blockers:**
> 1. **Greedy parity divergence under partial residency:** Both `df2_max_t=8` and `df2_max_t=16` diverged from plain greedy token IDs (`first_difference` `[3, 2, 1]` / `[3, 1, 1]` at `e6300`, `[0, 1, 0]` at `e128`, `[3, 0, 0, 0]` at `c=4 e5600`) and solo DFlash2 cold A/A repeats diverged at `e128` and `e6300` (whereas batched `batch-df2-t8-aa-e5600` passed `512/512`).
> 2. **CPU-expert batch crash (`c=4`, `df2_max_t=16`):** Running 4 concurrent streams with `df2_max_t=16` under `--mmap-experts` caused deterministic `SIGSEGV in verify batch: the CPU experts of layer (9/10/13/17/22)` (and once `waiting for the GPU to reach layer (34)`) across 9 of 9 runs at `e2200`–`e5600`. Single-stream `df2_max_t=8/16` and `c=4 df2_max_t=8` completed cleanly.

Candidate `lane1/dflash2-clean-control` (`86e1b56d`) vs pinned control `9e738488`, stock 180 W, INT8 device KV, memory-mapped experts (`--mmap-experts`), and `RadixArk--Qwen4-35B-A3B-Dflash2` (`754 MiB`). Testing `--ple-io ram` at `8192 c=1 e5600` refused inside the 15 GiB container at `13.96 / 21.76 GB` of the n-gram table (`RAM ran out loading (934 MiB free)`), confirming `--ple-io direct` is mandatory on 16 GB.

## Cold 400-token DFlash2 throughput (8K, 32K, and 128K)

Each row required 400 actual output IDs per stream under `single-user-turn-v1` with cold engine launches and verified prompt token counts.

| Input tokens | Streams | df2_max_t | Expert slots | PLE I/O | Workload | Cold runs | Decode tok/s | TTFT s | Prefill tok/s | Accepted % | Peak MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | 1 | 8 | 6300 | direct | code | 2 | 90.18 | 2.64 | 3204 | 80.1 | 14148 |
| 8192 | 1 | 8 | 6300 | direct | extended-prose | 2 | 82.39 | 2.52 | 3348 | 69.8 | 14148 |
| 8192 | 1 | 8 | 6300 | direct | structured | 2 | 128.84 | 2.47 | 3416 | 83.4 | 14148 |
| 8192 | 1 | 8 | 6300 | direct | technical-prose | 1 | 79.92 | 2.37 | 3567 | 63.9 | 14148 |
| 8192 | 1 | 16 | 5600 | direct | code | 1 | 125.97 | 2.80 | 3003 | 85.8 | 13002 |
| 8192 | 4 | 8 | 5600 | direct | code | 2 | 140.34 | 8.53 | 3897 | 87.9 | 13610 |
| 8192 | 4 | 8 | 5600 | direct | structured | 2 | 147.64 | 8.52 | 3899 | 94.7 | 13610 |
| 8192 | 4 | 8 | 5600 | direct | technical-prose | 2 | 127.41 | 8.51 | 3906 | 76.6 | 13610 |
| 32768 | 1 | 8 | 6100 | direct | code | 1 | 78.32 | 7.97 | 4148 | 69.0 | 14104 |
| 32768 | 1 | 16 | 6100 | direct | code | 2 | 95.30 | 8.01 | 4131 | 77.0 | 14142 |
| 32768 | 1 | 16 | 6100 | direct | structured | 2 | 155.52 | 7.97 | 4150 | 92.5 | 14142 |
| 32768 | 1 | 16 | 6100 | direct | technical-prose | 2 | 84.03 | 8.01 | 4134 | 67.3 | 14142 |
| 32768 | 4 | 8 | 5400 | direct | code | 2 | 125.06 | 31.37 | 4196 | 89.5 | 14432 |
| 32768 | 4 | 8 | 5400 | direct | structured | 2 | 135.01 | 31.33 | 4203 | 96.1 | 14432 |
| 32768 | 4 | 8 | 5400 | direct | technical-prose | 2 | 125.29 | 31.26 | 4211 | 89.1 | 14432 |
| 131072 | 1 | 16 | 5200 | direct | code | 2 | 119.10 | 34.17 | 3847 | 93.2 | 13760 |

## Natural stop lengths

| Input | Streams | df2_max_t | Slots | Fixture | Cold runs | Min output | Max output | Decode tok/s |
|---|---|---|---|---|---|---|---|---|
| 8192 | 1 | 8 | 6300 | technical-prose | 1 | 64 | 64 | 80.88 |

## 30-second 8K fast-fail gates (`86e1b56d` vs `9e738488`)

| Arm | Control 9e738488 tok/s | Candidate 86e1b56d tok/s | Same-bin plain tok/s | vs Control | 98% gate |
|---|---|---|---|---|---|
| c1-e128-s0 | 42.11 | 49.44 | 49.44 | 1.174x | pass |
| c1-e128-df2-t8 | 53.31 | 38.57 | 46.56 | 0.724x | hold |
| c1-e128-df2-t16 | 55.45 | 51.42 | 46.56 | 0.927x | hold |
| c1-e6300-s0 | 61.71 | 67.49 | 67.49 | 1.094x | pass |
| c1-e6300-df2-t8 | 72.10 | 75.07 | 68.01 | 1.041x | pass |
| c1-e6300-df2-t16 | 75.16 | 77.50 | 68.01 | 1.031x | pass |
| c4-e5600-s0 | 78.33 | 83.85 | 83.85 | 1.070x | pass |
| c4-e5600-df2-t8 | 143.46 | 85.50 | 82.47 | 0.596x | hold |
| c4-e5600-df2-t16 | 145.78 | 77.20 | 82.47 | 0.530x | hold |

## Greedy identity parity (384 solo / 512 batched IDs)

| Comparison | Total IDs | Exact pass | First differing offsets | Output lengths |
|---|---|---|---|---|
| ref-plain-aa-e128 | 384 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| df2-plain-vs-ref-e128 | 384 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| df2-t8-aa-e128 | 384 | no | [23, 0, 0] | [[128, 128, 128], [128, 128, 128]] |
| df2-t8-vs-ref-plain-e128 | 384 | no | [0, 1, 0] | [[128, 128, 128], [128, 128, 128]] |
| df2-t8-vs-df2-plain-e128 | 384 | no | [0, 1, 0] | [[128, 128, 128], [128, 128, 128]] |
| df2-t16-aa-e128 | 384 | no | [34, 1, 1] | [[128, 128, 128], [128, 128, 128]] |
| df2-t16-vs-ref-plain-e128 | 384 | no | [0, 1, 0] | [[128, 128, 128], [128, 128, 128]] |
| df2-t16-vs-df2-plain-e128 | 384 | no | [0, 1, 0] | [[128, 128, 128], [128, 128, 128]] |
| ref-plain-aa-e6300 | 384 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| df2-plain-vs-ref-e6300 | 384 | yes | [None, None, None] | [[128, 128, 128], [128, 128, 128]] |
| df2-t8-aa-e6300 | 384 | no | [47, 1, 1] | [[128, 128, 128], [128, 128, 128]] |
| df2-t8-vs-ref-plain-e6300 | 384 | no | [3, 2, 1] | [[128, 128, 128], [128, 128, 128]] |
| df2-t8-vs-df2-plain-e6300 | 384 | no | [3, 2, 1] | [[128, 128, 128], [128, 128, 128]] |
| df2-t16-aa-e6300 | 384 | no | [22, 2, 2] | [[128, 35, 128], [128, 128, 128]] |
| df2-t16-vs-ref-plain-e6300 | 384 | no | [3, 1, 1] | [[128, 128, 128], [128, 35, 128]] |
| df2-t16-vs-df2-plain-e6300 | 384 | no | [3, 1, 1] | [[128, 128, 128], [128, 35, 128]] |
| batch-ref-plain-aa-e5600 | 512 | yes | [None, None, None, None] | [[128, 128, 128, 128], [128, 128, 128, 128]] |
| batch-df2-plain-vs-ref-e5600 | 512 | yes | [None, None, None, None] | [[128, 128, 128, 128], [128, 128, 128, 128]] |
| batch-df2-t8-aa-e5600 | 512 | yes | [None, None, None, None] | [[128, 128, 128, 128], [128, 128, 128, 128]] |
| batch-df2-t8-vs-ref-plain-e5600 | 512 | no | [3, 0, 0, 0] | [[128, 128, 128, 128], [128, 128, 128, 128]] |
| batch-df2-t8-vs-df2-plain-e5600 | 512 | no | [3, 0, 0, 0] | [[128, 128, 128, 128], [128, 128, 128, 128]] |
| batch-df2-t16-aa-e5600 | — | incomplete (SIGSEGV) | — | — |
| batch-df2-t16-vs-ref-plain-e5600 | — | incomplete (SIGSEGV) | — | — |
| batch-df2-t16-vs-df2-plain-e5600 | — | incomplete (SIGSEGV) | — | — |

## Expert placement and width screening (64 outputs)

| Input | Streams | df2_max_t | Slots | PLE I/O | Decode tok/s | Min free MiB |
|---|---|---|---|---|---|---|
| 32768 | 4 | 16 | 2200 | direct | 65.50 | 6783 |
| 32768 | 1 | 16 | 4800 | direct | 69.25 | 3909 |
| 32768 | 1 | 16 | 5400 | direct | 70.43 | 2897 |
| 32768 | 1 | 16 | 5800 | direct | 69.59 | 2221 |
| 32768 | 1 | 16 | 6100 | direct | 88.48 | 1715 |
| 32768 | 1 | 8 | 4800 | direct | 61.77 | 3945 |
| 32768 | 1 | 8 | 5400 | direct | 64.67 | 2933 |
| 32768 | 1 | 8 | 5800 | direct | 72.79 | 2257 |
| 32768 | 1 | 8 | 6100 | direct | 87.86 | 1751 |
| 32768 | 4 | 8 | 4000 | direct | 86.26 | 3781 |
| 32768 | 4 | 8 | 4600 | direct | 95.29 | 2769 |
| 32768 | 4 | 8 | 5000 | direct | 92.43 | 2093 |
| 32768 | 4 | 8 | 5400 | direct | 95.36 | 1419 |
| 8192 | 1 | 16 | 5000 | direct | 58.75 | 3867 |
| 8192 | 1 | 16 | 5600 | direct | 73.30 | 2855 |
| 8192 | 1 | 16 | 6000 | direct | 67.84 | 2179 |
| 8192 | 1 | 16 | 6300 | direct | 70.85 | 1673 |
| 8192 | 1 | 8 | 5000 | direct | 37.46 | 3903 |
| 8192 | 1 | 8 | 5600 | direct | 60.97 | 2891 |
| 8192 | 1 | 8 | 6000 | direct | 63.96 | 2215 |
| 8192 | 1 | 8 | 6300 | direct | 76.67 | 1709 |
| 8192 | 4 | 8 | 4200 | direct | 86.81 | 4603 |
| 8192 | 4 | 8 | 4800 | direct | 98.96 | 3591 |
| 8192 | 4 | 8 | 5200 | direct | 104.74 | 2915 |
| 8192 | 4 | 8 | 5600 | direct | 108.33 | 2241 |
| 8192 | 1 | 8 | 5600 | direct | 38.51 | 2891 |

## Recorded failures (`--ple-io ram` OOM and `c=4 df2_max_t=16` CPU-expert SIGSEGV)

| Tag | Runner error | Engine diagnostic |
|---|---|---|
| cold-32768-c4-t16-e2200-code-r1 | KeyError: 0 | basalt crash: error: SIGSEGV at 0x7F4898C00000 in verify batch: the CPU experts of layer (9) |
| cold-32768-c4-t16-e2200-extended-code-r1 | KeyError: 0 | basalt crash: error: SIGSEGV at 0x7FAB58C00000 in verify batch: the CPU experts of layer (9) |
| fallback-32768-c4-t16-e3200 | KeyError: 0 | basalt crash: error: SIGSEGV at 0x334000000 in verify batch: the CPU experts of layer (13) |
| fallback-8192-c4-t16-e2400 | KeyError: 0 | basalt crash: error: SIGSEGV at 0x7FE798800000 in verify batch: the CPU experts of layer (10) |
| fallback-8192-c4-t16-e3400 | KeyError: 0 | basalt crash: error: SIGSEGV at 0x7F0B66000000 in verify batch: the CPU experts of layer (13) |
| id-batch-df2-t16-a-e5600 | BrokenPipeError: [Errno 32] Broken pipe | basalt crash: error: SIGSEGV at 0x7F75B6000000 in verify batch: the CPU experts of layer (22) |
| id-batch-df2-t16-b-e5600 | BrokenPipeError: [Errno 32] Broken pipe | /work/bin/86e1b56dcbc1(+0x20cebf) [0x558a55a46ebf] |
| screen-32768-c4-t16-e4000 | KeyError: 0 | /lib/x86_64-linux-gnu/libc.so.6(__clone+0x40) [0x7fa18c2b6370] |
| screen-8192-c4-t16-e4200 | KeyError: 0 | basalt crash: error: SIGSEGV at 0x7FD2CC600000 in verify batch: the CPU experts of layer (17) |
| screen-ram-8192-c1-t8-e5600 | RuntimeError: missing READY | basalt: error: RAM ran out loading (934 MiB free); use --resident-experts or --mmap-experts |

## Hardware and reproduction

GPU 0 peak usage across the 96 complete samples was 14,432 MiB. The observed root filesystem floor across all 96 complete and 10 failed attempts was 16,482,656,256 bytes. Every container ran read-only, network-isolated, CDI-restricted to GPU 0 (`test ! -e /dev/nvidia1`), with `--memory=15g --memory-swap=15g`. GPU 1 compute PID and memory snapshots matched before and after every run in 96 of 96 complete samples and 10 of 10 failed runs.
