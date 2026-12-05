# Internal run — wider A3B HC reads on RTX PRO 6000

Equal collaborators are Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

**REJECT.** The strongest result was plain decode at c=64, 2,052.17 → 2,136.71 aggregate decode tok/s (+4.12%). The DFlash2 c=1 interval was below zero under the faster-control rule, with a −0.17% point estimate.

The candidate fell below the +5% performance threshold on the primary matrix. Token parity passed 23,808/23,808 including a separately scheduled active DFlash2 check.

## Cold 8K ABBA

The comparison uses the faster control median and the mean of the two candidate medians. Each arm contains six matched samples. The intervals bootstrap matched panels and preserve the faster control rule. The verified matrix contains 240 panels and 1,505,280 generated tokens. Peak VRAM was 36,724 MiB.

| Mode | c | A1 | B1 | B2 | A2 | Baseline → candidate tok/s | Δ | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 8 | 1,089.31 | 1,087.51 | 1,087.45 | 1,086.95 | 1,089.31 → 1,087.48 | -0.17% | -0.26% to +0.13% |
| Plain | 16 | 1,446.76 | 1,431.33 | 1,431.00 | 1,446.98 | 1,446.98 → 1,431.17 | -1.09% | -1.40% to -0.99% |
| Plain | 32 | 1,815.12 | 1,855.97 | 1,855.95 | 1,814.52 | 1,815.12 → 1,855.96 | +2.25% | +2.18% to +2.50% |
| Plain | 64 | 2,052.17 | 2,135.96 | 2,137.47 | 2,051.72 | 2,052.17 → 2,136.71 | +4.12% | +3.59% to +4.21% |
| DFlash2 | 1 | 537.08 | 536.14 | 537.51 | 537.77 | 537.77 → 536.83 | -0.17% | -0.25% to -0.01% |
| DFlash2 | 4 | 876.76 | 880.21 | 878.77 | 878.97 | 878.97 → 879.49 | +0.06% | -0.60% to +0.07% |
| DFlash2 | 8 | 1,111.38 | 1,114.48 | 1,115.06 | 1,111.99 | 1,111.99 → 1,114.77 | +0.25% | +0.08% to +0.30% |
| DFlash2 | 16 | 1,480.92 | 1,467.59 | 1,465.58 | 1,481.92 | 1,481.92 → 1,466.58 | -1.03% | -1.62% to -0.92% |
| DFlash2 | 32 | 1,821.72 | 1,860.59 | 1,863.89 | 1,822.70 | 1,822.70 → 1,862.24 | +2.17% | +1.89% to +2.89% |
| DFlash2 | 64 | 2,083.21 | 2,152.25 | 2,163.15 | 2,082.39 | 2,083.21 → 2,157.70 | +3.58% | +3.30% to +4.25% |

## Correctness and static resources

| Mode | c | Exact token IDs | Candidate captured batch rows | Proposed drafts, baseline → candidate |
|---|---:|---:|---|---:|
| Plain | 1 | 128/128 | Solo verifier | 0 → 0 |
| DFlash2 | 1 | 128/128 | Solo verifier | 441 → 441 |
| Plain | 4 | 512/512 | 1, 3, 4 | 0 → 0 |
| DFlash2 | 4 | 512/512 | 3, 4, 6, 8 | 323 → 323 |
| Plain | 16 | 2,048/2,048 | 1, 15, 16 | 0 → 0 |
| DFlash2 | 16 | 2,048/2,048 | 3, 6, 8, 15, 16 | 0 → 0 |
| Plain | 64 | 8,192/8,192 | 1, 63, 64 | 0 → 0 |
| DFlash2 | 64 | 8,192/8,192 | 3, 6, 8, 63, 64 | 0 → 0 |
| DFlash2, df2_max_t=40 | 16 | 2,048/2,048 | 3, 6, 8, 13, 15, 16, 21, 25, 27, 30, 31, 35, 39, 40 | 1,680 → 1,680 |

Native HC output comparisons were bitwise exact for all 48 cases at T=9, 15, 16, 23, 31, 32, 63 and 64. The tests covered attention and head reads, routed FFN reads, optional shared-expert inputs, q8_1 rows, and the in-place residual path. The existing narrow HC test and CPU batch-window unit test passed.

The Tier-0 comparison covered 114 CUDA build units with zero new or increased stack or spills. The wide kernel used 212 registers per thread, 73,728 bytes dynamic SMEM and 512 bytes static SMEM, totaling 74,240 bytes per CTA.

## Separate Nsight c=64 profile

The dominant steady-state plain-decode graph used 648 → 81 HC nodes per replay. Summed HC kernel time was 9.625 → 4.956 ms (-48.51%) over 38 baseline and 38 candidate replays. Summed GPU kernel time was 36.523 → 31.918 ms (−12.61%). The median GPU span per replay was 27.457 → 26.130 ms (−4.83%).

## Reproduction

- Hardware was RTX PRO 6000 box RTX PRO 6000 Blackwell 96 GB, sm_120a, driver 580.178.04, stock 600 W. The experiment used lease epoch 13 with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0.
- Baseline 4e74c440c1feafe52050b5a7c81c3d1e988e2bcc used CAS SHA-256 72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a. Candidate 44149cfdf3a7714c7334d9c3f154d2239ddce0d8 used CAS SHA-256 10fbb3c4e2f0eedd1e8b70cff2990323dee6c48af06312b9009117d8e34285af and was built on RTX PRO 6000 box with CUDA 13.0.88 and GCC 13.3.0.
- The official #1263 pack SHA-256 was 1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625. The DFlash2 tensor SHA-256 was 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d.
- Two plain c=64 attempts were voided for competing CPU builds. The complete bracket was rerun during the build hold.
- Every timed arm used 10,240 GPU-resident experts, int8 KV, prompt-cache 0, 8,192 prompt tokens checked per request, 256 output tokens, and greedy sampling. Held BGEN admissions aligned the batch so the decode-rate measurement could exclude serialized prefill. The wire harness uses the zero-reserve equivalent of answer-room 0.
- Timed DFlash2 used spec 8 with df2_max_t=8,a3b_down_stream_min=65. The parity-only c=16 stress check used df2_max_t=40 to leave draft space. With df2_max_t=8, saturated c=16 and c=64 reserved one row per active slot and had no draft space.
- The wrapper compiled the candidate once. It looked for the binary in the build directory after CMake linked it under src/bin. The RC1-relative resource check verified the actual linked binary before it was staged in CAS.
