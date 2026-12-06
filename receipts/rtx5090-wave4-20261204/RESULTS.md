# RTX 5090 Wave-4

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Lasse (Maxrio9, @lasse_ai) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)

## Greedy token identity

The 5090 reproduced both PRO 6000 first divergences on stock Opt2, in plain and MTP decode at 10,240 slots. Conversation first changed at zero-based offset 9 (33 → 550), prose at 85 (279 → 383), and structured matched throughout. Autoregressive continuations after those offsets can differ at further positions. The GDN-only patch reproduced both. The QSA-only and layer-plus-unroll builds each matched all 384 full-residency IDs in both modes. The full plain reference also matched all 384 PRO 6000 reference IDs, despite different pack hashes.

At width 2048, the changed GDN dispatch sent the Q6_K gate projection (z) through a paired integer tensor-core projection. The reference mask 29 selects tensor cores for QKV and native MMVQ for z. The paired kernel combines scaled integer partials in a different floating-point order with fewer roundings. An ablation that kept the pair and overwrote only z with the reference MMVQ recovered both full-residency traces. The repair computes both projections once with their original dispatch and retains the fused recurrence. Its source is private lab commit `a9e11097b3d2cc31a88c0adc1554f3f2b4a75e6b`. The measured binary used the identical source patch on top of `300a8920`.

Each cell used the same three native fixture files and produced 128 integer IDs per fixture at temperature zero. The primary parity configurations used FP16 KV, RAM PLE, 8,192 context and zero adaptive and peer swaps. EOS was suppressed to collect all IDs. Counts below are equality at the same ordinal across all 384 outputs. The original low-cache reference differed from its own repeat. During that reference launch CUDA compilation was still active and PCIe offload counts differed. The quiet low-cache bracket took new reference, repaired candidate, subset, Opt1 and final reference samples after compilation had finished. Both bracket endpoints were identical. A separate fixed-expert diagnostic on the repair also matched both diagnostic reference repeats.

| Build | Full plain | Full MTP | Low plain vs original A | Low plain vs quiet A |
|---|---:|---:|---:|---:|
| repeat | 384 | 384 | 132 | — |
| cand | 225 | 225 | 135 | — |
| gdn | 225 | 225 | 135 | — |
| qsa | 384 | 384 | 132 | — |
| layer | 384 | 384 | 132 | — |
| gdnqsa | 225 | 225 | 135 | — |
| layeronly | 384 | 384 | 132 | — |
| unroll | 384 | 384 | 132 | — |
| zonly | 384 | 384 | 132 | — |
| fix | 384 | 384 | 132 | 384 |
| subset | 384 | 384 | 132 | 384 |
| opt1 | 384 | 384 | 132 | 384 |

The raw JSON includes first mismatches and both output sequences for every comparison. The label layer combines record_layer.cpp and verify_kernels.cu. GDN and QSA denote their corresponding recorder files. The label zonly identifies the overwritten gate projection ablation.

## Exact 8,192-input speed gate

Full 10,240 slots, MTP 8, RAM PLE, FP16 KV, one 400-output stream at c1 and eight at c8. Each warm speed stage had a 30-second limit. c8 sums per-stream decode rates. The Opt1 hc_fused_parity_a3b CTest passed.

| Arm | c1 tok/s | c8 tok/s | Gate |
|---|---:|---:|---|
| subset | 289.06 | 751.88 | PASS |
| opt1 | 281.09 | 731.19 | PASS |
| ref | 285.40 | 742.03 | reference |
| fix | 297.26 | 752.68 | PASS |

## Cold ABBA

Each arm started a new server and ran speed_receipt.py with exact-length prompts, temperature zero, 400-token cap, code/prose/structured, three repetitions, c1 and c8. All timed streams reported 8,192 prompt tokens. Each entry below is the mean across the three workload medians of the sum of stream decode rates. The CSV and JSON retain per-workload values. The JSON also includes raw TTFT, prefill, decode timing, sampled engine window durations and acceptance counters.

| Candidate | Spec | c | A1 | B1 | B2 | A2 | A drift | B average vs A |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fix | 0 | 1 | 218.24 | 227.59 | 227.55 | 218.18 | -0.03% | +4.29% |
| fix | 0 | 8 | 761.23 | 777.46 | 767.48 | 766.25 | +0.66% | +1.14% |
| fix | 8 | 1 | 278.16 | 289.30 | 290.08 | 278.21 | +0.02% | +4.14% |
| fix | 8 | 8 | 767.56 | 771.68 | 764.40 | 767.40 | -0.02% | +0.07% |
| opt1 | 0 | 1 | 218.19 | 211.27 | 211.20 | 218.16 | -0.01% | -3.18% |
| opt1 | 0 | 8 | 767.38 | 743.44 | 740.28 | 759.87 | -0.98% | -2.85% |
| opt1 | 8 | 1 | 278.13 | 271.79 | 272.17 | 278.01 | -0.04% | -2.19% |
| opt1 | 8 | 8 | 759.21 | 758.22 | 770.28 | 767.68 | +1.12% | +0.11% |

The repair reproduced a c1 gain in both plain and MTP launches. In the MTP c8 bracket its first launch exceeded both controls and its second launch fell below both. The fast-gate c8 increase did not replicate. Opt1 also cleared the quick cutoff but lost c1 in both plain and MTP ABBA, and both of its plain c8 launches fell below the two controls. It remains held. The long-context comparison therefore retained the pre-Opt1 reference. Cross-card queue entries request independent validation of the repair.


## Context capacity

Context probes used the ref build, one active sequence, exact input IDs, and a 32-token decode window. GPU memory was sampled every 200 ms. Each row describes the realized expert count after allocating KV for that prompt. Prefill uses the engine-reported prompt read time.

| Input | Spec | KV | PLE | Peak MiB | Prompt slots | Prefill tok/s | Decode tok/s |
|---:|---:|---|---|---:|---:|---:|---:|
| 65536 | 0 | fp16 | ram | 21610 | 10240 | 17018.36 | 216.78 |
| 65536 | 0 | int8 | direct | 20990 | 10240 | 17140.32 | 227.17 |
| 65536 | 8 | fp16 | ram | 22378 | 10240 | 16976.48 | 258.36 |
| 65536 | 8 | int8 | direct | 21604 | 10240 | 17119.72 | 282.59 |
| 524288 | 0 | fp16 | ram | 31026 | 10103 | 13823.28 | 168.01 |
| 524288 | 0 | int8 | direct | 26300 | 10240 | 14127.72 | 203.64 |
| 524288 | 8 | fp16 | ram | 31066 | 9105 | 13777.40 | 180.06 |
| 524288 | 8 | int8 | direct | 27434 | 10240 | 14118.20 | 249.53 |

Stock P0 offsets were 0 MHz for graphics and memory. The configured cap was 450 W and the driver default was 600 W. The receipt gives the binary, fixture, model, profile and harness SHA256 values. The raw archive preserves stdout, stderr, per-arm server logs and the runners.
