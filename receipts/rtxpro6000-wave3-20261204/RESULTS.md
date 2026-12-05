# RTX PRO 6000 box RTX PRO 6000 Wave-3 gate

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)

**Neither candidate qualified for ABBA.** The Opt2 clean branch changed full-residency plain greedy IDs. The Opt1 HC fix passed its A3B kernel test and three native parity cells, then failed the low-cache MTP comparison. Its 8K speed also fell outside the 2% margin.

## Exact 8,192-token speed gate

Fresh pre-Opt1 control `9e738488`, full residency, RAM PLE, MTP `--spec 8`, temperature zero, 400-token cap. Every stream reported 8,192 input tokens. One warm code batch per concurrency. c1 is stream decode tok/s and c8 is the sum of stream decode rates. The receipt also retains throughput including prefill and each stream's usage and timing.

| Private engine | c1 tok/s | Δ vs control | c8 tok/s | Δ vs control | Warm gate |
|---|---:|---:|---:|---:|---|
| Pre-Opt1 control `9e738488` | 285.95 | — | 743.39 | — | Reference |
| Opt2 GDN/QSA clean `300a8920` | 298.21 | +4.29% | 750.56 | +0.97% | FAIL, native parity (8.47 s) |
| Opt1 HC fused fix `a8b99131` | 273.26 | −4.44% | 718.47 | −3.35% | FAIL, speed (8.90 s) |

The gate times include candidate speed measurement and checking available IDs. Model loading, prompt-length verification and native ID acquisition used separate launches. The historical prose figures of 383.96 c1 and 1,214.16 c8 used a different prompt and measured c8 by total completion tokens divided by batch wall time. This screen establishes no gain against those figures and provides no 64K or 512K throughput estimate.

## Native greedy parity

All fixtures used the same pack and rank profile, with adaptive swaps disabled. Full residency used 10,240 slots, FP16 KV, RAM PLE and 131,072 context capacity. The 128-slot test used int8 KV, direct PLE and 8,192 capacity, following the prior RTX PRO 6000 box low-cache failure recipe. These are matched settings within each A/B. The comparison order is conversation, structured, prose. Offsets are zero-based. Each request generated at most 128 IDs.

| Candidate | Full plain | Full MTP | 128-slot plain | 128-slot MTP |
|---|---|---|---|---|
| Opt2 `300a8920` | FAIL. Conversation at 9 (33 → 550), prose at 85 (279 → 383), structured matched. | Stopped | Stopped | Stopped |
| Opt1 `a8b99131` | PASS, 384/384 | PASS, 384/384 | PASS, 384/384 | FAIL observed at offsets 112, 1, 11. Structured stopped at 23 IDs vs 52 for control. |

The identical control binary reproduced all 384 full plain IDs, all 384 low-cache plain IDs and all 308 low-cache MTP IDs on fresh exclusive launches. The latter fell short of the queue’s required 384 IDs because the structured fixture stopped early. Earlier repeats of the low-cache MTP control at the same commit also varied on this machine. The JSON retains the exact IDs and fresh identical-binary repeat results. Opt1's low-cache MTP comparison cannot establish that the patch caused the divergence. The Opt1 `hc_fused_parity_a3b` test passed in 0.68 s with zero differing cases. Opt2 has no registered test of that name.

## Historical gate and DFlash2

The older RTX PRO 6000 box nominal-8K fixture produced 6,228 actual code prompt tokens. Against a same-session `83afc1ce` control, c1 / median c8 stream rates were 362.67 / 126.65 for control, 314.37 / 103.07 for Opt2 and 277.65 / 95.56 for Opt1. All three used RAM PLE and the same server frontend. One Opt2 native startup overlapped another worker's DFlash2 process and was discarded before scoring.

The RTX PRO 6000 box has a checksum-verified 790,326,352-byte DFlash2 checkpoint at `<MODEL_DIR>/RadixArk--Qwen4-35B-A3B-Dflash2` and an executable with Qwen4 DFlash2 kernels in `<WORK_DIR>/engines/basalt-qwen4`. Its working tree contains uncommitted changes over `83afc1ce`. No dedicated Qwen4 DFlash2 branch appeared among the fetched private lab heads. The local binary and parity file changed during this screen. The latest inspected snapshot matched Opt2 plain output text and completion counts on all three serial prompts and zero of four batched prompts. The local setup can run immediately for diagnostics. Batched parity remains open.

GPU 0 only, RTX PRO 6000 Blackwell Workstation Edition, CUDA 13.1.115, 600 W driver-default power limit, stock application clocks and zero graphics/memory offsets. The raw run directory is `<RUN_DIR>/wave3-20261204` on RTX PRO 6000 box.
