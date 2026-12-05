# Internal run — wide HC on RTX PRO 6000

Equal collaborators are Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

Controlled A/B of one engine change. RC1 4e74c440 and the official #1263 A3B NVFP4 pack are pinned. Internal run measured HC at 25.3% of c=64 GPU kernel time, with 16 HC launches per layer and step. Reuse weights within a single HC launch while retaining the eight-column reductions. The target is +25% c=32–64 decode throughput and a breakthrough is at least +5% with guarded small widths. The ceiling if all HC time vanished would be 1 / (1 - 0.253) = 1.34× GPU kernel throughput. Other GPU work, CPU overhead, and within-read row arithmetic remain.

Compile for sm_120a with the RC1 CUDA 13.0.88 / GCC 13.3.0 toolchain. Require zero new or increased stack or spills and 99 KiB or less combined CTA shared memory. Verify exact greedy ID parity over 128 tokens per stream in eight cells on the fully resident official pack. Use cold ABBA only after parity. Use a minimum of six matched samples per arm and measure exact calibrated 8,192-token inputs with prompt caching and answer room set to zero. Use the higher control for throughput decisions and report all four observations.

The breakthrough decision uses plain c=32 and c=64 as the primary cells. At least one must gain 5% or more against the faster control with a paired-bootstrap 95% lower bound above zero. A protected c=1–8 cell with a 95% upper bound below zero fails the zero-regression target. The BGEN throughput check reports the sum of stream decode rates after first token and verifies that at least 75% of generated decode tokens overlap across all requested streams. Profile a separate matched plain c=64 replay to identify node-count and GPU-time changes.

The HTTP server exposes answer-room reservation. The wire harness uses the zero-reserve equivalent by driving the engine's full token cap without a frontend reasoning budget. The first baseline invocation checked this distinction and was rejected before model load because the native CLI does not parse the server-only option.
