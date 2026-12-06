# RTX 5090, 8,192 input tokens

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)

The [table](results.csv) gives all 36 cells. The [receipt](receipt.json) includes the individual stream timings, output hashes, and the token-ID gate. Each cell ran once after server warm-up. Input length was checked against server usage, with 96 output tokens per stream. The workload and stream index selected each input. For every matched input the output text hash agreed across all four modes. The reported aggregate is the sum of stream decode rates. Admission and prefill can interleave with decode during a concurrent request group.

Both P0 clock offsets were zero. The machine was set to 450 W against its 600 W driver default. All 10,240 experts fit on the GPU. An independent native Basalt probe measured 285.1 tok/s on prose, 303.1 on conversation and 402.9 on structured output with cold, short fixture prompts, 400 generated tokens, MTP 8 and direct PLE.

The 8K results end before another GPU job started. The 64K measurements that overlapped the other job were excluded. The 512K capacity of the card remains unverified by this run.
