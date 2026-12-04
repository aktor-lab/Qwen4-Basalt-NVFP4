# RTX 5060 Ti Wave-3 direct PLE screen

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai)

Both candidates failed the 384-ID plain greedy gate on GPU 0 at 128 expert slots with `--ple-io direct`. Neither qualified for the 30-second fast-fail benchmark or cold ABBA. Opt1 passed the independent `hc_fused_parity_a3b` kernel test with zero differences across widths 1–8, three modes, pending writes and reversed token order.

| Comparison to pre-Opt1 9e738488 | Spec 0 | Spec 8 observation |
|---|---|---|
| Reference repeat | 384/384 identical | Conversation offset 1 differed, 2972 vs 3296. The two runs generated 262 and 384 IDs. |
| Opt2 clean 300a8920 | Conversation offset 0 differed, 760 vs 332 | Conversation offset 1 differed, 3296 vs 417 |
| Opt1 fix a8b99131 | Conversation offset 1 differed, 1622 vs 417 | Conversation offset 8 differed, 6463 vs 16629 |

Offsets are zero-based. Both arms of every candidate comparison generated all 384 IDs. The reference also produced identical plain IDs across the two candidate comparisons. Spec 8 drifted in the identical-binary repeat and between candidate comparisons, so its differences cannot be attributed to either change. The short reference run generated six structured IDs. The cause of the drift remains unresolved.

The stock 180 W RTX 5060 Ti reached 3,938 MiB peak in the greedy runs. The 128 slots held 0.21 GiB of experts, 0.12 GiB was page-locked in host RAM, and 16.5 GiB was file-backed. Every fixture recorded positive expert-cache misses. Temperature was zero with 8,192 context, one running request and both adaptive swap counts zero. The raw archive includes engine logs, token arrays for candidate comparisons and GPU 0 telemetry.

This 16 GB tier leaves full residency and RAM PLE open for higher-memory sm_120 runners. The expert section alone is 16.88 GiB and the Q8_0 PLE table requires 20.27 GiB against a 15 GiB container limit. Checks before and after each run showed at least 16G available on the root filesystem. GPU 0 finished at 0% utilization and 2 MiB.
