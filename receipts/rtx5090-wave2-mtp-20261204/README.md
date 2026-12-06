# RTX 5090 Wave 2 MTP screening

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).

All three candidates are held. At full residency A already diverges from the pre-Opt1 reference in conversation at token 9 (33 → 550) and in prose at token 0 (332 → 2) in both spec modes. The structured fixture matches. A contains Opt1 and subsequent changes, so this comparison alone does not isolate a particular commit.

The table gives completion tok/s over a shared wall clock, including prefill of 8,192 actual input tokens per stream. The fast gate covers c1 and c8. The c4 cell was measured separately on the same engine launch. All use MTP 8, 128 generated IDs per stream, full 10,240-slot placement, and a 450 W limit (600 W driver default). Draft GPU time is the mean per active call from the separate fixed-policy diagnostic.

| Build | c1 | c4 | c8 | Draft GPU ms | Peak MiB | Fast perf gate |
|---|---:|---:|---:|---:|---:|---|
| A `83afc1ce` | 129.6 | 177.0 | 191.4 | 1.154 | 23,562 | control |
| Opt3a `1ab56b42` | 129.5 | 176.4 | 191.3 | 1.154 | 23,562 | pass |
| Opt3b `6e029797` | 129.7 | 176.2 | 190.7 | 1.151 | 23,562 | pass |
| Opt3c `4fbd4461` | 129.5 | 176.1 | 190.4 | 1.153 | 23,562 | pass |

| Comparison | Full spec 0 | Full spec 8 | 256 spec 0 | 256 spec 8 | Controlled draft IDs and probability bits |
|---|---|---|---|---|---|
| A vs REF `9e738488` | diff | diff | diff | diff | control |
| Opt3a vs A | 384/384 | 384/384 | 384/384 | diff | 602 proposals across 263 rounds match |
| Opt3b vs A | 384/384 | 384/384 | diff | diff | 602 proposals across 263 rounds match |
| Opt3c vs A | 384/384 | 384/384 | diff | diff | 602 proposals across 263 rounds match |

The 256-slot spec 8 comparisons failed exact identity. Both REF/REF and A/A varied on rerun under identical flags. An additional REF repeat ended the structured fixture at 48 IDs. All arms also ran a fixed-length low-cache spec 8 check with EOS stopping disabled. The receipt includes IDs, lengths, first differences and host-expert activity. Low-cache spec 8 remains inconclusive for candidate attribution.

After all builds completed, a serial 256-slot plain-mode repeat produced these exact comparisons: A diff, Opt3a diff, Opt3b 384/384, Opt3c 384/384. A itself changed from the initial plain capture. Its logged GPU-over-PCIe share rose from 60.9% to 73.1% with the same 256 resident slots. The initial plain mismatches for Opt3b and Opt3c therefore do not establish candidate-induced divergence.

The live draft policy uses measured window time. Repeating A alone changed the sequence of window widths. The controlled diagnostic uses the engine’s existing untimed width-cost model for every build. Inputs include the three real fixtures and one seeded pseudorandom fixture. The receipt retains both the live-policy verdict and the controlled trace.

Closing A control measured 129.5/175.7/190.2 tok/s at c1/c4/c8. The 500 tok/s target was not reached in these end-to-end cells. No candidate qualified for cold ABBA, stacking, or the long-context follow-up.

The [JSON receipt](receipt.json) includes binary and pack hashes, raw greedy IDs, controlled draft traces, c1 acceptance counts and window timings, both control measurements, and the 2% gate results.
