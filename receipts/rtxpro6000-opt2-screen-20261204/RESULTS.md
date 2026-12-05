# RTX PRO 6000 box RTX PRO 6000 Opt2 screen

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)

**All three candidates failed low-cache greedy parity.** Opt1-combined already diverged at the first conversation token. The rebased comparison build is private Basalt commit `83afc1ce` (`d7bb18fa` applied to `e01abc3e`). No candidate qualified for a full 8K/64K ABBA sweep, a detailed GPU-stage sweep, or an Opt3 stack.

## Stock-clock speed gate

RTX PRO 6000 Blackwell Workstation Edition, GPU 0, 600 W power limit. MTP `--spec 8`, code, temperature 0, 400-token cap, one measured batch per cell. The 8192 setting in `speed_receipt.py` produced 6,228 actual prompt tokens. Stream rates measure generation after first text. Aggregate rates include prompt processing and use common batch wall time.

| Build | Source → tested commit | c1 stream tok/s | c8 stream tok/s | c8 aggregate tok/s | Peak GPU MiB |
|---|---|---:|---:|---:|---:|
| Opt2 control | d7bb18fa → 83afc1ce | 365.13 | 131.13 | 593.34 | 23,672 |
| Opt2a grouped NVFP4 | 14fd9f23 → 313db16a | 363.61 | 130.06 | 588.52 | 23,672 |
| Opt2b shared quant | 8c1d00d3 → 08779ecb | 364.14 | 129.73 | 589.07 | 23,670 |
| Opt2c draft copy | 8c41b59b → 86b55f1b | 361.40 | 132.82 | 594.26 | 23,672 |

All three cleared the 2% speed regression threshold against the same-session control. Each candidate's cold start through the speed receipt took about 23 seconds. Native plain and MTP parity used separate launches. The fast-gate JSON's `elapsed_s` measures comparison of collected results. Peak GPU usage was sampled every 200 ms.

The historical champion's c8 result was 153.24 stream and 1,193.43 aggregate tok/s. The short gate goes straight from c1 to c8 and takes one sample. Its control logged eight full 6,228-token prompt reads and one near-complete reuse across those two cells. The historical c8 cell followed c4, used three repetitions and had a 0.071 s median TTFT against 2.341 s here. Different cache histories and first-token latencies make the two aggregate rates unsuitable for measuring a code change.

## Exact native token IDs

Each fixture used native `GEN 128 temperature=0` on the same pack and rank profile. With all 10,240 experts resident, each candidate matched all 384 champion IDs in plain mode and another 384 in MTP. Opt2a's grouped-kernel test on eight A3B rows had zero failures and zero relative RMS difference. Its v1/new microtimes were 47.3/48.0 µs per call.

At 128 resident slots, the gate used int8 KV, direct PLE, disabled adaptive swaps and 8,192 context. All launches filled exactly 128 slots. The routing logs verify host-expert activity on each fixture. The table shows the first differing zero-based offset per fixture against the RTX 5090 control source `9e738488`, freshly built on RTX PRO 6000 box. A dash means exact equality through the end of the fixture.

| Build | Plain conv / struct / prose | MTP conv / struct / prose |
|---|---|---|
| Opt1-combined e01abc3e | 0 / — / 2 | 0 / 1 / 0 |
| Opt2 control 83afc1ce | 0 / — / 1 | 0 / 1 / 2 |
| Opt2a | 0 / — / 1 | 0 / 1 / 2 |
| Opt2b | 0 / — / 1 | 0 / 1 / 0 |
| Opt2c | 0 / — / 1 | 0 / 1 / 2 |

In plain mode the reference produced conversation token **13962**. Opt1, the Opt2 control and every candidate produced **33**. A separate control built from `e01abc3e` with `e25767aa` reverted matched all 384 plain IDs from `9e738488`. This places the repeatable plain failure at Opt1 in this lineage.

Low-cache MTP also varied across identical-binary cold starts. The `9e738488` repeat first differed on conversation token 19. Its structured output ended at 52 IDs on the repeat and 128 IDs on the first run. The Opt2 control also changed its structured and prose outputs across starts. Individual MTP mismatches cannot establish a candidate-specific cause.

## Gate timing

With `--decode-timing`, each speed gate emitted one group of 256–266 completed windows. The following values are milliseconds per window. Parentheses give the difference from the live control.

| Build | Window | Commit | Draft | Between windows |
|---|---:|---:|---:|---:|
| Opt2 control | 5.68 | 0.58 | 0.05 | 1.11 |
| Opt2a | 5.89 (+0.21) | 0.62 (+0.04) | 0.05 (0.00) | 8.19 (+7.08) |
| Opt2b | 5.75 (+0.07) | 0.57 (−0.01) | 0.18 (+0.13) | 1.19 (+0.08) |
| Opt2c | 5.98 (+0.30) | 0.62 (+0.04) | 0.04 (−0.01) | 1.02 (−0.09) |

Opt2a's 8.19 ms between-window value is an outlier. The groups span different mixes of work, averaging 6.76–7.34 rows per window. The inter-window counter includes host gaps. A single group cannot attribute that outlier or the smaller changes to a kernel.

The reproduction config pins the model, profile, harness and tier settings. The manifest contains binary and fixture digests. The JSON receipts retain exact IDs, per-fixture host activity, fast-gate decisions and window groups. Opt2b and Opt2c used isolated rebuilds after unrelated edits appeared in a shared checkout. The discarded binaries contributed no published measurements.
