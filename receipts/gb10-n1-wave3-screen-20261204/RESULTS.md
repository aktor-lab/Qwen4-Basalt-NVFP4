# DGX Spark #1 GB10 Wave-3 screen

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

Both candidates reached the 30-second fast-gate cutoff during c8. Neither qualified for a cold ABBA sweep or promotion. Opt1 passed the A3B kernel ctest in 0.70 s. Candidate greedy identity and a Wave-4 stack remain unverified.

Equal collaborators are Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).

| Pinned build | Spec 0 c1 | Spec 0 c8 | Short spec 0 / 8 IDs | Min MemAvailable during fast gate |
|---|---:|---:|---|---:|
| REF `9e738488` | 12.286738 | 11.966789 | 16 / 16 captured independently | 32.565 GiB |
| Opt2 clean `300a8920` | 12.042337 | incomplete | stage unreached | 33.621 GiB |
| Opt1 fix `a8b99131` | 12.356138 | incomplete | stage unreached | 34.563 GiB |

Rates are single-probe aggregate output tok/s including prefill. Each request supplied exactly 8,192 integer input IDs from the pinned prefill fixture. At c1 REF returned 32 tokens in 2.604434 s. At c8 it returned 251 in 20.974716 s across eight requests. This short-output measurement includes serial prompt admission on GB10. ABBA medians for c1 and c8 at spec 0 and spec 8 are unavailable for both candidates.

Both candidate logs end after admission of slot 6 (zero-based) in c8. Opt2's longest logged elastic KV resize was 4983.7 ms and Opt1's was 6301.2 ms. REF's longest was 1716.4 ms. The delays coincided with the timeouts. This screen does not isolate a kernel regression from runtime allocation variability.

The reference and both candidates reported 10,240 primary expert slots and full residency. The separate ready spec-8 short-ID engine used direct PLE I/O and memory-mapped experts to fit alongside the spec-0 engine, with identical per-mode settings across builds. The requested 256-slot A/A and A/B checks, host-expert exercise, full 384-ID checks, and acceptance/window-speed receipts were downstream of the fast gate.

All guarded invocations used 2.5 GiB soft, 4 s hold, and 1 GiB hard thresholds. The run-wide sampled minimum was 32.564892 GiB. Clock sampling across build and test (2,200 MHz GPU clock limit, `nvidia-smi -lgc`) recorded 201–2197 MHz SM and 39.87 W peak. The driver reports N/A for the power cap and memory clock.

During reference setup the two RAM-PLE processes caused memory pressure. A separate preliminary reference attempt encountered a legitimate EOS at 29 tokens. Those attempts supplied no scored rates. The final reference and candidates shared the same ready-engine configuration, warmup and EOS accounting. A preflight saw the previous process exit after the Opt2 deadline and deferred the Opt1 kernel invocation until GPU idle was confirmed.

[Machine receipt](receipt.json) · [Screen config](../../configs/gb10-n1-wave3-screen.toml) · The raw logs are not published; they record machine-specific paths.

Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>
