# DGX Spark #1 GB10 Wave-3 warmed gates and greedy identity

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

Both candidates passed the 30-second fast gate with zero timed elastic-KV resizes. Neither qualified for a cold ABBA sweep or promotion. The 256-slot MTP control diverged on the first conversation ID in two launches of the identical REF binary.

Equal collaborators are Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).

| Pinned engine | Spec 0 c1 tok/s | Spec 0 c8 tok/s | Fast gate |
|---|---:|---:|---|
| REF `9e738488` | 12.465796 | 14.119519 | Control |
| Opt2 clean `300a8920` | 12.559279 | 14.111728 | PASS, 21.61 s |
| Opt1 fix `a8b99131` | 12.428165 | 14.117233 | PASS, 21.67 s |

Rates are single-probe aggregate output tokens per wall second including prefill. Each arm ran an untimed eight-slot batch of 8,192 input IDs per slot, with the same temperature-zero, 32-token decode cap as the measured cells. Warmup and timed prompts used different sections of the same prefill fixture. All timed streams supplied exactly 8,192 IDs. Both candidates also matched all 16 short reference IDs in each of spec 0 and spec 8.

The previous elastic sessions gave back KV memory when requests completed. For this gate, the pinned engine's `--vram-elastic` option backed each slot's KV at startup. The eight performance slots each had 9,216 positions, enough for the measured input and output. All builds retained 10,240 resident experts. The separate short-ID spec-8 process used one slot, direct PLE I/O and memory-mapped experts. Per-mode settings were identical across builds. The engine-log offsets taken immediately after warmup delimit the timed resize check.

| Candidate | Full plain | Full MTP | 256-slot plain | 256-slot MTP |
|---|---|---|---|---|
| Opt2 clean | conv ID 37, [1857] → [8418] | conv ID 37, [1857] → [8418] | conv ID 0, [760] → [1206] | Inconclusive (conv ID 0, [8160] → [5612]) |
| Opt1 fix | 384/384 | 384/384 | 384/384 | Inconclusive (conv ID 97, [25] → [15]) |

Entries with differing IDs give the zero-based offset and the REF → candidate token. The control at 256 slots repeated 384/384 plain IDs. In MTP, its first conversation ID was 8160 on the first launch and 1206 on the second. It generated 377 and 384 IDs across the three requests. A low-cache MTP A/B trace therefore cannot assign a divergence to a candidate. All ten comparisons ran with RAM PLE and both adaptive swap counts at zero. Full runs reported all experts resident. Both sides of every low-cache comparison logged host expert activity. The machine receipt retains per-fixture lengths, first differences, and per-launch hit/lookups and offload counts.

The existing Opt1 A3B kernel ctest passed in 0.70 s on this GB10. Cold A1/B1/B2/A2 medians for c1 and c8 at spec 0 and spec 8 remain unavailable for both candidates. The warmed throughput samples do not establish a replicated win.

Minimum sampled MemAvailable was 48.421806 GiB over all thirteen guarded jobs. The watchdog used a 2.5 GiB soft floor for four seconds and a 1.0 GiB hard floor. The 2,200 MHz GPU clock limit (`nvidia-smi -lgc`) was unchanged. Telemetry sampled 208–2197 MHz SM and 40.91 W peak. The driver reports N/A for the power cap and memory clock.

[Structured receipt](receipt.json) · [Pinned screen config](../../configs/gb10-n1-wave3-warmed.toml) · The raw logs are not published; they record machine-specific paths.

Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>
