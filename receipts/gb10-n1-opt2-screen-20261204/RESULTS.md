# DGX Spark #1 Opt2 screening

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)

Retain the existing full-residency control at `d7bb18fa`. All three isolated cherry-picks failed at least one protected timing cell in the stock harness. All three also failed the 256-slot pre-Opt1 parity check. No candidate advanced to a full server ABBA sweep or a combination build.

## Code timing at exactly 8,192 input tokens

One run per mode (2,200 MHz GPU clock limit, `nvidia-smi -lgc`), 192 output tokens, c1 before c4. The table gives c1 stream decode and c4 aggregate output over batch wall time in tok/s. GPU power limit readback was N/A. These single observations cannot resolve sub-percent effects.

| Arm | Tested commit | Plain c1 | Plain c4 | MTP c1 | MTP c4 |
|---|---|---:|---:|---:|---:|
| Control | `d7bb18fa` | 63.85 | 64.94 | 75.69 | 63.52 |
| Opt2a | `213b56db` | 64.54 | 64.86 | 79.76 | 64.03 |
| Opt2b | `e82321b1` | 64.07 | 64.93 | 79.93 | 63.35 |
| Opt2c | `0b3d5a82` | 64.09 | 64.95 | 79.64 | 63.44 |

The stock `speed_receipt.py --contexts 8192` generated 6,228 input tokens on this pack. At 400 output tokens the live control gave 80.52 MTP c1 and 101.93 MTP c4 aggregate. The older 157.30 c4 receipt had 0.138 s median TTFT. This one-repetition screen had 5.001 s and three concurrent requests prefilling the prompt, so the two aggregate values cover different prefill costs. The JSON includes every nominal-length cell and every reported decode-timing sample.

## Greedy identity

Full residency used 10,240 expert slots. Each candidate matched all 64 generated token IDs of the dedicated control fixture in both modes. At 512 slots all three also matched the control on the three plain native GEN fixtures. At this placement the identical control binary changed its own MTP output on all three fixtures across cold launches, including prose at token zero. This prevents attribution of the low-cache MTP differences to individual patches.

At 512 slots, repeated plain runs were bitwise stable for pre-Opt1, Opt1-combined and the retained control. Opt1-combined first differed from pre-Opt1 at token 14 on conversation and token 4 on prose. The structured fixture matched. The independent pre-Opt1 native control was `5a0b1968`. At the fleet fallback of 256 expert slots, Opt1-combined, the retained control and all three Opt2 candidates diverged in plain decoding. See the zero-based mismatch offsets and observed token IDs in the receipt. The first plain conversation token diverged on every tested build versus pre-Opt1. The pre-Opt1 binary repeated all 384 plain IDs at 256 slots, but its MTP repeat diverged on all three fixtures. Each engine realized 256 slots and exercised the host-backed expert path. The DGX Spark #1 pack SHA-256 differs from the published 5090 recipe pack. Comparisons here used one pack on one machine.

## Opt2a kernel timing

Gate/up plus SwiGLU, CUDA-event ABBA at NVFP4 2,048 × 512 with top-8 of 256 experts. The two builds used the same A3B fixture. All comparisons against the v1 fixture returned zero relative RMS difference.

| Rows | Control µs | Opt2a µs | Latency delta |
|---:|---:|---:|---:|
| 1 | 44.60 | 43.10 | -3.363% |
| 4 | 161.10 | 161.05 | -0.031% |
| 8 | 311.20 | 312.05 | +0.273% |

The one-row effect exceeded the spread of both pairs. At four and eight rows the two pairs overlapped.

Minimum MemAvailable across recorded jobs was 49.06 GiB. Every guarded job has a KiB minimum in the receipt. The 30-second timing timeout applied to each ready-server gate. Model loads and the native low-cache checks ran separately.

[Receipt and run settings](receipt.json) · [Generated token IDs](greedy-token-ids.json.gz)
