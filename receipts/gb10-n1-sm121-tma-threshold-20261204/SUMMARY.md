# DGX Spark #1 (GB10, sm_121) — `a3b_down_stream_min` Sweep on `40b560297b` (Queue 002)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Verdict: **REJECT** (keep default `a3b_down_stream_min=65`)

- **Binary:** `40b560297b5a9730c86497d266a8801aacdb2d17` (`sm_121a`)
- **Model:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2` (`--spec 8 --ple-io mapped --exp q80p_2048=1 --answer-room 0 --prompt-cache 0`)
- **Parity (`--deterministic-parity`, 3×512 = 1536 tokens vs `af7153c7` spec=0):**
  - `min=65`: **1536/1536 PASS** (0 diffs)
  - `min=129`: **1536/1536 PASS** (0 diffs)

## Root-Cause Finding

The apparent `+3.3%` c=1 gain to `100.77 tok/s` and `-7.6%` c=4 drop in prior Arm C (`a3b_down_stream_min=1000000`) were **non-deterministic speculative acceptance variance** (`dl` swinging `2.2–3.3` across `--reps 1` runs without `--deterministic-parity`).

| `a3b_down_stream_min` | c=1 stream (agg) | c=1 step rate (`tok/s / dl`) | c=1 mean `dl` | c=4 stream (agg) | c=8 stream (agg) |
|---|---:|---:|---:|---:|---:|
| `1` (force TMA) | 91.68 (60.81) | **38.61 stp/s** | 2.37 | 46.66 (90.90) | 29.35 (102.60) |
| `65` (default) | 97.51 (63.39) | **38.37 stp/s** | 2.53 | **48.53 (90.95)** | 29.48 (102.86) |
| `129` | 104.59 (66.31) | **37.72 stp/s** | 2.77 | 45.44 (90.22) | 29.36 (102.97) |
| `256` | 96.42 (62.97) | **37.95 stp/s** | 2.53 | 46.67 (91.90) | 29.17 (102.66) |
| `1000000` (disable TMA) | 100.77 (64.80) | **38.15 stp/s** | 2.63 | 44.85 (89.77) | 29.54 (103.09) |

### Controlled Deterministic c=1 A/B (`--deterministic-parity`, static tiers)
- `min=65`: code `79.84`, prose `77.31`, structured `83.62` → mean **80.26 tok/s** (agg `55.79`)
- `min=129`: code `76.39`, prose `78.09`, structured `85.70` → mean **80.06 tok/s** (agg `55.77`, **-0.25%**, flat)

No Pareto win exists from raising `a3b_down_stream_min`; retain default `65`.
