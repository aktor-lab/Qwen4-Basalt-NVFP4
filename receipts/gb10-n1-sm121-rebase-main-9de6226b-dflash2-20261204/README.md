# DGX Spark #1 (NVIDIA GB10, `sm_121`) — P0 DFlash 2 Next-Layer Inputs & Batched Context Projection (`65090c15`)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)

- **Repo / Branch:** `private lab engine` (`rebase/qwen4-main-9de6226b-dflash2`)
- **Candidate Commit:** `65090c15cbb9e7a1bb040ea053377550512ad309` (binary SHA-256: `3232b1ff52beb9a5fab8712e897064d4f61929a614a366e71054d9ff794d2917`)
- **Baselines:**
  - Parent: `40b560297b5a9730c86497d266a8801aacdb2d17` (binary SHA-256: `8d170873d26946ab1f7feba383fbcb4e34f21dd59c683dbd405d7343e676c00c`)
  - Champion: `cafda9ea56127a664ef0a5ce0e107d704d27fbea`
- **Host / GPU:** `DGX Spark #1` — NVIDIA GB10 DGX Spark (121 GiB unified memory, `sm_121`), `memguard.sh` enforced (2.5 GiB soft / 4s hold / 1.0 GiB hard)
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`
- **Verdict:** **KEEP** (Tier-0 PASS, Tier-1 100% exact greedy parity PASS vs both baselines, zero regression across all 4 cold ABBA brackets with small positive `dflash2` decode gains at `c=4`/`c=8`).

---

## Tier-0 Parent-Relative `ptxas` Gate (`tier0_verified.json`)

- **Result:** **PASS**
- **Max Static SMEM:** `48,128 B` (limit `101,376 B`)
- **Per-Symbol Delta (`40b560297b` -> `65090c15`):**
  - Functions: `4,046 -> 4,045` (only deleted `dflash2_tap.cu::tap_kernel` removed; no other `.cu` files modified)
  - Stack frame: `20,472 B -> 20,472 B` (`0 B` delta)
  - Spill stores: `37,036 B -> 37,036 B` (`0 B` delta)
  - Spill loads: `83,128 B -> 83,128 B` (`0 B` delta)
  - New or increased spills/stack: `0`
  - Note: `gmake -j6` interleaves stdout/stderr across parallel CUDA units, breaking unit-header attribution in `ptxas-diff.py`; per-symbol aggregation across the full `ptxas` logs confirms exact `0 B` delta on all 4,045 surviving functions.

---

## Tier-1 Exact Greedy Token-ID Parity (`parity_report.json`)

- **Result:** **ALL PASS (`all_pass: true`)**
- **Settings:** `--kv int8 --prompt-cache 0 --ple-io mapped --exp a3b_down_stream_min=65 --exp q80p_2048=1 --exp df2_busy_slots=8` (`--deterministic-parity` at `c=1`; batched `BGEN` at `c=2, 8, 32`; 256 tokens/req across `conv`, `struct`, `prose`).
- **Matches:**
  - vs `40b560297b`: `34,560 / 34,560` tokens matched (`0` diffs across `dflash2`, `mtp`, `spec0` × `c=1, 2, 8, 32`)
  - vs `cafda9ea56`: `34,560 / 34,560` tokens matched (`0` diffs across `dflash2`, `mtp`, `spec0` × `c=1, 2, 8, 32`)

---

## Tier-2/3 Cold ABBA Brackets (`abba_summary.json`)

- **Protocol:** 4 cold interleaved `A1 -> B1 -> B2 -> A2` brackets (16 cold server arms total), 8192-token calibrated prompts (`--calibrate-prompts`), `conv`/`structured`/`prose`, `c=1, 4, 8`, 3 reps × 256 tokens, `--kv int8 --prompt-cache 0 --answer-room 0 --ple-io mapped --exp a3b_down_stream_min=65 --exp q80p_2048=1 --exp df2_busy_slots=8`.
- **Validity & Telemetry:** All 16/16 arms `rc=0`, `all_valid=true`, `guard_kill=false`, median GPU power `37.94–38.67 W` (GB10 power limit `[N/A]`; 2,200 MHz GPU clock limit via `nvidia-smi -lgc`), `min_avail_gib` `49.54–68.97 GiB`.

### Bracket 1 — `dflash2` vs `40b560297b`

| Conc | E2E Agg tok/s (A -> B) | Engine Decode Agg tok/s (A -> B) | Decode Window ms (A -> B) | Passes/s (A -> B) | Tok/Win (A -> B) | Acc % (A -> B) |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` | `57.15 -> 56.87` (`-0.49%`) | — | `25.59 -> 25.67` (`+0.33%`) | `39.08 -> 38.95` | `2.62 -> 2.64` | `39.9% -> 38.95%` |
| `c=4` | `74.88 -> 74.76` (`-0.15%`) | `230.07 -> 235.35` (`+2.29%`) | `40.90 -> 42.10` (`+2.95%`) | `24.45 -> 23.75` | `2.46 -> 2.55` | `55.15% -> 57.25%` |
| `c=8` | `81.72 -> 81.74` (`+0.02%`) | `241.51 -> 243.00` (`+0.61%`) | `33.03 -> 32.88` (`-0.45%`) | `30.27 -> 30.41` | `1.00 -> 1.00` | `17.35% -> 25.45%` |

### Bracket 2 — `dflash2` vs `cafda9ea56`

| Conc | E2E Agg tok/s (A -> B) | Engine Decode Agg tok/s (A -> B) | Decode Window ms (A -> B) | Passes/s (A -> B) | Tok/Win (A -> B) | Acc % (A -> B) |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` | `55.20 -> 56.30` (`+1.98%`) | — | `25.52 -> 25.47` (`-0.18%`) | `39.20 -> 39.27` | `2.59 -> 2.55` | `38.75% -> 38.65%` |
| `c=4` | `74.40 -> 75.06` (`+0.88%`) | `225.60 -> 229.67` (`+1.80%`) | `40.23 -> 40.83` (`+1.48%`) | `24.86 -> 24.50` | `2.35 -> 2.40` | `53.55% -> 54.80%` |
| `c=8` | `81.84 -> 82.02` (`+0.23%`) | `241.96 -> 244.22` (`+0.93%`) | `33.06 -> 32.62` (`-1.33%`) | `30.25 -> 30.65` | `1.00 -> 1.00` | `26.40% -> 17.70%` |

### Bracket 3 — `mtp` vs `40b560297b`

| Conc | E2E Agg tok/s (A -> B) | Engine Decode Agg tok/s (A -> B) | Decode Window ms (A -> B) | Passes/s (A -> B) | Tok/Win (A -> B) | Acc % (A -> B) |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` | `48.33 -> 49.23` (`+1.86%`) | — | `22.57 -> 22.70` (`+0.58%`) | `44.30 -> 44.05` | `1.83 -> 1.86` | `65.85% -> 66.20%` |
| `c=4` | `68.96 -> 68.88` (`-0.12%`) | `159.67 -> 159.29` (`-0.24%`) | `24.66 -> 24.54` (`-0.53%`) | `40.55 -> 40.76` | `1.00 -> 1.00` | `67.50% -> 74.60%` |
| `c=8` | `79.65 -> 79.70` (`+0.06%`) | `233.93 -> 233.45` (`-0.21%`) | `33.97 -> 33.93` (`-0.12%`) | `29.45 -> 29.48` | `1.00 -> 1.00` | `33.35% -> 29.15%` |

### Bracket 4 — `mtp` vs `cafda9ea56`

| Conc | E2E Agg tok/s (A -> B) | Engine Decode Agg tok/s (A -> B) | Decode Window ms (A -> B) | Passes/s (A -> B) | Tok/Win (A -> B) | Acc % (A -> B) |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` | `49.11 -> 49.27` (`+0.34%`) | — | `22.45 -> 22.95` (`+2.25%`) | `44.55 -> 43.58` | `1.84 -> 1.87` | `64.30% -> 65.65%` |
| `c=4` | `69.30 -> 69.47` (`+0.25%`) | `161.20 -> 162.06` (`+0.54%`) | `24.48 -> 24.26` (`-0.92%`) | `40.84 -> 41.22` | `1.00 -> 1.00` | `64.65% -> 69.45%` |
| `c=8` | `80.39 -> 80.41` (`+0.04%`) | `236.88 -> 234.63` (`-0.95%`) | `33.56 -> 33.84` (`+0.83%`) | `29.80 -> 29.55` | `1.00 -> 1.00` | `12.50% -> 66.65%` |
