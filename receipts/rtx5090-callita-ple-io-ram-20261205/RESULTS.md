# RTX 5090 32 GB (`sm_120a`): Zero-Compile `--ple-io ram` (no sudo) + `df2_c4_cap=8,df2_busy_slots=8` on RC1 `4e74c440` — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.
Upstream lever credit: [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88`), `recipe/launch_blackwell_5090_qwen4_nvfp4.sh` — run here **without** the upstream `sudo -n prlimit --memlock=unlimited` line.

## Summary

- **Verdict: KEEP (`B_ram`, `--ple-io ram`) as a zero-compile runtime lever on RTX 5090 box; `C_ram_cap8_busy8` CONDITIONAL (strong `c=4`, regresses `c=8`).** Card stays queued for the `RTX PRO 6000 box` confirmation run.
- **Binary:** untouched RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` (verified on host). Zero builds, zero kernel edits, all three arms on the identical binary.
- **Privilege / stock policy:** no `sudo`, no `prlimit`, stock clocks; GPU power limit left as found (450 W). `ulimit -l` = `8192` KiB (soft and hard).
- **PleReader startup (B/C legs, identical on all 8 RAM legs):**
  ```
  basalt: PLE table 20.27 GiB staged in anonymous RAM (MAP_HUGETLB unavailable (needed 10377 2 MiB pages, vm.nr_hugepages=0); transparent huge pages requested (MADV_HUGEPAGE), unbuffered)
  basalt: warning: PLE table lock incomplete (mlock failed (raise ulimit -l)): anonymous pages remain resident but unlocked
  basalt generate: PLE table loaded (not locked) (--ple-io ram) in 3.2 s
  ```
  The audit's unprivileged claim holds (soft mlock warning, table served from RAM, 3.1–3.2 s staging). **Correction to the audit:** the PLE table is **20.27 GiB**, not ~5.6 GiB. Host RAM "used" rises `3.1 -> 31.2 GiB` after load (`free -m`, `speed/*/free_m.txt`), so `--ple-io ram` needs roughly 20 GiB of free host RAM on top of the usual footprint.
- **Exact parity:** **100% bit-exact**, 11,264 / 11,264 tokens (B and C vs the A_direct oracle).
- **Speed (8K int8, cold bracketed A1→B1→C1→C2→B2→A2, prefill skipped):** `B_ram` gives a small, consistent HTTP stream gain (+0.5% plain `c=1`; +0.5…+1.1% DF2 `c=4..32`; both B legs above both A legs everywhere they gain); HTTP E2E is flat (±0.3%). DF2 `c=1` is inconclusive (A1/A2 spread 3.11%). `C_ram_cap8_busy8` adds **+7.58% stream / +3.27% E2E at `c=4`** and +1.5…+2.7% at `c=16..64`, but **−1.61% stream at `c=8`** (both C legs below both A legs).

## 1. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

Engine `--serve` sessions, 8K fixtures × 128 greedy tokens, `--deterministic-parity`, common flags `--kv int8 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts`, `--exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1[,df2_c4_cap=8,df2_busy_slots=8]`. Gate: `parity/gate_pass.json` (**PASS**; spec_0 5,632 / 5,632, spec_8 5,632 / 5,632).

| Mode | Comparison | c=1 solo | c=4 batch | c=8 batch | Status |
|---|---|---:|---:|---:|---|
| `--spec 0` | B_ram vs A_direct (oracle) | 1,280 / 1,280 | 512 / 512 | 1,024 / 1,024 | PASS |
| `--spec 0` | C_ram_cap8_busy8 vs A_direct (oracle) | 1,280 / 1,280 | 512 / 512 | 1,024 / 1,024 | PASS |
| `--spec 8` | A_direct DF2 vs A_direct `--spec 0` oracle | 1,280 / 1,280 | — | — | PASS |
| `--spec 8` | B_ram DF2 vs A_direct DF2 / vs `--spec 0` oracle | 1,280 / 1,280 (both) | 512 / 512 | 1,024 / 1,024 | PASS |
| `--spec 8` | C DF2 vs A_direct DF2 / vs `--spec 0` oracle | 1,280 / 1,280 (both) | 512 / 512 | 1,024 / 1,024 | PASS |

- Every parity session: 10,240 / 10,240 resident experts, 0 CPU experts, full batch overlap (4/4, 8/8), 0 BWAIT.
- Solo DF2 draft counts are identical across arms (876 / 2,912). C's batched draft accounting differs from A/B (the `df2_c4_cap` / `df2_busy_slots` policy changes how many drafts are offered at c=4/8); the target tokens remain identical.

## 2. Cold Bracketed ABBA (A1 → B1 → C1 → C2 → B2 → A2)

Each leg is a fresh `serve.server` on the identical binary: `--max-context 8704 --max-running 64 --kv int8 --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0`. Bench: `speed_receipt.py --profile iterate --contexts 8192 --workloads code,structured --reps 2 --max-tokens 200 --calibrate-prompts --cal-cache` (`cpt_source=cache`, all cells `valid`, prompt drift ≤ 0.66%). Values are code+structured means. "stream×c" = median per-stream decode × c; "E2E" = aggregate HTTP tok/s including prefill. Deltas are vs `mean(A1,A2)`; brackets are vs `max(A1,A2)`.

### Plain (`--spec 0`), c=1

| Metric | A1 | B1 | C1 | C2 | B2 | A2 | B vs A | C vs A | A spread |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HTTP stream decode | 333.37 | 335.14 | 335.28 | 335.31 | 335.29 | 333.72 | **+0.50%** (+0.45%) | **+0.53%** (+0.47%) | 0.10% |
| HTTP E2E | 187.04 | 187.06 | 186.74 | 186.78 | 186.81 | 186.82 | +0.00% (−0.06%) | −0.09% (−0.15%) | 0.12% |

### DFlash2 (`--spec 8`), c=1..64

| c | Metric | A1 | B1 | C1 | C2 | B2 | A2 | B vs A | C vs A | A spread |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | stream | 582.39 | 585.33 | 553.15 | 587.19 | 539.50 | 564.57 | −1.93% (−3.43%) | −0.58% (−2.10%) | **3.11%** |
| 1 | E2E | 242.92 | 243.16 | 238.16 | 243.48 | 234.85 | 239.08 | −0.83% (−1.61%) | −0.07% (−0.86%) | 1.59% |
| 4 | stream×c | 935.72 | 945.66 | 998.82 | 1,012.80 | 944.26 | 934.22 | **+1.07%** (+0.99%) | **+7.58%** (+7.49%) | 0.16% |
| 4 | E2E | 292.97 | 294.81 | 301.94 | 302.74 | 294.03 | 292.55 | +0.57% (+0.50%) | **+3.27%** (+3.20%) | 0.14% |
| 8 | stream×c | 1,187.16 | 1,199.76 | 1,163.88 | 1,170.80 | 1,197.00 | 1,185.68 | **+1.01%** (+0.95%) | **−1.61%** (−1.67%) | 0.12% |
| 8 | E2E | 315.61 | 316.67 | 316.89 | 317.41 | 316.01 | 315.20 | +0.30% (+0.23%) | +0.55% (+0.49%) | 0.13% |
| 16 | stream×c | 1,479.76 | 1,493.76 | 1,518.08 | 1,519.36 | 1,490.24 | 1,478.96 | **+0.85%** (+0.83%) | **+2.66%** (+2.63%) | 0.05% |
| 16 | E2E | 333.20 | 334.19 | 338.97 | 338.97 | 333.51 | 332.77 | +0.26% (+0.20%) | **+1.80%** (+1.73%) | 0.13% |
| 32 | stream×c | 1,755.04 | 1,768.00 | 1,782.08 | 1,781.76 | 1,759.68 | 1,755.84 | +0.48% (+0.46%) | **+1.51%** (+1.49%) | 0.05% |
| 32 | E2E | 347.95 | 348.34 | 350.56 | 350.43 | 347.81 | 347.43 | +0.11% (+0.04%) | +0.81% (+0.73%) | 0.15% |
| 64 | stream×c | 920.64 | 922.24 | 936.96 | 936.64 | 918.08 | 922.56 | −0.16% (−0.26%) | **+1.65%** (+1.54%) | 0.21% |
| 64 | E2E | 292.43 | 292.75 | 294.06 | 293.91 | 292.33 | 292.48 | +0.03% (+0.02%) | +0.52% (+0.52%) | 0.02% |

- **DF2 `c=1` is noise-dominated:** structured medians swing 586–662 tok/s between legs of the same arm (acceptance variance over 2 reps), giving a 3.11% A1/A2 spread. Treat the B/C `c=1` DF2 deltas as inconclusive; re-measure on RTX PRO 6000 box with more reps.
- The prefill-subtracted "agg decode" column of `speed_receipt.py` is omitted here: at c≥8 it swings 11–31% between A1 and A2 and is not usable as evidence (raw values in `speed/audit_summary.json`).
- **Residency / telemetry:** plain legs are 10,240 / 10,240 resident with peak VRAM 20,674 MiB on all arms. DF2 legs hit the known RC1 32 GB high-concurrency expert cliff on **all three arms** (min 8,420 slots, 17.7–18.9 CPU experts/layer at c=64, peak VRAM 31,056 MiB), which `f17a3420` addresses separately. Active median SM clock is 2,707–2,865 MHz, power 429–448 W, max temperature 58–68 °C.

## 3. Interpretation

- `--ple-io ram` removes synchronous O_DIRECT PLE reads from the verifier's batch staging. On this host the effect is real but small: about +0.5% plain `c=1` and +0.5…+1.1% DF2 `c=4..32` per-stream decode, with E2E unchanged because 8K prefill dominates wall time. The likely reason the gain is small is that the 20.27 GiB table was largely already in the OS page cache under `direct` on a 94 GiB host, and the NVMe reads are short relative to a 3–14 ms window. Hosts with slower NVMe or a colder page cache should benefit more.
- **Cost:** about 20.3 GiB of resident anonymous host RAM per engine, unlocked (pageable under memory pressure, because `ulimit -l` is 8 MiB). Plan the recipe for hosts with at least 48 GB of free RAM.
- **`df2_c4_cap=8,df2_busy_slots=8` on raw `4e74c440`** helps `c=4` a lot (+7.6% stream, +3.3% E2E) and `c=16..64` moderately, but regresses `c=8` by −1.6%. That is consistent with the audit note that raw 4e74c440 lacks the `09515a45` ring-reset fix. It is better taken from Strike #2 (`9fcf99f2`, where `df2_busy_slots=8` is already the sm_120 default) than set as a recipe flag on RC1.

## 4. Reproduction & Files

- **Hardware:** RTX 5090 32 GB (`sm_120a`, 170 SMs), driver 610.43.02, Debian kernel 6.12, THP `always`, `vm.nr_hugepages=0`, 94 GiB RAM.
- **Model / drafter:** `Qwen4-35B-A3B-NVFP4.basalt`, profile `qwen4exp-40x256.prof`, DFlash2 `RadixArk--Qwen4-35B-A3B-Dflash2`.
- **Files:**
  - `binaries.sha256`, `host_env.txt` (`ulimit -l`, THP, power limit)
  - `harness/{parity-ad56ad.py,abba-867cc9.py}`
  - `parity/{gate_pass.json,spec0-summary.json,spec8-summary.json}` and per-session `cmd.json`
  - `speed/{audit_summary.json,cal_cache.json}`
  - `speed/{plain,df2}-8k-{A1,B1,C1,C2,B2,A2}/{receipt.json,residency.json,leg_done.json,command.txt,bench-command.txt,ple_log.txt,free_m.txt}`

*Credits: zero-compile `--ple-io ram` lever from `CallitaCrushes/blackwell-builder-lab` (MIT License, Copyright (c) 2026 CallitaCrushes), audited in internal run. Qwen4 Track 1 equal collaborators: Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).*
