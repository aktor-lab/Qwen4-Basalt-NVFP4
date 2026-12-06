# RTX 5090 32 GB (`sm_120`, 96 MB L2): Internal run — Per-Flag Cold ABBA of CallitaCrushes MIT Decode+Concurrency Flags (`f8139c09` vs RC1 `4e74c440`)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

Upstream credit: [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88`).

## Summary

- **Parity (exact card, `fast_gate.py --quality-mode exact --parity-first`): PASS.** 59,904 / 59,904 greedy token IDs in `--spec 0` and 59,904 / 59,904 in DFlash2 `--spec 8`, every arm (cand0, arm1, arm2b, arm3, arm4, arm5) vs untouched `72cc3331` + the same control exp, solo c=1 and batch c=4/8/16/32 (`parity/gate_pass.json`, `parity/spec{0,8}-summary.json`). No flag breaks parity.
- **Per-flag verdicts (primary metric: median per-stream decode tok/s, mean of code+structured, Δ vs mean(A1,A2)):**

| Flag | Arm tested | Verdict | Basis |
|---|---|---|---|
| `q80p_center_seed=1` | arm1 | **KEEP** | DF2 c=1 +6.65% (2/2 B > max A, server ms/win -2.6%, E2E +2.67%); Plain c=1 0.00%. A-spread 5.87% (DF2 draft acceptance drifts run to run) so the magnitude is uncertain, but the direction matches PRO 4500 (+4.15%) and PRO 6000 (+3.30%). No ≥2% regression anywhere. |
| `batch_vhead_screen=1` | arm2b (paired with `q80p_center_seed=1`) | **KEEP (as pair only)** | DF2 c=4 +1.93% (2/2 > max A), c=8 +2.33% (2/2 > max A, A-spread 0.51%), c=16 +0.05%, c=32 +0.23%; DF2 c=1 **-1.59%** (2/2 < min A, below the 2% reject bar); Plain c=8 -0.18%. Never enable without the seed flag (internal run). |
| `fp4_head_evict=1` | arm3 | **REJECT** | DF2 c=1 **-2.05%** (2/2 < min A, A-spread 0.55%) ≥ 2% regression; DF2 c=4 +0.42%. Same direction as PRO 6000 (REJECT); 96 MB L2 does not make it pay. |
| `df2_reorder_sel=1` | arm4 (with `df2_graph_upload=1`) | **INCONCLUSIVE** | DF2 c=1 +1.17% with B legs split (B1 -0.6%, B2 +3.0% vs mean A; 1/2 above max A, 1/2 below min A). Neutral on PRO 6000 as well. |
| `df2_graph_upload=1` | arm4 (with `df2_reorder_sel=1`) | **INCONCLUSIVE** | Same panel as above; the two flags were not isolated from each other. |

- **Combined arm5 (all five flags + CAP):** DF2 c=1/4/8 **+4.05% / +2.09% / +1.99%** (2/2 > max A at each, A-spread ≤ 0.25%), c=16/32 -0.11% / -0.13%; Plain c=1/4/8/16/32 -0.06% / -0.82% / -0.44% / -0.30% / -0.15% (all within ~1% noise). Informational: this stack includes the rejected `fp4_head_evict=1`.
- **Recommended stack for RC2 on sm_120 (RTX 5090 box):** `q80p_center_seed=1,batch_vhead_screen=1` with matched `df2_c4_cap=8,df2_busy_slots=8`; drop `fp4_head_evict=1`; `df2_reorder_sel`/`df2_graph_upload` optional (no measured gain).
- **No arm reaches the ≥ +5% breakthrough bar with a clean A bracket** (arm1's +6.65% has a 5.87% A-spread).

## Setup

- **Candidate:** `private lab engine` `neon/callita-5090-flags-on-4e74c440` @ `f8139c0964d6ce33706b8f04aff020a3db16ae9d`, CAS `abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f`. **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`. Both re-verified with `sha256sum -c binaries.sha256` on host before the resume. Zero builds, zero kernel edits.
- **Host:** RTX 5090 box, RTX 5090 32 GB, driver 610.43.02 / CUDA UMD 13.3. Power limit read as **450 W** (default 600 W) in `host_env.txt` at the start of the run; it was not changed by this job. Active-leg medians ~425-450 W, SM 2,685-2,872 MHz, max 68 °C. Identical for A and B legs in each bracket.
- **Serving:** `serve.server` front-end over the raw binary, `--max-context 8704 --max-running 32 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0`. Control exp (both sides): `a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1,df2_c4_cap=8,df2_busy_slots=8`; B adds the arm delta. DF2 = `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2`, Plain = `--spec 0`. Exact commands per leg in `abba/<panel>/<leg>/command.txt` and `bench-command.txt`.
- **Bench:** `harness/speed_receipt.py --profile iterate`, 8K context (8,236-8,249 prompt tokens, calibrated, ≤1% drift), 200 greedy tokens, code + structured workloads × 2 reps, fresh server per leg, order A1→B1→B2→A2. Decode and concurrency only; prefill not reported.
- **Residency:** 10,240/10,240 expert slots on every leg, 0 CPU experts, 0 BWAIT. Peak VRAM identical A vs B within 10 MiB (22.3 GB c=1 DF2, 27.7 GB DF2 c=32, 25.9 GB Plain c=32).

## Per-panel table (median per-stream decode tok/s, mean of code+structured)

| Panel | c | A1 | B1 | B2 | A2 | Δ vs mean A | A-spread | B > max A | B < min A | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| arm1 seed DF2 | 1 | 606.21 | 627.85 | 628.34 | 571.62 | **+6.65%** | 5.87% | 2/2 | 0/2 | +2.67% |
| arm1 seed Plain | 1 | 333.31 | 333.50 | 333.17 | 333.35 | 0.00% | 0.01% | 1/2 | 1/2 | -0.04% |
| arm2b screen+seed DF2 | 1 | 575.26 | 569.12 | 560.23 | 572.39 | -1.59% | 0.50% | 0/2 | 2/2 | -0.91% |
| arm2b screen+seed DF2 | 4 | 249.81 | 254.26 | 251.88 | 246.76 | +1.93% | 1.23% | 2/2 | 0/2 | +0.59% |
| arm2b screen+seed DF2 | 8 | 146.89 | 150.00 | 149.86 | 146.15 | **+2.33%** | 0.51% | 2/2 | 0/2 | +0.44% |
| arm2b screen+seed DF2 | 16 | 93.12 | 92.89 | 93.08 | 92.76 | +0.05% | 0.39% | 0/2 | 0/2 | -0.03% |
| arm2b screen+seed DF2 | 32 | 55.82 | 55.81 | 55.95 | 55.68 | +0.23% | 0.25% | 1/2 | 0/2 | 0.00% |
| arm2b screen+seed Plain | 8 | 140.64 | 140.43 | 140.38 | 140.66 | -0.18% | 0.02% | 0/2 | 2/2 | -0.04% |
| arm3 evict DF2 | 1 | 613.86 | 605.03 | 594.24 | 610.46 | **-2.05%** | 0.55% | 0/2 | 2/2 | -0.84% |
| arm3 evict DF2 | 4 | 243.13 | 244.15 | 243.97 | 242.94 | +0.42% | 0.08% | 2/2 | 0/2 | +0.18% |
| arm4 reorder+upload DF2 | 1 | 614.36 | 612.97 | 633.82 | 618.03 | +1.17% | 0.60% | 1/2 | 1/2 | +0.49% |
| arm5 all DF2 | 1 | 581.83 | 602.36 | 608.65 | 582.04 | **+4.05%** | 0.04% | 2/2 | 0/2 | +1.44% |
| arm5 all DF2 | 4 | 251.94 | 256.45 | 257.31 | 251.32 | **+2.09%** | 0.25% | 2/2 | 0/2 | +0.56% |
| arm5 all DF2 | 8 | 145.02 | 148.41 | 147.72 | 145.32 | **+1.99%** | 0.20% | 2/2 | 0/2 | +0.39% |
| arm5 all DF2 | 16 | 93.81 | 93.81 | 93.57 | 93.78 | -0.11% | 0.03% | 0/2 | 1/2 | -0.08% |
| arm5 all DF2 | 32 | 55.72 | 55.60 | 55.60 | 55.62 | -0.13% | 0.18% | 0/2 | 2/2 | -0.09% |
| arm5 all Plain | 1 | 333.25 | 333.58 | 333.53 | 334.23 | -0.06% | 0.29% | 0/2 | 0/2 | -0.33% |
| arm5 all Plain | 4 | 192.04 | 192.87 | 188.74 | 192.73 | -0.82% | 0.36% | 1/2 | 1/2 | -0.49% |
| arm5 all Plain | 8 | 140.34 | 140.29 | 139.66 | 140.84 | -0.44% | 0.35% | 0/2 | 2/2 | -0.50% |
| arm5 all Plain | 16 | 90.53 | 90.75 | 90.54 | 91.31 | -0.30% | 0.86% | 0/2 | 0/2 | -0.32% |
| arm5 all Plain | 32 | 53.34 | 53.11 | 53.41 | 53.34 | -0.15% | 0.02% | 1/2 | 1/2 | -0.20% |

E2E Δ = `median_agg_tok_s` (includes TTFT/prefill). Full per-cell data in `abba/analysis.json` (`harness/analyze-0f110f.py`).

Server-side c=1 ms/window (only meaningful on c=1-only panels): arm1 DF2 5.068 → 4.936 (-2.6%), arm3 DF2 11.416 → 11.353 (-0.55%), arm4 DF2 5.279 → 5.103 (-3.33%), Plain c=1 ±0.01%.

## Caveats

- `median_agg_decode_tok_s` is unstable at c ≥ 4 in this receipt format (A-spreads of 30-60%) and is not used for verdicts; per-stream decode and E2E agg are.
- DF2 c=1 draft acceptance varies between legs of the same binary (arm1: A1 55.5% vs A2 59.0%), which is why arm1's A-spread is 5.87%. Greedy output is still bit-exact (parity above).
- arm2b DF2 c=1 is -1.59% here, while PRO 4500 measured +5.74% for the same pair at c=1; the c=4/8 gains reproduce on all three cards.
- Paused mid-run for an owner demo; only the incomplete `arm5-plain-c1to32/A2` leg was re-run (fresh server, same binaries and harness). All other legs are from the original run.

## Files

- `binaries.sha256`, `host_env.txt`
- `parity/` — `gate_pass.json`, `spec0-summary.json`, `spec8-summary.json`, per-arm `cmd.json` + `rows.json`
- `abba/<panel>/<leg>/` — `receipt.json`, `leg_done.json`, `command.txt`, `bench-command.txt`; `abba/analysis.json`; `abba/cal_cache.json`
- `harness/` — `abba-3afdfd.py`, `analyze-0f110f.py`, `parity-fb51d4.py`, `speed_receipt.py`, `fast_gate.py`, `cas_toolchain.py`
- `fixtures/manifest.json` (token-ID fixtures stay on host)
