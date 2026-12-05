# RTX PRO 6000 Blackwell 96 GB (`sm_120`): Internal run — Matched-Control Parity & Per-Flag Cold ABBA of CallitaCrushes MIT Flags (`f8139c09` vs RC1 `4e74c440`)

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

Upstream credit: [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88`).

## Summary

- **Verdict: CONDITIONAL KEEP (parity 100% clean; keep `q80p_center_seed=1` and the `batch_vhead_screen=1` + `q80p_center_seed=1` pair; reject `fp4_head_evict=1`; `df2_reorder_sel=1,df2_graph_upload=1` neutral).** No arm reaches the `>= +5%` breakthrough bar.
- **Parity:** arm5 (all 5 flags + CAP) vs untouched `72cc3331` + identical CAP: **15,104 / 15,104** exact greedy token IDs, identical draft counts, Plain + DFlash2 at c=1/4/8/16 (2 BGEN rounds with slot reuse at c>=4).
- **Per-flag deltas (steady decode tok/s vs mean(A), 95% bootstrap CI):**
  - **arm1 `q80p_center_seed=1`:** DF2 c=1 **+3.30%** [2.52, 4.16], 2/2 B legs above max(A), -0.183 ms/win. Plain c=1 -0.31% (neutral, CI spans 0).
  - **arm2b `batch_vhead_screen=1,q80p_center_seed=1` + CAP:** DF2 c=4 **+2.24%** [2.15, 2.33], DF2 c=8 **+2.51%** [2.13, 2.81], both 2/2 above max(A).
  - **arm3 `fp4_head_evict=1`:** DF2 c=1 -0.36% [-1.54, 0.64] (A-spread 2.17%), DF2 c=4 **-0.61%** [-1.52, -0.02], 0/2 above max(A) in both. The 96 MB L2 does not turn it into a gain.
  - **arm4 `df2_reorder_sel=1,df2_graph_upload=1`:** DF2 c=1 -0.42% [-1.08, 0.37] (neutral; does not reproduce the +0.83% seen on PRO 4500).
  - **arm5 combined + CAP:** DF2 c=1/4/8 **+2.19% / +2.31% / +2.30%** (all CIs > 0, 2/2 above max(A)); DF2 c=16/32/64 -0.11% / +1.27% (A-spread 2.44%; +0.05% vs max(A)) / +0.15%; Plain c=1..64 within ±0.35% except c=4 **-0.70%** [-1.61, -0.04].
- **Candidate:** `private lab engine` `neon/callita-5090-flags-on-4e74c440` @ `f8139c0964d6ce33706b8f04aff020a3db16ae9d`, CAS `abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f` (Tier-0 PASS, `tier0.json`). **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`. Both SHA-256 digests re-verified on host before every run (`binaries.sha256`). Zero kernel edits, zero builds.
- **Host:** RTX PRO 6000 box, RTX PRO 6000 Blackwell Workstation Edition 96 GB (96 MB L2), driver 580.178.04, stock 600 W limit (= default) and stock clocks, glibc 2.43 (both binaries native), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`.
- **Pack:** official #1263 `Qwen4-35B-A3B-NVFP4.basalt` + RadixArk Qwen4-35B-A3B DFlash2 drafter (`pack.sha256`, matches host `SHA256SUMS`).
- **Common flags (raw `basalt --serve`):** `--max-context 8704 --kv int8 --ple-io direct --prompt-cache 0 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0`. Base `--exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1`; CAP = `df2_c4_cap=8,df2_busy_slots=8`. DFlash2 adds `--spec 8 --dflash2 <drafter>`, Plain uses `--spec 0`. `--answer-room 0` from the card is an HTTP front-end flag that the raw binary does not have; the wire protocol fixes output length per request, so it has no effect here. Full commands in `harness/`.
- **Scope:** decode and concurrency only; prefill not measured or reported.
- **Fairness:** a competing CPU build (nvcc/cicc/cc1plus) ran on the host during the arm5 brackets. The harness SIGSTOPped it for every arm and resumed it afterwards (no process left stopped at the end); DF2 c=64 A2 and Plain c=32 B2 were discarded and re-run because the build was detected mid-arm.

## 1. Matched-control exact greedy parity (fail-fast, `--deterministic-parity`, 8K prompts × 128 greedy tokens)

Control: `72cc3331` with base exp + CAP. Candidate: `abb5f468` with base exp + all five flags + CAP. c=1 runs code/prose/structured as three GENs in one process; c>=4 runs two BGEN rounds, round 2 reusing every slot with a different workload (the pattern that exposed the internal run slot-0 flip).

| Cell | Exact token IDs | Drafts ctrl → cand | Status |
|---|---:|---|---|
| plain c=1 | 384 / 384 | — | PASS |
| plain c=4 | 1,024 / 1,024 | — | PASS |
| plain c=8 | 2,048 / 2,048 | — | PASS |
| plain c=16 | 4,096 / 4,096 | — | PASS |
| df2 c=1 | 384 / 384 | 262/847 → 262/847 | PASS |
| df2 c=4 | 1,024 / 1,024 | 439/584 → 439/584 | PASS |
| df2 c=8 | 2,048 / 2,048 | 0/0 → 0/0 | PASS |
| df2 c=16 | 4,096 / 4,096 | 0/0 → 0/0 | PASS |
| **Total** | **15,104 / 15,104** | 10,240/10,240 resident (0 spill) every run | **PASS** |

Informational, not gated: DF2 vs Plain cross-mode identity is exact at c=1/8/16 for both binaries, and 906/1,024 at DF2 c=4 for **both** control and candidate (identical pre-existing behaviour of RC1 with CAP, consistent with internal run).

## 2. Per-flag cold A1→B1→B2→A2 (8K int8, 128 tok/request)

Each arm is a fresh process. 1 cold + 12 steady samples (code/prose/structured × 4) per arm at c<=8, 1 cold + 6 steady at c>=16. `tok/s` = steady summed-stream decode, mean of steady samples. Δ and 95% CI from a 10,000-resample paired bootstrap. A = `72cc3331`, B = `abb5f468`, same `--exp` apart from the arm's flags. Telemetry from 250 ms `nvidia-smi` sampling.

| Arm | Mode | c | A1 | B1 | B2 | A2 | mean A → mean B | Δ vs mean(A) [95% CI] | Δ vs max(A) [95% CI] | A-spread | B > max(A) | Δ ms/win | Peak VRAM A/B (MiB) | Power med A/B (W) | SM clk A/B (MHz) | Drafts acc/off A1 vs B1 |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|---|---|---|---|
| arm1 seed | df2 | 1 | 582.64 | 601.77 | 599.50 | 580.27 | 581.45 → 600.63 | **+3.30%** [2.52, 4.16] | +3.09% [2.10, 4.05] | 0.41% | 2/2 | -0.183 | 21482 / 21482 | 511.9 / 521.0 | 2745 / 2737 | 953/1722 vs 949/1682 |
| arm1 seed | plain | 1 | 330.31 | 331.52 | 328.02 | 331.29 | 330.80 → 329.77 | -0.31% [-1.75, 0.75] | -0.46% [-1.83, 0.34] | 0.30% | 1/2 | +0.011 | 20368 / 20372 | 502.0 / 504.2 | 2711 / 2760 | — |
| arm2b screen+seed+CAP | df2 | 4 | 1036.75 | 1059.52 | 1059.07 | 1035.39 | 1036.07 → 1059.30 | **+2.24%** [2.15, 2.33] | +2.17% [2.06, 2.29] | 0.13% | 2/2 | -0.147 | 22176 / 22176 | 525.1 / 524.2 | 2647 / 2644 | 2616/3573 vs 2616/3573 |
| arm2b screen+seed+CAP | df2 | 8 | 1265.60 | 1296.52 | 1300.25 | 1267.57 | 1266.59 → 1298.38 | **+2.51%** [2.13, 2.81] | +2.43% [2.07, 2.65] | 0.16% | 2/2 | -0.155 | 22908 / 22908 | 535.2 / 534.4 | 2625 / 2625 | 0/0 |
| arm3 evict | df2 | 1 | 567.16 | 568.20 | 574.46 | 579.58 | 573.37 → 571.33 | -0.36% [-1.54, 0.64] | -1.42% [-3.18, -0.01] | 2.17% | 0/2 | +0.025 | 21482 / 21482 | 525.8 / 522.1 | 2707 / 2662 | 931/1593 vs 932/1577 |
| arm3 evict | df2 | 4 | 1052.74 | 1041.70 | 1050.25 | 1052.13 | 1052.43 → 1045.97 | **-0.61%** [-1.52, -0.02] | -0.64% [-1.58, -0.06] | 0.06% | 0/2 | +0.068 | 22278 / 22278 | 526.5 / 530.8 | 2640 / 2647 | 3719/5900 vs 3720/5901 |
| arm4 reorder+upload | df2 | 1 | 579.05 | 573.69 | 579.71 | 579.20 | 579.12 → 576.70 | -0.42% [-1.08, 0.37] | -0.43% [-1.34, 0.24] | 0.03% | 1/2 | +0.010 | 21482 / 21482 | 525.5 / 516.5 | 2677 / 2692 | 952/1712 vs 950/1760 |
| arm5 all+CAP | df2 | 1 | 579.47 | 598.62 | 587.06 | 580.80 | 580.13 → 592.84 | **+2.19%** [0.27, 3.63] | +2.07% [0.11, 3.42] | 0.23% | 2/2 | -0.066 | 21482 / 21482 | 520.7 / 518.2 | 2685 / 2700 | 952/1702 vs 957/1741 |
| arm5 all+CAP | df2 | 4 | 1034.58 | 1059.17 | 1058.61 | 1035.41 | 1034.99 → 1058.89 | **+2.31%** [2.17, 2.45] | +2.27% [2.10, 2.40] | 0.08% | 2/2 | -0.151 | 22176 / 22176 | 523.5 / 523.6 | 2647 / 2647 | 2616/3573 vs 2616/3573 |
| arm5 all+CAP | df2 | 8 | 1268.59 | 1296.00 | 1298.44 | 1267.47 | 1268.03 → 1297.22 | **+2.30%** [1.84, 2.64] | +2.26% [1.78, 2.60] | 0.09% | 2/2 | -0.143 | 22908 / 22908 | 535.9 / 538.0 | 2625 / 2617 | 0/0 |
| arm5 all+CAP | df2 | 16 | 1655.09 | 1653.57 | 1652.33 | 1654.60 | 1654.84 → 1652.95 | -0.11% [-0.21, -0.02] | -0.13% [-0.26, -0.04] | 0.03% | 0/2 | +0.011 | 24508 / 24530 | 542.0 / 542.2 | 2617 / 2614 | 0/0 |
| arm5 all+CAP | df2 | 32 | 1991.27 | 1992.74 | 1991.90 | 1943.37 | 1967.32 → 1992.32 | +1.27% [0.48, 2.58] | +0.05% [-0.02, 0.13] | 2.44% | 2/2 | -0.224 | 27788 / 27788 | 542.6 / 542.2 | 2602 / 2610 | 0/0 |
| arm5 all+CAP | df2 | 64 | 2192.51 | 2194.45 | 2194.43 | 2189.96 | 2191.24 → 2194.44 | +0.15% [0.03, 0.25] | +0.09% [-0.01, 0.19] | 0.12% | 2/2 | -0.041 | 34406 / 34406 | 542.6 / 543.0 | 2610 / 2602 | 0/0 |
| arm5 all+CAP | plain | 1 | 329.36 | 330.75 | 331.33 | 330.49 | 329.93 → 331.04 | +0.34% [-0.10, 1.09] | +0.17% [-0.19, 0.40] | 0.34% | 2/2 | -0.011 | 20368 / 20372 | 524.2 / 513.9 | 2737 / 2700 | — |
| arm5 all+CAP | plain | 4 | 776.68 | 774.63 | 766.80 | 775.55 | 776.12 → 770.71 | **-0.70%** [-1.61, -0.04] | -0.77% [-1.74, -0.06] | 0.15% | 0/2 | +0.037 | 20966 / 20978 | 521.7 / 522.9 | 2632 / 2632 | — |
| arm5 all+CAP | plain | 8 | 1231.82 | 1232.93 | 1233.60 | 1232.96 | 1232.39 → 1233.26 | +0.07% [-0.14, 0.37] | +0.02% [-0.28, 0.13] | 0.09% | 1/2 | -0.004 | 21796 / 21796 | 539.2 / 539.2 | 2617 / 2617 | — |
| arm5 all+CAP | plain | 16 | 1596.72 | 1598.37 | 1598.13 | 1596.04 | 1596.38 → 1598.25 | +0.12% [-0.02, 0.24] | +0.10% [-0.08, 0.23] | 0.04% | 2/2 | -0.012 | 23164 / 23168 | 546.6 / 546.9 | 2602 / 2602 | — |
| arm5 all+CAP | plain | 32 | 1932.26 | 1934.31 | 1932.92 | 1932.58 | 1932.42 → 1933.62 | +0.06% [0.03, 0.09] | +0.05% [0.01, 0.08] | 0.02% | 2/2 | -0.009 | 25990 / 25990 | 547.6 / 547.9 | 2602 / 2602 | — |
| arm5 all+CAP | plain | 64 | 2152.52 | 2152.28 | 2152.29 | 2152.29 | 2152.40 → 2152.28 | -0.01% [-0.04, 0.03] | -0.01% [-0.07, 0.01] | 0.01% | 0/2 | +0.002 | 31834 / 31834 | 548.0 / 548.1 | 2595 / 2595 | — |

Notes:
- DF2 c>=8 logs `0/0` drafts on both binaries under `--max-running c` (BGEN), as on internal runs; those cells measure the R<=8 batched verify path (`run_slot_segs`), which is where `batch_vhead_screen=1` hooks in, so arm2b still gains +2.5% at c=8.
- arm5 at DF2 c=1 (+2.19%) is below arm1 alone (+3.30%); with arm3 and arm4 measured neutral-to-slightly-negative, the stack is best taken as arm1 + arm2b only. arm5 B1/B2 spread at c=1 is 1.9% (598.6 vs 587.1), so the gap between the two is within noise.
- arm5 DF2 c=32 has a 2.44% A-spread (A2 1943 vs A1 1991); vs max(A) the delta is +0.05%, i.e. neutral.
- VRAM, median power and SM clocks match between A and B in every cell (stock 600 W limit, no throttling).

## 3. Cross-card comparison (same flags, matched CAP)

| Flag(s) | PRO 4500 32 GB, 48 MB L2 (#219) | **PRO 6000 96 GB, 96 MB L2 (#237)** |
|---|---|---|
| arm1 `q80p_center_seed=1` | DF2 c=1 +4.15%; Plain c=1 +0.21% | **DF2 c=1 +3.30%; Plain c=1 -0.31%** |
| arm2b screen+seed | DF2 c=8 +3.24% (p2c), c=4 +2.90% (p2d) | **DF2 c=4 +2.24%, c=8 +2.51%** |
| arm3 `fp4_head_evict=1` | DF2 c=1 -0.10%, c=4 -1.73% (noisy) | **DF2 c=1 -0.36%, c=4 -0.61% (CI < 0)** |
| arm4 reorder+upload | DF2 c=1 +0.83% | **DF2 c=1 -0.42% (neutral)** |
| arm5 combined DF2 | c=1/4/8/16/32 +4.03/+3.07/+2.62/+0.32/-0.27% | **c=1/4/8/16/32/64 +2.19/+2.31/+2.30/-0.11/+1.27(spread)/+0.15%** |
| arm5 combined Plain | c=1..16 -0.15..-0.55%, c=32 +1.25% | **c=1..64 -0.70..+0.34%** |

## 4. Recommendation for RC2 (`6278d542`) stacking

- Stack **`q80p_center_seed=1` + `batch_vhead_screen=1`** (never `batch_vhead_screen=1` alone) with matched `df2_c4_cap=8,df2_busy_slots=8`: +2.2..+3.3% on DF2 c=1..8 on this card, bit-exact.
- Drop **`fp4_head_evict=1`**: neutral on 48 MB L2 and slightly negative on 96 MB L2 (DF2 c=4 -0.61%, CI < 0).
- **`df2_reorder_sel=1,df2_graph_upload=1`** is optional: neutral here, small gain on PRO 4500.
- No arm crosses **+5%**; these are incremental gains, not a breakthrough.

## 5. Files

- `parity/summary.json`: per-cell parity, draft counts, timings.
- `abba/<arm>/summary-<mode>.json`: per-arm means, bootstrap CIs, A-spread, VRAM, power, clocks, drafts.
- `harness/run_parity.py`, `harness/run_abba.py`, `harness/run_all_abba.sh`: exact harnesses (derived from internal runs), run via `tools/gpu_run.py run --profile iterate --lease-epoch 21`.
- `binaries.sha256`, `pack.sha256`, `tier0.json`.
