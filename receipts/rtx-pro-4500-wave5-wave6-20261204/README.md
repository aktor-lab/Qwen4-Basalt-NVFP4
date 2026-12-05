# RTX PRO 4500 Wave-5 / Wave-6 / Wave-7 DFlash2 Screening & Stack Receipt

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- **Workstation:** `RTX PRO 4500 box`, NVIDIA RTX PRO 4500 Blackwell (32 GB GDDR7, `sm_120`, 82 SMs, 896 GB/s spec / 745.3 GB/s measured, 64.0 MiB L2 / 40.0 MiB `maxPersistingL2`, 31.2 GiB host RAM).
- **Serving & Guardrails:** `--kv int8 --ple-io direct --expert-cache 10240 --max-running 4`, wrapped in `experiment_guard.py --timeout 420`, hard NVML board VRAM cap `<= 27 GiB` (`27,648 MiB`), quiet CPU (`pgrep -x cmake|ninja|nvcc|cc1plus|ptxas`) enforced before every timed run, stock automatic P0/P1 clocks (no manual OC, clock locks, or power caps).
- **Winning Combined Stack:** [`Maxrio9/basalt-lab`](https://github.com/Maxrio9/basalt-lab) branch `lane2/pro4500-dflash2-wave6-stack` (`3f500648`, combining `79862116` + `3075c5f2` + `ce4ef1ac` + `df24e4d2`, run with `--exp df2_solo_policy=0`).

## 1. Unit Parity Gates (Prebuilt, Guarded)

| Branch | Commit | Test | Result | Observed Output |
|---|---|---|---|---|
| `wave6/ka3b-q80p-vhead-2048` | `df24e4d2` | `q80_vhead_parity 20000 3` | **PASS** | `2048 4+4+seed q80p_vhead K 1/20 ncols 8: ok (top_bad 0 below 0 above_kth 0)`, `q80_vhead_parity: OK` |
| `wave6/ka3b-fp4-dense-kbt16-draft` | `c7325676` | `fp4_dense_tma_test` | **REJECT** | `fp4 dense small-M (8/16/48/64) + product3 bitwise matches kBT=256: NO`; `FAIL` -> full-model run skipped |

## 2. Full-Model Greedy Parity Gates (6/6 Short & c=4 Batch, 512/512 IDs)

Every branch reaching full-model screening matched pinned `9e738488` plain (`ref-full-0`, `ref-full-0-batch`) **AND** its own plain `--spec 0` output `4/4` (`512/512` IDs) across `short` (`c=1`) and `batch` (`c=4`) at `spec=0`, `t=8`, `t=16` with `10,240/10,240` resident slots.

| Candidate / Stack | Commit | Extra `--exp` | Short c=1 (`spec 0 / t8 / t16`) Peak MiB | Batch c=4 (`spec 0 / t8 / t16`) Peak MiB | Slots | Parity |
|---|---|---|---|---|---:|---|
| `wave5/dflash2-while-loop-sm120` | `79862116` | `df2_solo_policy=0` | 23,848.6 / 24,864.9 / 24,800.4 | 24,254.9 / 25,654.3 / 25,184.2 | 10,240 | 6/6 (512/512) |
| `wave6/ka3b-q80p-vhead-2048` | `df24e4d2` | default | 24,052.2 / 24,974.2 / 24,905.1 | 24,298.9 / 25,258.3 / 25,303.2 | 10,240 | 6/6 (512/512) |
| `wave6/ka3b-resident-pdl-shread-l2` | `63c97147` | default (30/62.8 MiB L2 pin) | 23,918.2 / 24,959.6 / 24,735.9 | 24,052.7 / 25,373.7 / 25,114.1 | 10,240 | 6/6 (512/512) |
| `wave7/ka3b-hybrid-vram-tma-dispatch` | `3075c5f2` | default | 24,495.6 / 24,603.2 / 24,639.6 | 23,957.6 / 24,865.3 / 24,931.2 | 10,240 | 6/6 (512/512) |
| `lane2/pro4500-dflash2-wave6-stack` | `3f500648` | `df2_solo_policy=0` | 23,938.6 / 24,858.9 / 24,804.6 | 24,459.9 / 25,325.1 / 25,167.0 | 10,240 | 6/6 (512/512) |

- Additional fallback test on `wave5-while-loop` (`79862116`) with `--exp df2_solo_policy=0,df2_while_rounds=8` under mandatory `--ple-io direct`: `512/512` parity (`peak 24,900.25 MiB`), confirming clean graceful fallback when `ple_dev_table_ready() == false` (host RAM is 31.2 GiB total vs 20.3 GiB pinned mapped PLE table).

## 3. Individual Branch `A1 -> B -> A2` Screening Results (PRO 4500)

Each candidate was compared against its direct parent control (`57008b75` for `79862116`, `86e1b56d` for Wave-6/7 branches). Any cell exceeding `2.5%` control drift received a quiet `-r2` repeat bracket.

| Candidate | Commit | Cell | A1 | B (tok/s) | A2 | Drift | vs A_mean | vs max(A) | B tot c=4 | B acc/rnd | Peak MiB | Slots | Parity | Verdict / Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `wave5/dflash2-while-loop` (`policy=0` vs `57008b75`) | `79862116` | 8k-c1-t8 | 259.53 | **278.05** | 254.35 | 2.02% | +8.22% | +7.14% | — | 1.673 (246/147) | 25,353.31 | 10,240 | 3/3 | KEEP (r1 low drift) |
| `wave5/dflash2-while-loop` (`policy=0` vs `57008b75`) | `79862116` | 8k-c1-t16 | 256.86 | **270.37** | 257.11 | 0.10% | +5.21% | +5.15% | — | 1.667 (245/147) | 24,959.00 | 10,240 | 3/3 | KEEP (r2 quiet repeat) |
| `wave5/dflash2-while-loop` (`policy=0` vs `57008b75`) | `79862116` | 8k-c4-t8 | 389.00 | **393.69** | 396.75 | 1.97% | +0.21% | -0.77% | 99.64 | 0.748 (220/294) | 25,746.88 | 10,240 | 4/4 | FLAT |
| `wave5/dflash2-while-loop` (`policy=0` vs `57008b75`) | `79862116` | 32k-c1-t8 | 269.41 | **275.35** | 265.58 | 1.43% | +2.94% | +2.20% | — | 2.000 (260/130) | 25,310.94 | 10,240 | 3/3 | KEEP |
| `wave6/ka3b-q80p-vhead-2048` (r2 vs `86e1b56d`) | `df24e4d2` | 8k-c1-t8 | 254.70 | **259.74** | 251.68 | 1.19% | +2.59% | +1.98% | — | 1.471 (231/157) | 24,819.44 | 10,240 | 3/3 | KEEP (r1 +5.15%, r2 +2.59%) |
| `wave6/ka3b-q80p-vhead-2048` (r2 vs `86e1b56d`) | `df24e4d2` | 8k-c1-t16 | 259.52 | **262.62** | 255.33 | 1.63% | +2.02% | +1.19% | — | 1.497 (232/155) | 25,037.19 | 10,240 | 3/3 | KEEP |
| `wave6/ka3b-q80p-vhead-2048` (r2 vs `86e1b56d`) | `df24e4d2` | 8k-c4-t8 | 389.21 | **388.58** | 392.28 | 0.79% | -0.55% | -0.94% | 98.29 | 0.739 (218/295) | 25,526.12 | 10,240 | 4/4 | within <=1.5% guard |
| `wave6/ka3b-q80p-vhead-2048` (r2 vs `86e1b56d`) | `df24e4d2` | 32k-c1-t8 | 258.59 | **266.45** | 269.54 | 4.15% | +0.90% | -1.15% | — | 1.764 (247/140) | 25,291.94 | 10,240 | 3/3 | +0.90% mean |
| `wave6/ka3b-resident-pdl-shread-l2` (vs `86e1b56d`) | `63c97147` | 8k-c1-t8 | 253.61 | **207.44** | 253.69 | 0.03% | -18.22% | -18.23% | — | 1.298 (218/168) | 24,847.25 | 10,240 | 3/3 | **REJECT (-18.22%)** |
| `wave6/ka3b-resident-pdl-shread-l2` (vs `86e1b56d`) | `63c97147` | 8k-c1-t16 | 260.90 | **257.36** | 260.93 | 0.01% | -1.36% | -1.37% | — | 1.456 (230/158) | 25,243.69 | 10,240 | 3/3 | REJECT (-1.36%) |
| `wave6/ka3b-resident-pdl-shread-l2` (vs `86e1b56d`) | `63c97147` | 8k-c4-t8 | 400.73 | **407.50** | 406.23 | 1.36% | +1.00% | +0.31% | 101.79 | 0.739 (218/295) | 25,468.31 | 10,240 | 4/4 | +1.00% c=4 masked by c=1 loss |
| `wave6/ka3b-resident-pdl-shread-l2` (vs `86e1b56d`) | `63c97147` | 32k-c1-t8 | 267.63 | **175.44** | 250.64 | 6.56% | -32.30% | -34.45% | — | 1.597 (238/149) | 25,304.94 | 10,240 | 3/3 | **REJECT (-32.30%)** |
| `wave7/ka3b-hybrid-vram-tma-dispatch` (vs `86e1b56d`) | `3075c5f2` | 8k-c1-t8 | 262.89 | **262.90** | 259.72 | 1.21% | +0.61% | +0.01% | — | 1.468 (229/156) | 24,921.12 | 10,240 | 3/3 | KEEP |
| `wave7/ka3b-hybrid-vram-tma-dispatch` (vs `86e1b56d`) | `3075c5f2` | 8k-c1-t16 | 263.46 | **264.60** | 261.26 | 0.84% | +0.85% | +0.43% | — | 1.456 (230/158) | 24,745.50 | 10,240 | 3/3 | KEEP |
| `wave7/ka3b-hybrid-vram-tma-dispatch` (vs `86e1b56d`) | `3075c5f2` | 8k-c4-t8 | 403.80 | **410.88** | 404.82 | 0.25% | +1.63% | +1.50% | 101.49 | 0.739 (218/295) | 25,169.50 | 10,240 | 4/4 | **KEEP (410.88 tok/s)** |
| `wave7/ka3b-hybrid-vram-tma-dispatch` (r2 vs `86e1b56d`) | `3075c5f2` | 32k-c1-t8 | 271.63 | **274.29** | 248.00 | 9.09% | +5.57% | +0.98% | — | 1.745 (246/141) | 26,048.25 | 10,240 | 3/3 | KEEP (+0.98% vs A1) |

### Diagnostic Findings on Screened Branches

- **`df2_solo_policy` default trap (`79862116`):** Default `df2_solo_policy=1` (`row_cost=0.035`) dropped 8K `c=1 t=8` to **252.33 tok/s** (peak `25,221.19` MiB), whereas `--exp df2_solo_policy=0` unlocked **278.05 tok/s** (`+8.22%` over `57008b75`). Always pass `--exp df2_solo_policy=0` on PRO 4500.
- **`df2_while_rounds=8` under `--ple-io direct` (`79862116`):** Gracefully fell back to single-round graphed commit/draft (`263.12 tok/s`, `384/384` parity) because `ple_dev_table_ready()` requires `--ple-io mapped` / device PLE view.
- **`wave6/ka3b-resident-pdl-shread-l2` (`63c97147`):** Verified `L2 persistence: pinned 30.0 / 62.8 MiB of gdn_state (cap 30.0 MiB)` in `engine.log`, but pinning ~47% of PRO 4500's 64 MiB L2 for recurrent state plus decoupled `sh_read`/PDL severely starved MoE/weight traffic at `c=1` (`-18.22%` 8K, `-32.30%` 32K) — rejected cleanly (matching Lane 1 PRO 6000).

## 4. Combined Stack `lane2/pro4500-dflash2-wave6-stack` (`3f500648`) `A1 -> B -> A2` Results

All tests ran with `--exp df2_solo_policy=0` against both `86e1b56d` (`dflash2-clean-control`) and `57008b75` (`dflash2-opt2-clean`).

> [!NOTE]
> On the initial `32k-c4-t8` control arm `w6stack-vs86-32k-c4-t8-A1` (`86e1b56d`) with `--vram-reserve-mib 6200`, active Wayland desktop GUI apps (~3,333 MiB VRAM) left `7,955 MiB` free after load (vs `8,118 MiB` during Wave-4), triggering elastic eviction `10240 -> 10115` slots (`334.42 tok/s`, 1 dynamic-offload token diff at `structured-2` tok 68). That run is preserved as an `INCONCLUSIVE` audit record, and `32k-c4-t8` was re-run symmetrically (`A1`, `B`, `A2`) at `--vram-reserve-mib 5600` (`w6stack-vs86-r5600`), keeping `10,240/10,240` slots, `512/512` parity, and peak board VRAM `<= 26,704.56 MiB` (well below the `27,648 MiB` hard cap).

| Comparison Control | Commit | Cell | A1 | Stack B (tok/s) | A2 | Drift | vs A_mean | vs max(A) | B tot c=4 | B acc/rnd | Peak MiB | Slots | Parity | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| vs `86e1b56d` (`dflash2-clean-control`) | `3f500648` | 8k-c1-t8 | 254.94 | **281.15** | 254.81 | 0.05% | +10.31% | +10.28% | — | 1.653 (243/147) | 25,749.25 | 10,240 | 3/3 | rock-solid 0.05% drift |
| vs `86e1b56d` (`dflash2-clean-control`) | `3f500648` | 8k-c1-t16 | 254.63 | **265.22** | 250.61 | 1.59% | +4.99% | +4.16% | — | 1.646 (242/147) | 25,392.12 | 10,240 | 3/3 |  |
| vs `86e1b56d` (`dflash2-clean-control`) | `3f500648` | 32k-c1-t8 | 268.61 | **296.62** | 269.10 | 0.18% | +10.33% | +10.23% | — | 2.095 (264/126) | 25,250.19 | 10,240 | 3/3 | 32K c=1 champion |
| vs `86e1b56d` (`dflash2-clean-control`) | `3f500648` | 32k-c1-t16 | 264.68 | **294.25** | 258.97 | 2.18% | +12.39% | +11.17% | — | 2.047 (262/128) | 25,128.31 | 10,240 | 3/3 | +12.39% |
| vs `86e1b56d` (`dflash2-clean-control`) | `3f500648` | 8k-c4-t8 | 401.80 | **416.56** | 399.57 | 0.55% | +3.96% | +3.67% | 102.58 | 0.748 (220/294) | 25,297.00 | 10,240 | 4/4 | 8K c=4 416.56 agg |
| vs `86e1b56d` (`vram-reserve-mib=5600`) | `3f500648` | 32k-c4-t8 | 374.05 | **409.92** | 389.54 | 4.06% | +7.37% | +5.23% | 34.74 | 0.779 (226/290) | 26,609.06 | 10,240 | 4/4 | 32K c=4 **409.92 agg** |
| vs `57008b75` (`dflash2-opt2-clean`) | `3f500648` | 8k-c1-t8 | 257.02 | **266.35** | 255.60 | 0.55% | +3.91% | +3.63% | — | 1.617 (241/149) | 24,959.06 | 10,240 | 3/3 |  |
| vs `57008b75` (`dflash2-opt2-clean`) | `3f500648` | 8k-c1-t16 | 264.98 | **284.27** | 246.16 | 7.36% | +11.23% | +7.28% | — | 1.655 (245/148) | 24,977.25 | 10,240 | 3/3 | 8K c=1 peak **284.27** |
| vs `57008b75` (`dflash2-opt2-clean`) | `3f500648` | 8k-c4-t8 | 395.31 | **417.62** | 387.92 | 1.89% | +6.64% | +5.64% | 101.98 | 0.748 (220/294) | 25,563.06 | 10,240 | 4/4 | 8K c=4 peak **417.62** |
| vs `57008b75` (`dflash2-opt2-clean`) | `3f500648` | 32k-c1-t8 | 258.99 | **279.99** | 255.77 | 1.25% | +8.78% | +8.11% | — | 2.023 (261/129) | 25,383.56 | 10,240 | 3/3 | +8.78% vs 57008b75 |

- **Per-prompt peaks (`c=1`):** 8K `t=16` (`284.27` mean) hit `code=226.47`, `prose=256.82`, `structured=369.52`; 32K `t=8` (`296.62` mean) hit `code=288.55`, `prose=258.43`, `structured=342.89`.
- **Bonus `--spec 16 --exp df2_max_t=16,df2_solo_policy=0` headroom:** 8K `c=1` `272.58 tok/s` (1.653 (243/147), `3/3` `384/384` parity, `24,934.50` MiB), 32K `c=1` `294.92 tok/s` (2.047 (262/128), `3/3` `384/384` parity, `25,391.31` MiB). Standard `--spec 8` already matches or exceeds `--spec 16`.
- **Comparison vs historical PRO 4500 MTP (`cb47ce3e`: 203.86 at 8K, 210.42 at 32K; pinned `9e738488` MTP ~197 tok/s):** `284.27` (`8K c=1`, `+39.44%` vs `cb47ce3e`), `296.62` (`32K c=1`, `+40.97%` vs `cb47ce3e`), `417.62` (`8K c=4 agg`), `409.92` (`32K c=4 agg`).

## 5. Factory Stock Clock & Power Telemetry

NVML polled board VRAM, P-state, SM/memory clocks, and power draw every 40 ms under `experiment_guard.py` with factory automatic P0/P1 switching and no manual OC or power overrides. Full per-trial metrics are in [TELEMETRY.md](TELEMETRY.md) and [telemetry.json](telemetry.json).

- **Cumulative telemetry across 220 power-monitored trials: P0/P1=2952/83468, other={'8': 94, '3': 307, '5': 88}, SM 217–2850 MHz, memory [405, 810, 7001, 13365, 14001] MHz, mean power 63.76–127.26 W, peak 204.46 W.**

## 6. Artifact Index

- `RESULTS.md` / `README.md` — full summary and tables
- `TELEMETRY.md` / `telemetry.json` — per-trial NVML clock/power/P-state disclosure
- `trials.json` / `cells.json` / `inputs.json` / `binaries.sha256` — complete reproducible trial ledger, CLI args, input checksums, and binary hashes
