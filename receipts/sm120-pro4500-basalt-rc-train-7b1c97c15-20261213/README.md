# Blackwell sm_120 Workstation (RTX PRO 4500 32 GB) Basalt RC Train Qualification (7b1c97c15)

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**. Prior art: upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt).

`Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>`

## Scope

- **Hardware & Power:** NVIDIA RTX PRO 4500 Blackwell (32 GB, `sm_120`, 80 SMs) at **stock `200 W` power limit** (`stock: true`).
- **Promoted Branch:** `qwen4-nvfp4` (RTX PRO 4000 / 4500 / 5000 Blackwell).
- **Unchanged Branches:** Higher-SM tiers (`qwen4-nvfp4-pro6000` `7b4773dbe` at 188 SMs and `qwen4-nvfp4-rtx5090` `eee32b19b` at 170 SMs), `16gb` (`qwen4-nvfp4-opt-candidates` `33fbafcc4`), and DGX Spark (`qwen4-nvfp4-gb10` `98c56e3f8`) remain unchanged pending higher-SM verification.

## Commits & Verified SHA-256 Digests

| Artifact | Revision / Description | SHA-256 |
| --- | --- | --- |
| Base (`aktor-lab/basalt` `qwen4-nvfp4`) | `fa56650912f6119ae3171df6fd87f5fc66e8c8f4` | `65757f00c2cb929125c559ab3eb8421af02a4bbbbd5f106aaaa035d702b19926` |
| Candidate (`aktor-lab/basalt` `qwen4-nvfp4`) | `7b1c97c1553a9f1ed9c7a836c3d87b70ce544820` (`38d82747cec0347a9bfd89c5320851d94661bd01` + `7b1c97c1553a9f1ed9c7a836c3d87b70ce544820`, 7 files `+1482/-39`) | `90b8e5e643aac6f6feee1a1d44a1ec17a680aefbdd1e0716598c272e521cdd5a` |
| Pack B-Q6K | `abb82cb5` | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Expert Profile | `2a49b086` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

Promoted linear commits atop `fa5665091`:
1. `38d82747cec0347a9bfd89c5320851d94661bd01` — `qwen4exp(sm_120): hybrid wide-tile 2-CTA batched + 1-CTA launch-overlap hc_fused`
2. `7b1c97c1553a9f1ed9c7a836c3d87b70ce544820` — `gdn_prompt(sm_120): lock spill-free fused conv-recurrence fast path`

## Tier-0 `ptxas -v` Audit (`sm_120`)

- `71/71` kernels: `0 B` stack frame, `0 B` spill stores, `0 B` spill loads (combined `ptxas` build log clean).

## Live GPU Telemetry (1 Hz `nvidia-smi`, stock `200 W`)

### Full `c=1/4/8` ABBA

| Leg | Samples | Mean SM Clock | Mean Power | Max Power | Power-Capped |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A1` | `212` | `2,346.1 MHz` | `189.66 W` | `203.27 W` | `36.8%` |
| `B1` | `208` | `2,314.7 MHz` | `189.74 W` | `203.40 W` | `36.5%` |
| `B2` | `210` | `2,326.7 MHz` | `190.59 W` | `203.02 W` | `44.8%` |
| `A2` | `219` | `2,364.0 MHz` | `192.45 W` | `202.24 W` | `62.6%` |

### `c=1` Confirmation ABBA

| Leg | Mean SM Clock | Mean Power |
| --- | ---: | ---: |
| `A1` | `2,404.3 MHz` | `157.30 W` |
| `B1` | `2,426.5 MHz` | `160.26 W` |
| `B2` | `2,434.6 MHz` | `164.58 W` |
| `A2` | `2,393.6 MHz` | `161.56 W` |

## Parity, Long-Context, Soak & Feature Coexistence (all PASS)

| Check | Result | Details |
| --- | --- | --- |
| `prefill_cancel_sync_test` | PASS | `cancel_should_stop`, `abort_chunk_execute` |
| `gdn_chunk_parity` | PASS | `0` failures (worst element seen `5.90e-03`, bar `1.5e-02`) |
| `--spec 0` greedy parity | PASS | `4/4` (`576` tokens, `KL = 0.0`) |
| `--spec 8 --suffix-draft 3` greedy parity | PASS | `4/4` (`576` tokens, `KL = 0.0`) |
| `c=8` batched `T>8` parity (`--spec 8 --suffix-draft 3 --diag-tier-frozen`) | PASS | `8/8` (`499` tokens, `KL = 0.0`, exercising `hc_fused_batched_kernel`) |
| NIAH retrieval | PASS | `6,070` prompt tokens, needle `BASALT-SM120-QUARTZ-7491` |
| 4-way coexistence (`code`/`structured`/`prose`/`conv`) | PASS | `113.22` / `103.58` / `88.03` / `85.13` tok/s |
| `4x8` multi-slot soak | PASS | `32/32` (`2,132` tokens across 4 waves: `393.65 -> 441.96 -> 444.54 -> 446.77` agg tok/s) |

## Full `--profile qualify` Cold ABBA

Settings: `8192` ctx, `c=1,4,8`, `reps=3`, `max_tokens=256`, `--calibrate-prompts`, `thinking=off`, `T=0`, leg order `A1 -> B1 -> B2 -> A2`.

### `c=4` Per-Stream Decode (tok/s)

Aggregate: **`+7.78%`** primary 3 workloads (`119.96 -> 129.29`), **`+6.51%`** all 4 workloads (`124.89 -> 133.03`).

| Workload | Base `A1 / A2` (mean) | Candidate `B1 / B2` (mean) | Delta | Separation |
| --- | ---: | ---: | ---: | --- |
| `prose` | `122.94 / 103.77` (`113.36`) | `123.81 / 125.34` (`124.58`) | **`+9.90%`** | `above` |
| `code` | `132.91 / 127.25` (`130.08`) | `135.58 / 141.05` (`138.32`) | **`+6.33%`** | `above` |
| `conv` | `121.12 / 111.74` (`116.43`) | `122.35 / 127.60` (`124.98`) | **`+7.34%`** | `above` |
| `structured` | `138.30 / 141.10` (`139.70`) | `148.51 / 139.97` (`144.24`) | **`+3.25%`** | `overlap` |

### `c=8` Per-Stream Decode (tok/s)

Aggregate: **`+6.25%`** primary 3 workloads (`75.57 -> 80.29`), **`+5.83%`** all 4 workloads (`78.39 -> 82.96`).

| Workload | Base `A1 / A2` (mean) | Candidate `B1 / B2` (mean) | Delta | Separation |
| --- | ---: | ---: | ---: | --- |
| `prose` | `75.13 / 70.46` (`72.80`) | `77.44 / 77.02` (`77.23`) | **`+6.09%`** | `above` |
| `code` | `81.99 / 79.18` (`80.59`) | `88.76 / 89.12` (`88.94`) | **`+10.37%`** | `above` |
| `conv` | `72.03 / 74.61` (`73.32`) | `76.39 / 73.02` (`74.71`) | **`+1.89%`** | `overlap` |
| `structured` | `84.08 / 89.63` (`86.86`) | `93.32 / 88.62` (`90.97`) | **`+4.74%`** | `overlap` |

Note: `c=8` `code` `agg_decode` is `223.79 / 220.72` (`222.26`) -> `229.65 / 232.59` (`231.12`), **`+3.99%`** (`above`, `1.27%` B-drift).

### `8K` Prefill (per-stream tok/s)

Aggregate: **`+0.89%`** (`c=1`), **`+2.83%`** (`c=4`), **`+2.69%`** (`c=8`).

| Concurrency | Workload | Base `A1 / A2` | Candidate `B1 / B2` | Delta | Separation |
| --- | --- | ---: | ---: | ---: | --- |
| `c=1` | `prose` | `9717.2 / 9063.6` | `9619.1 / 8852.5` | `-1.65%` | `overlap` |
| `c=1` | `code` | `9429.9 / 9051.3` | `9576.5 / 9283.5` | `+2.05%` | `overlap` |
| `c=1` | `conv` | `9519.3 / 9692.9` | `9553.9 / 9677.8` | `+0.10%` | `overlap` |
| `c=1` | `structured` | `9424.7 / 9047.1` | `9765.8 / 9284.0` | `+3.13%` | `overlap` |
| `c=4` | `prose` | `2407.5 / 2284.1` | `2427.0 / 2371.2` | `+2.27%` | `overlap` |
| `c=4` | `code` | `2486.9 / 2262.5` | `2402.9 / 2462.1` | `+2.43%` | `overlap` |
| `c=4` | `conv` | `2398.8 / 2239.4` | `2401.2 / 2465.8` | **`+4.93%`** | `above` |
| `c=4` | `structured` | `2376.5 / 2314.7` | `2457.5 / 2314.5` | `+1.72%` | `overlap` |
| `c=8` | `prose` | `1208.8 / 1168.3` | `1210.8 / 1224.1` | **`+2.43%`** | `above` |
| `c=8` | `code` | `1198.4 / 1135.2` | `1209.8 / 1237.6` | **`+4.88%`** | `above` |
| `c=8` | `conv` | `1197.0 / 1167.5` | `1204.2 / 1205.6` | **`+1.92%`** | `above` |
| `c=8` | `structured` | `1192.0 / 1168.4` | `1236.6 / 1160.9` | `+1.57%` | `overlap` |

## `c=1` Confirmation ABBA & Caveat Disclosures

- **Main-run `c=1` outlier:** In the main run, a single desktop-GPU pause/gap outlier hit `B1 c1_code` (`218.39` tok/s, `max_chunk_gap_ms=23.41` ms).
- **Dedicated `c=1` confirmation ABBA:** All 4 workloads overlap neutrally (`B`-drift `0.46%–2.15%` vs `A`-drift `1.96%–9.28%`), with `B1` beating `A1` on `prose` (`245.87` vs `241.32`) and `code` (`314.30` vs `309.24`); `B2` `240.63` / `308.78`, `conv` `242.01 / 246.79 -> 241.33 / 242.44`, `structured` `388.10 / 353.67 -> 354.12 / 355.89`. DFlash2 acceptance was identical across all 4 legs (`0.3082` / `0.4392` / `0.3259` / `~0.536`).
- **`c=4` `agg_decode` overlap:** On `c=4` `agg_decode` (`prose` `482.85 / 477.09`, `code B2` `525.63`), early-finisher batch-overlap skewed aggregate decode; per-stream `c=4` decode is clean (`3/4` strictly separated UP, `+7.78%` primary 3w).
