# RTX PRO 4500 Blackwell 32 GB (`sm_120a`): Internal run — Matched-Control Parity Bisect & Per-Flag Cold ABBA of CallitaCrushes MIT Kernel Flags (`f8139c09` vs `4e74c440`)

**Equal Co-Authors & Collaborators:**
- **Lasse** ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)
- **Niklas Lenz** ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)

**Upstream Credit:** [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab) (MIT License, commit `132aba88301bb80d5647bf70ea5fef34e450391a`, Copyright (c) 2026 CallitaCrushes).

> [!IMPORTANT]
> **Verdict: PASS / CONDITIONAL KEEP (Parity 100% CLEAN; Clean ABBA Winners Identified — Unheld to `queued` for `RTX 5090 box` RTX 5090 & `RTX PRO 6000 box` RTX PRO 6000 Confirmation ABBA).**
> 1. **Phase 1 Matched-Control Parity Bisect: 23,552 / 23,552 (100.00% BIT-EXACT PASS).** Every single staged CallitaCrushes flag in `f8139c09` (`abb5f468`) — individually (`arm1..arm4`) and all 5 combined (`arm5`) — matches untouched `4e74c440` (`72cc3331`) **bit-for-bit** at DF2 `c=8` (2 rounds, both with and without `df2_c4_cap=8,df2_busy_slots=8`) and on sampled DF2 `c=4` (`top_k=40`, `top_k=64`, `top_k=0`). Internal run's Round-2 slot-0 token-`2` flip is **100% pre-existing in untouched `72cc3331` under `df2_c4_cap=8`** (consistent with internal run `rtxpro4500-rc1-unified-4e74c440-20261204` and internal run).
> 2. **Phase 2 Per-Flag Cold ABBA (`speed_receipt.py --profile iterate`, 8K `int8`, stock 200 W, prefill skipped):**
>    - **`q80p_center_seed=1` (`arm1`):** **CLEAN KEEP** — **`+4.15%`** HTTP decode (`+1.70%` E2E, `−4.46%` engine `ms/win`, 2/2 legs > max baseline, 0.87% A spread) at `c=1` DF2; neutral (`+0.21%`) at `c=1` Plain.
>    - **`batch_vhead_screen=1` + `q80p_center_seed=1` (`arm2b`):** **CLEAN KEEP AS PAIR** — `batch_vhead_screen=1` **alone (`arm2a`) regresses `−0.88%`** at `c=8` DF2 (batched columns have `seed_tok == nullptr`), whereas pairing with `q80p_center_seed=1` (`arm2b`) delivers **`+3.24%`** (`p2c`, 0.51% A spread) and **`+1.95%`..`+2.90%`** (`p2d`) across `c=4, 8` DF2 with zero regression at `c=16, 32`.
>    - **`df2_reorder_sel=1,df2_graph_upload=1` (`arm4`):** **SMALL CLEAN KEEP** — **`+0.83%`** HTTP decode (`−2.45%` engine `ms/win`, 2/2 legs > max baseline) at `c=1` DF2.
>    - **`fp4_head_evict=1` (`arm3`):** **NEUTRAL** on 48 MB L2 RTX PRO 4500 (`−0.10%` at `c=1` DF2, `−1.73%` noisy at `c=4` DF2); keep testable on 96 MB L2 RTX 5090 / RTX PRO 6000.
>    - **Combined Clean Stack (`arm5`, all 5 flags + matched `df2_c4_cap=8,df2_busy_slots=8` control):** Clean ABBA wins across `c=1, 4, 8` DF2 (**`+4.03%`** at `c=1`, **`+3.07%`** at `c=4`, **`+2.62%`** at `c=8`, 2/2 legs > max baseline on all three; E2E `+1.31%` / `+0.67%` / `+0.42%`), neutral at `c=16` (`+0.32%`) and `c=32` (`−0.27%`), and neutral on Plain `--spec 0` `c=1..16` (`−0.15%..−0.55%`) with `+1.25%` at `c=32`. Zero VRAM overhead (`+0..+4 MiB`), zero `BWAIT`, 100% expert residency.

---

## 1. Pinned Artifacts & Hardware Policy

| Item | Value |
|---|---|
| **Queue Card** | `queue/basalt-sm120/001-neon-callita-per-flag-kernel-abba-sm120.json` (P1 internal run / #219) |
| **Candidate Binary** | `private lab engine` @ `f8139c0964d6ce33706b8f04aff020a3db16ae9d` (`neon/callita-5090-flags-on-4e74c440`), CAS SHA-256 `abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f` (verified on host) |
| **Baseline Binary** | Untouched RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, CAS SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` (verified on host) |
| **Build Policy** | **Zero builds** — pure pre-staged `sm_120a` CAS binaries (identical Ubuntu 24.04 / CUDA 13.0.88 / GCC 13.3 toolchain) |
| **Hardware** | NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`, 82 SMs, 48 MB L2, 745 GB/s measured), **stock 200.0 W power limit & stock clocks** verified on every leg |
| **Base `--exp`** | `a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1` |
| **Matched CAP `--exp`** | `df2_c4_cap=8,df2_busy_slots=8` |
| **Common Pinned Flags** | `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-context 8704 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0` |
| **Prefill Policy** | Separate prefill sweeps skipped per owner priority (decode `c=1` + concurrency `c=4, 8, 16, 32` only) |

---

## 2. Phase 1 — Matched-Control Parity Bisect (internal run Root-Cause Proof)

Raw `basalt --serve` with `--deterministic-parity`, 128 greedy tokens/row, 2 rounds (`conv, struct, prose, code` × 2) at DF2 `--spec 8`, `c=8`, plus matched-control sampled DF2 `c=4` (`temperature=0.7, seed=42`, `top_k=40, 64, 0`). Full JSON in `phase1_bisect_summary.json`.

### 2.1 Root-Cause Isolation of internal run's Round-2 Slot-0 Token-`2` Flip (Untouched `72cc3331`)

| Untouched `72cc3331` Control Leg (`c=8`, 2 rounds) | Round-2 Slot-0 (`conv`) First Token | vs `base_spec0_c8` (2,048 tok) | Finding |
|---|---:|---:|---|
| `base_spec0_c8` (`--spec 0`, `BASE_EXP`) | `4350` | oracle | Baseline `--spec 0` reference |
| `base_df2_c8_nocap` (`--spec 8`, `BASE_EXP`) | `4350` | `1,920 / 2,048` (r1 s6 `prose@120` pre-existing DF2 drift) | Matches internal run baseline |
| `base_df2_c8_busy8_only` (`BASE_EXP,df2_busy_slots=8`) | `4350` | **`2,048 / 2,048` (EXACT)** | `df2_busy_slots=8` alone has **zero** token-`2` flip |
| **`base_df2_c8_cap8_only` (`BASE_EXP,df2_c4_cap=8`)** | **`2`** | `1,920 / 2,048` (r1 s0 `conv@0`: `2` vs `4350`) | **SMOKING GUN: `df2_c4_cap=8` on untouched `4e74c440` causes token `2`** |
| **`base_df2_c8_cap8_busy8` (`BASE_EXP,df2_c4_cap=8,df2_busy_slots=8`)** | **`2`** | `1,920 / 2,048` (r1 s0 `conv@0`: `2` vs `4350`) | **Exact reproduction of internal run on untouched `72cc3331`** |

- **Mechanistic Explanation:** On untouched `4e74c440` (which predates `d77c9e3c` / `54714cdb` `solo_leave` `ple_prev` reset and `09515a45` ring reset), `df2_c4_cap=8` caps `round_rows` to `<=8` during the Round-1 drain tail (`slots=4..7`), triggering the exact same pre-existing 82-SM Round-2 slot-0 `conv` token-`2` behavior already documented on `4e74c440` (`df2_max_t=8`), `1a4c7f07`, and internal run.

### 2.2 Candidate `f8139c09` (`abb5f468`) vs Matched Untouched `4e74c440` (`72cc3331`)

| Comparison (Candidate `abb5f468` vs Matched `72cc3331`) | Control Mode | Matched Rows | Matched Tokens | Diffs | Result |
|---|---|---:|---:|---:|---|
| `arm5` (all 5 flags + `CAP`) vs `base_df2_c8_cap8_busy8` | DF2 `c=8` + `CAP` | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm1` (`q80p_center_seed=1` + `CAP`) vs `base_df2_c8_cap8_busy8` | DF2 `c=8` + `CAP` | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm2` (`batch_vhead_screen=1` + `CAP`) vs `base_df2_c8_cap8_busy8` | DF2 `c=8` + `CAP` | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm3` (`fp4_head_evict=1` + `CAP`) vs `base_df2_c8_cap8_busy8` | DF2 `c=8` + `CAP` | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm4` (`df2_reorder_sel=1,df2_graph_upload=1` + `CAP`) vs `base_df2_c8_cap8_busy8` | DF2 `c=8` + `CAP` | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm5` (all 5 flags, no `CAP`) vs `base_df2_c8_nocap` | DF2 `c=8` nocap | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm1` (`q80p_center_seed=1`, no `CAP`) vs `base_df2_c8_nocap` | DF2 `c=8` nocap | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm2` (`batch_vhead_screen=1`, no `CAP`) vs `base_df2_c8_nocap` | DF2 `c=8` nocap | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm3` (`fp4_head_evict=1`, no `CAP`) vs `base_df2_c8_nocap` | DF2 `c=8` nocap | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| `arm4` (`df2_reorder_sel=1,df2_graph_upload=1`, no `CAP`) vs `base_df2_c8_nocap` | DF2 `c=8` nocap | 16 / 16 | **2,048 / 2,048** | 0 | **BIT-EXACT** |
| Sampled `narrow_k40` (`arm5+CAP`) vs `base+CAP` | DF2 `c=4` sampled | 8 / 8 | **1,024 / 1,024** | 0 | **BIT-EXACT** |
| Sampled `narrow_k64` (`arm5+CAP`) vs `base+CAP` | DF2 `c=4` sampled | 8 / 8 | **1,024 / 1,024** | 0 | **BIT-EXACT** |
| Sampled `wide_k0` (`arm5+CAP`) vs `base+CAP` | DF2 `c=4` sampled | 8 / 8 | **1,024 / 1,024** | 0 | **BIT-EXACT** |
| **Total Phase 1 Verified Matched Tokens** | **13 matched legs** | **184 / 184** | **23,552 / 23,552** | **0** | **100% PASS** |

---

## 3. Phase 2 — Per-Flag Cold Bracketed ABBA (`--profile iterate`, 8K `int8`)

All 27 server legs ran cold (fresh `serve.server` process per leg) with `speed_receipt.py --profile iterate --contexts 8192 --workloads code,structured --reps 2 --max-tokens 200 --temperature 0 --calibrate-prompts --cal-cache`. Every single cell across all 5 panels passed `valid=true` and `prompt_tokens_ok=true` (max prompt token drift `0.23%–0.26%`), `0` `BWAIT`, `10,240/10,240` resident experts, and `200.0 W` stock power limit. Values below are `code + structured` means; `stream×c` is median per-stream HTTP decode × `c`.

### 3.1 Panel `p2a` — Solo & `c=4` DF2 Isolation (`A1 → arm1 → arm3 → arm4 → arm4 → arm3 → arm1 → A2`, `--spec 8`, `--max-running 8`)

| Conc | Arm | HTTP `stream×c` (Legs) | Mean `stream×c` | Δ vs meanA (vs bestA) | HTTP E2E Mean (Δ) | Engine `ms/win` Mean (Δ) | ABBA Verdict |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `A_base` (`72cc3331`) | `284.60, 287.09` | `285.85` | A spread `0.87%` | `127.28` | `7.913` | Baseline |
| 1 | **`arm1_seed` (`q80p_center_seed=1`)** | **`301.76, 293.68`** | **`297.72`** | **`+4.15%` (`+3.70%`)** | **`129.44` (`+1.70%`)** | **`7.560` (`−4.46%`)** | **CLEAN WIN (2/2 > maxA)** |
| 1 | `arm3_evict` (`fp4_head_evict=1`) | `284.31, 286.80` | `285.56` | `−0.10%` (`−0.53%`) | `126.98` (`−0.24%`) | `7.835` (`−0.99%`) | Neutral |
| 1 | **`arm4_reorder` (`df2_reorder_sel=1,df2_graph_upload=1`)** | **`288.62, 287.83`** | **`288.23`** | **`+0.83%` (`+0.40%`)** | **`127.49` (`+0.17%`)** | **`7.719` (`−2.45%`)** | **CLEAN WIN (2/2 > maxA)** |
| 4 | `A_base` (`72cc3331`, no CAP) | `468.54, 499.32` | `483.93` | A spread `6.36%` | `163.38` | `32.584` | Baseline (noisy c=4) |
| 4 | `arm1_seed` | `484.10, 498.14` | `491.12` | `+1.49%` (`−1.64%`) | `162.55` (`−0.51%`) | `32.311` (`−0.84%`) | Noise-bound (no CAP) |
| 4 | `arm3_evict` | `489.12, 462.02` | `475.57` | `−1.73%` (`−4.76%`) | `162.36` (`−0.63%`) | `32.811` (`+0.70%`) | Neutral / noise |
| 4 | `arm4_reorder` | `489.04, 483.42` | `486.23` | `+0.48%` (`−2.62%`) | `162.08` (`−0.80%`) | `32.317` (`−0.82%`) | Neutral (solo-only path) |

### 3.2 Panel `p2b` — Solo `c=1` Plain Isolation (`A1 → arm1 → arm1 → A2`, `--spec 0`, `--max-running 4`)

| Conc | Arm | HTTP `stream×c` (Legs) | Mean `stream×c` | Δ vs meanA (vs bestA) | HTTP E2E Mean (Δ) | Engine `ms/win` | ABBA Verdict |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | `A_base` (`72cc3331`) | `199.38, 198.40` | `198.89` | A spread `0.49%` | `106.78` | `5.038` | Baseline |
| 1 | `arm1_seed` (`q80p_center_seed=1`) | `199.56, 199.04` | `199.30` | `+0.21%` (`−0.04%`) | `106.86` (`+0.08%`) | `5.034` | Neutral at `T=1` |

### 3.3 Panel `p2c` — Batched DF2 `c=4, 8` Isolation (`A1 → arm2a → arm2b → arm2b → arm2a → A2`, matched `df2_c4_cap=8,df2_busy_slots=8`)

| Conc | Arm | HTTP `stream×c` (Legs) | Mean `stream×c` | Δ vs meanA (vs bestA) | HTTP E2E Mean (Δ) | Engine `ms/win` Mean (Δ) | ABBA Verdict |
|---:|---|---|---:|---:|---:|---:|---|
| 4 | `A_base_cap` (`72cc3331 + CAP`) | `486.38, 512.10` | `499.24` | A spread `5.15%` | `165.45` | `22.410` | Matched Baseline |
| 4 | `arm2a_screen` (`batch_vhead_screen=1` alone) | `504.06, 489.44` | `496.75` | `−0.50%` (`−3.00%`) | `163.29` (`−1.31%`) | `23.004` (`+2.65%`) | **SLOWER ALONE** |
| 4 | `arm2b_scrseed` (`batch_vhead_screen=1,q80p_center_seed=1`) | `523.02, 481.56` | `502.29` | `+0.61%` (`−1.92%`) | `165.71` (`+0.15%`) | `22.506` (`+0.43%`) | Neutral here; clean `+2.90%` in `p2d` |
| 8 | `A_base_cap` (`72cc3331 + CAP`) | `672.64, 669.24` | `670.94` | A spread `0.51%` | `180.31` | `26.006` | Matched Baseline |
| 8 | `arm2a_screen` (`batch_vhead_screen=1` alone) | `662.28, 667.84` | `665.06` | `−0.88%` (`−1.13%`) | `179.91` (`−0.22%`) | `26.119` (`+0.43%`) | **SLOWER ALONE (2/2 < minA)** |
| 8 | **`arm2b_scrseed` (`batch_vhead_screen=1,q80p_center_seed=1`)** | **`689.32, 696.08`** | **`692.70`** | **`+3.24%` (`+2.98%`)** | **`181.59` (`+0.71%`)** | **`25.665` (`−1.31%`)** | **CLEAN WIN (2/2 > maxA)** |

### 3.4 Panel `p2d` — Combined Clean Stack DF2 `c=1..32` (`A1 → arm2b → arm5_1 → arm5_2 → A2`, `--spec 8`, `--max-running 32`, matched `df2_c4_cap=8,df2_busy_slots=8`)

| Conc | `A_base_cap` (`72cc3331+CAP`) | A Spread | `arm2b` (`screen+seed+CAP`) | `arm5` (`CLEAN5+CAP`) | `arm5` Δ vs meanA (vs bestA) | `arm5` E2E Δ | `arm5` `ms/win` Δ | ABBA Verdict |
|---:|---|---:|---|---|---:|---:|---:|---|
| **1** | `266.19, 275.44` (`270.81`) | `3.42%` | `286.37` (`+5.74%`) | **`280.94, 282.50` (`281.72`)** | **`+4.03%` (`+2.28%`)** | **`+1.31%`** | **`−3.02%`** | **CLEAN WIN (2/2 > maxA)** |
| **4** | `533.42, 536.50` (`534.96`) | `0.58%` | `550.50` (`+2.90%`) | **`558.86, 543.96` (`551.41`)** | **`+3.07%` (`+2.78%`)** | **`+0.67%`** | **`−2.05%`** | **CLEAN WIN (2/2 > maxA)** |
| **8** | `687.32, 681.16` (`684.24`) | `0.90%` | `697.56` (`+1.95%`) | **`698.32, 706.08` (`702.20`)** | **`+2.62%` (`+2.16%`)** | **`+0.42%`** | **`−1.07%`** | **CLEAN WIN (2/2 > maxA)** |
| **16** | `822.32, 819.28` (`820.80`) | `0.37%` | `814.88` (`−0.72%`) | `824.24, 822.64` (`823.44`) | `+0.32%` (`+0.14%`) | `−0.08%` | `−0.09%` | Neutral (2/2 > maxA) |
| **32** | `939.20, 946.08` (`942.64`) | `0.73%` | `940.32` (`−0.25%`) | `939.84, 940.32` (`940.08`) | `−0.27%` (`−0.63%`) | `−0.16%` | `+0.15%` | Neutral (0 regression) |

### 3.5 Panel `p2e` — Combined Clean Stack Plain `--spec 0` `c=1..32` (`A1 → arm5_1 → arm5_2 → A2`, `--spec 0`, `--max-running 32`)

| Conc | `A_base` (`72cc3331`) | A Spread | `arm5` (`CLEAN5+CAP`) | `arm5` Δ vs meanA (vs bestA) | `arm5` E2E Δ | `arm5` `ms/win` Δ | Verdict |
|---:|---|---:|---|---:|---:|---:|---|
| 1 | `198.82, 198.07` (`198.44`) | `0.38%` | `198.20, 197.23` (`197.71`) | `−0.37%` (`−0.56%`) | `−0.64%` | `+0.30%` | Neutral |
| 4 | `430.12, 447.30` (`438.71`) | `3.92%` | `441.98, 433.52` (`437.75`) | `−0.22%` (`−2.14%`) | `−0.08%` | `+0.10%` | Neutral |
| 8 | `656.88, 652.52` (`654.70`) | `0.67%` | `653.52, 653.88` (`653.70`) | `−0.15%` (`−0.48%`) | `−0.27%` | `+0.19%` | Neutral (see §4) |
| 16 | `812.32, 792.24` (`802.28`) | `2.50%` | `785.92, 809.84` (`797.88`) | `−0.55%` (`−1.78%`) | `−0.20%` | `+0.26%` | Neutral |
| **32** | `920.64, 918.40` (`919.52`) | `0.24%` | **`932.48, 929.60` (`931.04`)** | **`+1.25%` (`+1.13%`)** | `+0.17%` | `−0.35%` | Small win |

### 3.6 Board Telemetry & Residency Summary (`phase2_telemetry.json`)

| Panel | Peak Board VRAM (MiB) | Median SM Clock (MHz) | Peak Power / Limit (W) | Max Temp (°C) | BWAIT | Resident Experts |
|---|---:|---:|---:|---:|---:|---|
| `p2a` (DF2 `c=1,4`) | `21,914–21,918` | `2,392–2,407` | `201.9–204.0 / 200.0` | `58.5–70.9` | 0 | `10,240 / 10,240` |
| `p2b` (Plain `c=1`) | `20,104–20,104` | `2,430–2,444` | `199.6–201.6 / 200.0` | `65.8–68.4` | 0 | `10,240 / 10,240` |
| `p2c` (DF2 `c=4,8`) | `22,486–22,508` | `2,392–2,392` | `201.4–204.3 / 200.0` | `71.7–74.1` | 0 | `10,240 / 10,240` |
| `p2d` (DF2 `c=1..32`) | `27,392–27,398` | `2,295–2,302` | `203.0–204.2 / 200.0` | `76.3–76.6` | 0 | `10,240 / 10,240` |
| `p2e` (Plain `c=1..32`) | `25,654–25,654` | `2,302–2,310` | `203.6–204.8 / 200.0` | `76.1–76.7` | 0 | `10,240 / 10,240` |

---

## 4. Mechanistic Physics & Guardrails for `RTX 5090 box` / `RTX PRO 6000 box`

1. **Why `q80p_center_seed=1` + `batch_vhead_screen=1` is a mandatory pair (never enable `batch_vhead_screen=1` alone):**
   - On solo DF2 (`c=1`, `T=8`), `q80p_center_seed=1` alone delivers **`+4.15%`** because column `T-1` and rejected draft columns previously lacked a tight exact seed threshold.
   - On batched DF2 (`c=4` with `df2_c4_cap=8` and `c=8` with `df2_busy_slots=8`), batched columns have `seed_tok == nullptr`. Turning on `batch_vhead_screen=1` **alone (`arm2a`) regresses `−0.88%`** at `c=8` (`+2.65%` `ms/win` at `c=4`) because the coarse histogram lower bound leaks too many exact rows. Pairing it with `q80p_center_seed=1` (`arm2b`) flips `c=8` to **`+3.24%`** (`p2c`) / **`+1.95%..+2.62%`** (`p2d`) and `c=4` to **`+2.90%..+3.07%`** (`p2d`).
2. **Why `p2e` Plain `--spec 0` `c=4, 8` was neutral while `p2c`/`p2d` DF2 `c=8` (`df2_busy_slots=8`) gained `+2.62%..+3.24%`:**
   - `batch_vhead_screen=1` in `f8139c09` only hooks `Verifier::run_slot_segs()` (multi-segment verify path used under `--spec 8`, including plain `R=8` rounds under `df2_busy_slots=8`). Plain `--spec 0` dispatches through `Verifier::run_slots()`, which still sets `set_head_keep(0)`. Mirroring the same 10-line `batch_vhead_screen` guard into `run_slots()` is a clean follow-up opportunity for Plain `c=4, 8`.
3. **Why `fp4_head_evict=1` was neutral on RTX PRO 4500 (`48 MB` L2):**
   - The ~140 MB DFlash2 NVFP4 LM head exceeds 48 MB L2 by ~3× regardless of `L2::evict_first`, whereas `RTX 5090 box` (RTX 5090, 96 MB L2) and `RTX PRO 6000 box` (RTX PRO 6000, 96 MB L2) have 2× larger L2 where resident activations/scales can survive eviction. Keep `arm3` isolated on `RTX 5090 box`/`RTX PRO 6000 box` ABBA.
4. **Matched-Control Guardrails for `RTX 5090 box` & `RTX PRO 6000 box`:**
   - Always pair `df2_c4_cap=8,df2_busy_slots=8` identically on BOTH baseline `72cc3331` and candidate `abb5f468` (or test `df2_busy_slots=8` without `df2_c4_cap=8` on raw `4e74c440` when gating strict `spec0` cross-mode parity).
   - Never run `batch_vhead_screen=1` without `q80p_center_seed=1` in production recipes; keep `df2_reorder_sel=1,df2_graph_upload=1` (`+0.83%` solo DF2) in the combined stack.
   - When porting these winners onto Strike #2 (`9fcf99f2`, which already has `09515a45` `df2_busy_slots=8` + ring reset and `4cec02b5` wide M=64 LM head), extend `q80p_mmvq` with wide M=16..64 weight-tile reuse (per audit §3.2) so `q80p_2048=1` retains `4cec02b5`'s `c=16..64` speedup.

---

## 5. Files in Receipt

- `phase1_bisect_summary.json` — full Phase 1 matched-control parity bisect results (13 matched legs, 23,552 / 23,552 exact)
- `phase2_p2a_summary.json`, `phase2_p2b_summary.json`, `phase2_p2c_summary.json`, `phase2_p2d_summary.json`, `phase2_p2e_summary.json` — per-panel ABBA HTTP summaries
- `phase2_telemetry.json` — per-leg validity, prompt drift, board VRAM/clocks/power/temp, and engine `ms/window` telemetry
