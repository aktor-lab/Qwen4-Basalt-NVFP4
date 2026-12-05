# RTX PRO 4500 Blackwell 32 GB (`sm_120a`): Cross-Arch Verification & RC2 Rebase of NVFP4 DFlash2 2-Bit Draft Head Screen + Tile `tail_lse` (`4c32380d` → `c05ea5b2`, internal run)

**Equal Collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

> **Scope note:** Decode and concurrency only (`c=1, 4, 8` DF2, 8K calibrated `int8`) — standalone prefill sweeps skipped per owner priority.

> [!IMPORTANT]
> **Verdict: PASS / CONDITIONAL KEEP (Default `df2_nvfp4_head_screen=0` on 32–96 GB discrete `sm_120`; Opt-in `screen=1` KEEP for VRAM reclamation `-236 MiB` Peak VRAM / `-124.30 MiB` drafter, `sm_121` GB10, and 16 GB `RTX 5060 Ti box` promotion).**
> 1. **Clean RC2 Rebase + `sm_120a` Register Spill Trap Caught & Fixed:** Internal run's `4c32380d` (+ parent `02399f7b`) rebased onto RC2 champion `6278d542` with **0 merge conflicts** (`84a9e50b`), integrating cleanly with `11875920`'s fused `commit_and_draft_begin` CUDA graph. Tier-0 `ptxas` caught an `sm_120a` register spill in `q4df2_screen_top16_kernel<true>` (**16 B stack / 16 B spill stores / 12 B spill loads** at 63 regs; `<false>` at 83 regs). Commit **`c05ea5b2`** eliminates the spill cleanly by streaming a single `Q80Row64` per warp iteration: **`56` regs `<true>`, `64` regs `<false>`, 0 B stack / 0 spill stores / 0 spill loads** across all 18 `dflash2_q4.cu` kernels (`max_smem = 40,960 B <= 101,376 B`), **CTest 2/2 PASS**.
> 2. **Exact Greedy Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`): PASS (`3,840 / 3,840` `spec_0`, `3,840 / 3,840` `spec_8`, 26/26 checks):** 100% bit-exact vs untouched RC2 `6278d542` and vs `screen=0` across `c=1, 4, 8`, both `q80p_2048=1` (`<true>`) and `q80p_2048=0` (`<false>`), and all `c=1` zero-slot repeats.
> 3. **Calibrated `tail_lse` & `-236 MiB` Peak VRAM Confirmed on `sm_120a`:** Drafter VRAM drops **`720.18 → 595.88 MiB` (`-124.30 MiB`, `-17.26%`)** and total GPU peak VRAM drops **`23,428 → 23,192 MiB` (`-236.0 MiB` vs `screen=0`, `-238.0 MiB` vs RC2 `23,430 MiB`)** with **zero over-drafting** (`c=1` drafts `502/1,240 = 40.48%`, `4.052 off/win` vs RC2 `503/1,244 = 40.43%`, `4.079 off/win`).
> 4. **Cold ABBA (`c=1, 4, 8` DF2, 745 GB/s GDDR7, stock 200 W, `df2_busy_slots=0`) & Tier-2 `fast_gate`: PASS with `c=8` GDDR7 Caveat:**
>    - **`c=1`:** `stream×c` `302.03 → 307.00 tok/s` (`+1.64%` vs `screen=0`, **`-0.01%`** vs RC2 `307.03`, engine `8.664` vs `8.690 ms/win`); E2E `132.51 → 130.14` (`-0.45%` vs RC2 `130.72`). **Neutral.**
>    - **`c=4`:** `stream×c` `459.38 → 438.54 tok/s` (`-4.54%` vs noisy `screen=0` spread `5.79%`, **`-0.39%`** vs RC2 `440.24`); E2E `158.34 → 158.54` (`+0.12%` vs `screen=0`, **`-0.01%`** vs RC2 `158.56`). **Neutral.**
>    - **`c=8`:** `stream×c` `594.66 → 574.90 tok/s` (**`-3.32%`** vs tight `0.41%`-spread `screen=0`, **`-2.74%`** vs RC2 `591.08`); E2E `172.68 → 170.21` (`-1.43%` vs `screen=0`, `-0.74%` vs RC2 `171.49`); engine `65.26 → 66.49 ms/win` (`+1.89%` slower). **Real `c=8` regression on high-BW GDDR7 when `df2_busy_slots=0`** because 4× 16-col 2-bit DP4A passes read `4 × 151.56 = 606 MiB` vs 1× `272.81 MiB` FP4 Tensor Core GEMM.
>    - `fast_gate.py --tier 2 --quality-mode exact --parity-first`: **PASS** vs both RC2 champion (`8k_c1_tok_s` `-0.010%`, `8k_c8_tok_s` `-0.746%`) and `screen=0` (`8k_c1_tok_s` `+1.646%`, `8k_c8_tok_s` `-1.430%`).

---

## 1. Lineage, SHAs & Build Provenance

| Artifact | Value |
|---|---|
| **Queue Card** | `queue/basalt-sm120/012-optbot171-nvfp4-df2-2bit-screen-tail-lse-sm121-sm120-cross.json` (internal run) |
| **Original `sm_121` KEEP** | `private lab engine @ 4c32380d518044bd832900140fe5dbd625501ecc` (parent `02399f7bb59b52c69e1feed5a869e640efb47bd9`, archive `basalt-gb10-gb10-n2-nvfp4-df2-2bit-screen-tail-lse-4c32380d`) |
| **RC2 Champion Baseline** | `private lab engine @ 6278d54247f615a6103b7b917b87d6d173cfa13d` (`release/qwen4-rc2-unified`), `sm_120a` CAS SHA-256 `32a97ea77cef4625b103b74c56810e3a651e712e9c594b3ab321fa397fa1613b` |
| **Rebased RC2 Stack (pre-spill fix)** | `84a9e50b94474333d298c3d7287198cac8d9fd2a` (parent `165cd3cc33c25e105fe1ac1fcd2c7cb462b35a7f`, 0 conflicts vs `6278d542`; caught 16 B spill on `sm_120a`) |
| **Verified Zero-Spill Candidate** | `private lab engine @ c05ea5b2135af75e0ec627f1069c694255f229f9` (`opt/qwen4-rc2-df2-2bit-screen-tail-lse`), `sm_120a` CAS SHA-256 `cf8ca3e9318eb65a3fce3ae5c65f27f328393cad138857b62fa92590f5443c22` |
| **Toolchain & Host** | Built exclusively on RTX PRO 4500 host (zero builds on control plane), GCC 15.2.1 / CUDA 13.4 (`V13.4.92`), `-gencode arch=compute_120a,code=sm_120a`, `BASALT_MODELS=qwen4exp`, identical toolchain for baseline and candidate |
| **Hardware & Weights** | NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`, 82 SMs, 48 MB L2, 745 GB/s GDDR7, **stock 200.0 W power limit / 2,392 MHz median SM**), `Qwen4-35B-A3B-NVFP4.basalt` + `RadixArk--Qwen4-35B-A3B-Dflash2`, 100% resident (`10,240/10,240` experts, `0` spills) |

---

## 2. Tier-0 `sm_120a` `ptxas` Audit (Spill Trap Root-Cause & Fix) & CPU CTests

On `sm_121a` (CUDA 13.0), `q4df2_screen_top16_kernel<true>` landed at exactly `64` registers under `__launch_bounds__(512)`. On `sm_120a` (CUDA 13.4), keeping two 24-register `Q80Row64` buffers (`cur` + `nxt` = 48 live registers) across the `q80p` bit-plane unpack pushed `ptxas` over the 64-register 2-CTA cliff, emitting **16 B stack frame / 16 B spill stores / 12 B spill loads** (`tier0-dflash2_q4-rebased.json`, `passed: false`).

Commit `c05ea5b2` (`src/models/qwen4exp/kernels/dflash2_q4.cu`, `+5 / -9` lines) streams a single `Q80Row64` per warp iteration (16 warps/CTA already keep 16 rows in flight per SM while preserving bit-exact `q80_row64_dot` arithmetic order):

| `sm_120a` Screen Kernel (`dflash2_q4.cu`, CUDA 13.4) | `84a9e50b` (Pre-Fix) Regs / Stack / Spills | `c05ea5b2` (Fixed) Regs / Stack / Spills | `ptxas` Static SMEM | Limit |
|---|---|---|---|---:|
| `q4df2_head_screen_pack_kernel<false>` | `56` / `0` / `0, 0` | **`56` / `0` / `0, 0`** | `0 B` | `<= 101,376 B` |
| `q4df2_head_screen_pack_kernel<true>` | `56` / `0` / `0, 0` | **`56` / `0` / `0, 0`** | `0 B` | `<= 101,376 B` |
| `q4df2_screen_score_cols_kernel<8>` (`c=1`) | `114` / `0` / `0, 0` | **`114` / `0` / `0, 0`** | `20,480 B` (20 KiB) | `<= 101,376 B` |
| `q4df2_screen_score_cols_kernel<16>` (`c=2..64`) | `119` / `0` / `0, 0` | **`119` / `0` / `0, 0`** | `40,960 B` (40 KiB) | `<= 101,376 B` |
| `q4df2_screen_top16_kernel<false>` | `83` / `0` / `0, 0` | **`64` / `0` / `0, 0`** | `6,808 B` (6.65 KiB) | `<= 101,376 B` |
| `q4df2_screen_top16_kernel<true>` | `63` / **`16 B`** / **`16 B st, 12 B ld`** *(FAIL)* | **`56` / `0` / `0, 0`** *(PASS)* | `6,808 B` (6.65 KiB) | `<= 101,376 B` |

- **`compile_stage.py check-ptxas` (`tier0-dflash2_q4-c05ea5b2.json`):** **`passed: true`**, `max_smem_bytes = 40,960 <= 101,376`, **`total_stack_bytes = 0`**, **`total_spill_stores = 0`**, **`total_spill_loads = 0`**, `0` violations across all 18 kernels in `dflash2_q4.cu`.
- **CPU CTests (`ctest.log`):** **2/2 PASS (0.01 s)** — `qwen4_slot_reset_test` PASS + `df2_head_screen_cpu_test` PASS (including `test_tile_tail_lse_algebra()`).

---

## 3. Exact Greedy Token-ID Parity Gate (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

All 17 legs ran cold with `--kv int8 --ple-io direct --expert-cache 10240 --resident-experts --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --max-context 8704 --deterministic-parity --exp a3b_down_stream_min=65,q80p_2048={1,0},df2_max_t=40,df2_nvfp4_head_screen={0,1}` (`128` greedy tokens/row; `c=1`: 5 fixtures incl. 8K + zero-slot repeat of `conv`; `c=4`: 2 rounds; `c=8`: 2 rounds):

- **Runtime active-path proof:**
  - Untouched RC2 `6278d542`: `drafter: DFlash 2 head + scratch ready (total 720.18 MiB)`
  - `c05ea5b2 screen=0`: `drafter: DFlash 2 NVFP4 head + scratch ready (total 720.18 MiB)`
  - `c05ea5b2 screen=1`: `drafter: DFlash 2 2-bit head screen + scratch ready (total 595.88 MiB)` (**`-124.30 MiB`**)

| Concurrency | Tokens | `c05ea5b2 spec_0` vs RC2 `spec_0` | `c05ea5b2 s0` vs RC2 `df2` | `c05ea5b2 s1` vs `c05ea5b2 s0` | `c05ea5b2 s1` vs RC2 `df2` | `c05ea5b2 s1` vs RC2 `spec_0` | Drafts (`RC2 / s0 → s1`) |
|---|---:|---|---|---|---|---|---|
| `c=1` (`q80p=1`, incl. repeat) | `768` | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `529/1,736` (`30.47%`) → `529/1,729` (`30.60%`) |
| `c=4` (`q80p=1`, 16-col 40 KiB) | `1,024` | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | `640/986` (`64.91%`) → `642/991` (`64.78%`) |
| `c=8` (`q80p=1`, 2 rounds) | `2,048` | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | **BIT-EXACT** | Pre-existing `r1 s6 prose@120` matches RC2 100% | `1,293/1,966` (`65.77%`) → `1,294/1,973` (`65.59%`) |
| `c=1, 4` (`q80p=0` raw Q8_0) | `1,792` | — | — | — | **BIT-EXACT** | **BIT-EXACT** | Identical to `q80p=1` (`529/1,729`, `642/991`) |
| **Formal `fast_gate` Tier-1** | **`3,840 / mode`** | **PASS (`spec_0`)** | — | **BIT-EXACT** | **PASS (`spec_8`)** | **26/26 Checks PASS** | `parity/fast_gate_tier1.json`: **PASS** |

> **Diagnostic note (`c=8` `r1 s6 prose@120`):** Untouched RC2 `6278d542` `--spec 8` differs from `--spec 0` at Round-1 Slot-6 `prose@120` (token idx `1912`, `6697` vs `4131`, 8 trailing tokens — the same pre-existing 82-SM batched DF2 drift previously documented in internal run). Candidate `c05ea5b2 screen=1` matches untouched RC2 `6278d542` `--spec 8` **2,048 / 2,048 bit-exact** across both rounds.

---

## 4. Cold Bracketed ABBA + RC2 Champion Cross-Check (`speed_receipt.py --profile iterate`, Skip Prefill)

Five cold server arms (`A1_screen0 → B1_screen1 → B2_screen1 → A2_screen0 → C1_rc2_champ`), fresh `serve.server` process per arm, 8K calibrated prompts (`code` + `structured`, `reps=2`, `max_tokens=200`, `temperature=0`, `--nonce-seed sm120-tail-lse-v1`), `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --max-running 32 --max-context 8704 --spec 8 --dflash2 --exp a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40,...`. All 30/30 HTTP cells valid (`prompt_tokens_ok=true`), `0 BWAIT`, stock `200.0 W` power limit and `2,392 MHz` median SM clock verified on every arm.

### 4.1 Combined Concurrency Summary (`code + structured` Mean)

| Metric (`8K int8 DF2`) | `screen=0` (`A1 / A2`, mean) | `screen=1` (`B1 / B2`, mean) | Untouched RC2 `6278d542` (`C1`) | `B` vs mean `A` | `B` vs RC2 `6278d542` |
|---|---:|---:|---:|---:|---:|
| **`c=1` HTTP `stream×c` (tok/s)** | `308.18 / 295.89` (**302.03**, spread `4.07%`) | `307.72 / 306.27` (**307.00**) | **307.03** | `+1.64%` (`-0.38%` vs bestA) | **`-0.01%`** |
| **`c=1` HTTP E2E (tok/s)** | `136.69 / 128.33` (**132.51**) | `130.05 / 130.23` (**130.14**) | **130.72** | `-1.79%` | **`-0.45%`** |
| **`c=1` Engine `ms/win` / tok/s** | `8.622 / 9.004` (`8.813 ms`, `297.8 tok/s`) | `8.645 / 8.682` (**`8.664 ms`**, `301.8 tok/s`) | **`8.690 ms`** (`301.82 tok/s`) | `-1.69% ms/win` | **`-0.30% ms/win`** |
| **`c=4` HTTP `stream×c` (tok/s)** | `446.08 / 472.68` (**459.38**, spread `5.79%`) | `438.82 / 438.26` (**438.54**) | **440.24** | `-4.54%` | **`-0.39%`** |
| **`c=4` HTTP E2E (tok/s)** | `157.05 / 159.64` (**158.34**) | `158.67 / 158.41` (**158.54**) | **158.56** | **`+0.12%`** | **`-0.01%`** |
| **`c=4` Engine `ms/win`** | `36.617 / 34.879` (`35.748 ms`) | `35.484 / 35.065` (**`35.275 ms`**) | **`34.848 ms`** | `-1.32% ms/win` | `+1.22% ms/win` |
| **`c=8` HTTP `stream×c` (tok/s)** | `595.88 / 593.44` (**594.66**, spread `0.41%`) | `576.40 / 573.40` (**574.90**) | **591.08** | **`-3.32%`** *(2/2 < minA)* | **`-2.74%`** |
| **`c=8` HTTP E2E (tok/s)** | `173.39 / 171.96` (**172.68**) | `170.53 / 169.89` (**170.21**) | **171.49** | **`-1.43%`** | **`-0.74%`** |
| **`c=8` Engine `ms/win`** | `65.051 / 65.472` (`65.262 ms`) | `66.406 / 66.580` (**`66.493 ms`**) | **`65.750 ms`** | **`+1.89% ms/win`** | **`+1.13% ms/win`** |
| **Drafter Head + Scratch VRAM** | `720.18 MiB` | **`595.88 MiB`** | `720.18 MiB` | **`-124.30 MiB` (`-17.26%`)** | **`-124.30 MiB`** |
| **Total GPU Peak VRAM** | `23,428 MiB` | **`23,192 MiB`** | `23,430 MiB` | **`-236.0 MiB`** | **`-238.0 MiB`** |
| **`c=1` Drafts Acc / Off (`4×200`)** | `502.5 / 1,245` (`40.36%`, `4.082/win`) | **`502 / 1,240`** (`40.48%`, `4.052/win`) | `503 / 1,244` (`40.43%`, `4.079/win`) | **`-0.40%` off** (`+0.12 pp`) | **`-0.32%` off** (`+0.05 pp`) |
| **`c=8` Drafts Acc / Off (`32×200`)** | `3,753.5 / 7,833` (`47.92%`, `2.914/win`) | `3,756.5 / 7,857.5` (`47.81%`, `2.927/win`) | `3,753 / 7,835` (`47.90%`, `2.916/win`) | `+0.31%` off (`-0.11 pp`) | `+0.29%` off (`-0.09 pp`) |

### 4.2 Raw Per-Cell ABBA Table (All 6 Cells × 5 Cold Arms)

| Cell | `A1_screen0` `stream×c` / E2E | `B1_screen1` `stream×c` / E2E | `B2_screen1` `stream×c` / E2E | `A2_screen0` `stream×c` / E2E | `C1_rc2` `stream×c` / E2E | `B` vs `A` (`stream×c` / E2E) | `B` vs `RC2` (`stream×c` / E2E) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `code c=1` | `289.55` / `133.32` | `289.15` / `121.28` | `288.04` / `122.15` | `280.86` / `120.57` | `288.49` / `122.52` | `+1.19%` / `-4.12%` | `+0.04%` / `-0.66%` |
| `structured c=1` | `326.80` / `140.07` | `326.29` / `138.81` | `324.50` / `138.30` | `310.93` / `136.09` | `325.57` / `138.93` | `+2.05%` / `+0.34%` | `-0.05%` / `-0.27%` |
| `code c=4` | `393.64` / `151.33` | `443.04` / `156.95` | `435.48` / `156.05` | `451.08` / `157.97` | `440.52` / `156.66` | `+4.00%` / `+1.20%` | `-0.29%` / `-0.10%` |
| `structured c=4` | `498.52` / `162.77` | `434.60` / `160.39` | `441.04` / `160.76` | `494.28` / `161.31` | `439.96` / `160.45` | `-11.80%` / `-0.90%` | `-0.49%` / `+0.08%` |
| `code c=8` | `577.52` / `172.64` | `552.64` / `169.05` | `552.00` / `168.42` | `566.56` / `170.25` | `568.40` / `170.06` | **`-3.45%`** / `-1.58%` | **`-2.83%`** / `-0.78%` |
| `structured c=8` | `614.24` / `174.15` | `600.16` / `172.00` | `594.80` / `171.36` | `620.32` / `173.67` | `613.76` / `172.91` | **`-3.21%`** / `-1.28%` | **`-2.65%`** / `-0.71%` |

### 4.3 Board Telemetry (Stock 200 W Verification)

| Arm | Peak VRAM (MiB) | Median SM (MHz) | Peak Power / Limit (W) | Max Temp (°C) | `BWAIT` |
|---|---:|---:|---:|---:|---:|
| `A1_screen0` | `23,428` | `2,392` | `204.3 / 200.0` | `68.1` | `0` |
| `B1_screen1` | **`23,192`** | `2,392` | `203.0 / 200.0` | `72.0` | `0` |
| `B2_screen1` | **`23,192`** | `2,392` | `203.7 / 200.0` | `73.3` | `0` |
| `A2_screen0` | `23,428` | `2,392` | `203.0 / 200.0` | `73.8` | `0` |
| `C1_rc2_champ` | `23,430` | `2,392` | `204.1 / 200.0` | `74.0` | `0` |

- **Formal `fast_gate.py --tier 2 --quality-mode exact --parity-first`:**
  - `gate_pass.json` (vs RC2 champion `6278d542`): **PASS** (`8k_c1_tok_s` `307.03 → 307.00` `-0.010%`, `8k_c8_tok_s` E2E `171.49 → 170.21` `-0.746%`, `spec_0` & `spec_8` `3,840/3,840`).
  - `gate_pass_vs_screen0.json` (vs `screen=0`): **PASS** (`8k_c1_tok_s` `302.03 → 307.00` `+1.646%`, `8k_c8_tok_s` E2E `172.68 → 170.21` `-1.430%`).

---

## 5. Mechanistic Cross-Arch Analysis (`sm_121` 273 GB/s vs `sm_120` 745 GB/s)

1. **Why `sm_121` GB10 won `+3.02%` at `c=1` while `sm_120` PRO 4500 is flat (`-0.01%` vs RC2):** On 273 GB/s LPDDR5x, reading the `272.81 MiB` NVFP4 draft head costs `~1.0+ ms` per `25 ms` window (`4%` of window time), so replacing it with the `151.56 MiB` 2-bit screen saves `0.76 ms/win` (`+3.02%`). On 745 GB/s GDDR7, reading `272.81 MiB` on FP4 Tensor Cores costs only `~0.37 ms` per `8.69 ms` window, matching the DP4A 2-bit screen + 128-row Q8_0 rescore within noise (`8.664` vs `8.690 ms/win`) while still saving **`-236 MiB` Peak VRAM**.
2. **Why `c=8` regressed `-2.74%..-3.32%` `stream×c` (`+1.23 ms/win`) on `sm_120` (`df2_busy_slots=0`) but was flat on GB10 (`df2_busy_slots=8`):** GB10 defaults to `df2_busy_slots=8` (disabling DFlash2 at `c=8`), whereas `sm_120` defaults to `df2_busy_slots=0` (drafting `D_rows <= 56` rows per `c=8` window). In `screen=1`, `q4df2_head_screen_top16` chunks `D_rows` in groups of `16` columns, reading the `151.56 MiB` 2-bit screen **4 times (`606 MiB` DRAM + 4 DP4A sweeps + up to 7,168 Q8_0 row rescores)** versus a **single `272.81 MiB` FP4 Tensor Core GEMM** in `screen=0` (`2.22×` less DRAM traffic).
3. **Deployment & Promotion Rule:** Keep `df2_nvfp4_head_screen=0` as the default on 32–96 GB discrete `sm_120` GPUs; enable `df2_nvfp4_head_screen=1` on `sm_121` GB10 (KEEP `+3.02%`) and promote `c05ea5b2` to `RTX 5060 Ti box` 16 GB RTX 5060 Ti (448 GB/s GDDR7, VRAM-starved, where `-236 MiB` peak VRAM directly reclaims ~30–40 GPU-resident MoE experts or KV headroom). Future `sm_120` work can also gate batched screen chunking to `D_rows <= 16` or raise `kScreenColsWide`.

## 6. Artifacts

- `tier0-dflash2_q4-rc2.json`, `tier0-dflash2_q4-rebased.json`, `tier0-dflash2_q4-c05ea5b2.json`, `ptxas-dflash2_q4-c05ea5b2.log`, `ctest.log`: Full `sm_120a` `ptxas` before/after spill-fix audit and CPU CTest receipt.
- `parity/parity_summary.json`, `parity/fast_gate_tier1.json`: Complete 26-check exact greedy token-ID parity and Tier-1 `fast_gate.py` PASS receipt.
- `abba_summary.json`, `gate_pass.json`, `gate_pass_vs_screen0.json`, `perf_for_gate.json`, `cal_cache.json`, `abba/<arm>/receipt.json`: Cold 5-arm ABBA + RC2 champion receipts and Tier-2 `fast_gate.py` PASS receipts.
- `harness/`: Exact build (`build-531c1b.sh`), parity (`parity-a11015.py`), and ABBA (`abba-84c075.py`) scripts.
