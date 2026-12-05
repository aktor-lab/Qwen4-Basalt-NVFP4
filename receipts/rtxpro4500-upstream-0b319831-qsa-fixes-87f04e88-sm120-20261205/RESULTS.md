# RTX PRO 4500 Blackwell 32 GB (`RTX PRO 4500 box`, `sm_120a`): Upstream `22d2323f..0b319831` QSA + Session-Cache Fixes — cross-arch promotion gate (`87f04e88` on `20031013`, Item #245 / Item #214)

**Equal collaborators & co-authors:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: `KEEP` (Tier-2 PASS; throughput-neutral, exact).** Tier-0 `cuobjdump` with matched toolchains: only the 10 QSA-indexer kernels changed, with 0 spills, 0 stack and ≤ 2,176 B SMEM. Tier-1/2 exact greedy token-ID parity is **5,632 / 5,632**. In the cold `A1→B1→B2→A2` bracket (8K, DFlash2), c=1 decode is **+1.60 %**, c=8 aggregate E2E is **−0.60 %** and the c=8 session-pin probe is **+0.75 %**. Every protected cell is within the 2 % budget.

## Summary

- **Candidate:** `Maxrio9/basalt-lab` `opt/qwen4-upstream-0b319831-qsa-fixes` @ `87f04e88fb8f2d97805534b532bc513b105317c0`, CAS `33f5f8bf50d6412b3fa4cb7667e1db90fc3dabd5c628f6f82b21a1754704332d` (pre-staged).
- **Parent / A-arm:** `20031013d03097fde405d85559640d06bfeb8912`. It was **rebuilt on RTX PRO 4500 box** into CAS `44a9f3cb7aa12b181c00238e05274247c93f5b2f3a9a7bca72373a9ebc9cc293` using the candidate's exact toolchain: overlay `nvcc` CUDA 13.4.92 + `g++-15`, `BASALT_MODELS=qwen4exp`, `120a-real`, ccache. See `harness/build-parent.sh` and `cas-stage-parent.json`.
  - **Why the rebuild:** the queued baseline CAS `0b47770d…` was built in a CUDA 13.0.88 / GCC 13.3 container. The candidate used CUDA 13.4.92 / GCC 15.3. That toolchain difference alone changes 1,475 kernel resource signatures (`tier0/cross_toolchain_A0_vs_B_summary.txt`), which would confound the speed A/B. `0b47770d` was kept as an informational parity cross-check.
- **Queue cards settled:** `item214-upstream-0b319831-qsa-fixes-sm121-sm120-cross` (P12) and `item214-upstream-0b319831-qsa-fixes-sm120` (P20). Lane `basalt-sm120`, lease epoch 21.
- **Weights / drafter:** `Qwen4-35B-A3B-NVFP4.basalt` + DFlash2 (`./qwen4-basalt/qwen4-basalt/dflash2`, 720.18 MiB head + scratch).
- **Zero kernel edits** by this runner. Zero builds or compute on `CPU host`.

## Tier 0 — static resource check (`cuobjdump --dump-resource-usage`, A′ `44a9f3cb` vs B `33f5f8bf`)

The build logs captured no `ptxas -v` lines. The cached `CMAKE_CUDA_FLAGS` was empty, so `basalt_build.sh`'s env `CUDAFLAGS` was never applied. As a result `compile_stage.py check-ptxas` reported `kernels_checked: 0` and passed vacuously, for both the queued CAS manifests and this build. The tooling issue is reported upstream. The real Tier-0 check below uses `cuobjdump` on the two shipped binaries.

| | A′ parent | B candidate |
|---|---:|---:|
| Kernels | 4,001 | 4,001 |
| Kernels with changed resources | — | **10** (all QSA indexer: `commit_seg<0/1>`, `commit_layers<1>`, `append<0/1>` in `q4_moe` + `q4_flash`) |
| Changed-kernel regs | 37–39 | **40** (`append` 21 → 21) |
| Changed-kernel STACK / LOCAL (spill) | 0 / 0 | **0 / 0** |
| Changed-kernel static SMEM | 1,664 / 2,176 B | 1,664 / 2,176 B (≤ 101,376 B) |
| Binary-wide LOCAL (spill) kernels | 0 | 0 |
| Binary-wide max SMEM | 49,152 B | 49,152 B |

The `append` kernels appear as new/removed only because their signature gains a `RopeTab`-adjacent pointer argument; their resources are identical. Full dumps are in `tier0/*.gz`, and the diff is in `tier0/tier0_diff.txt`.

## Tier 1 / 2 — exact greedy token-ID parity (`fast_gate.py --quality-mode exact --parity-first --arch sm_120`)

Engine flags: `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --prompt-cache 0 --deterministic-parity --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`. The reference is the matched-toolchain parent `44a9f3cb`.

| Cell | Tokens / mode | spec_0 B vs A′ | spec_8 (DFlash2) B vs A′ | B spec_8 vs spec_0 | Drafts (A′ = B) |
|---|---:|---|---|---|---|
| c=1 (conv, struct, prose, conv, struct; zero-slot repeat) | 1,280 | BIT-EXACT, repeat OK | BIT-EXACT, repeat OK | BIT-EXACT | 929 / 2,541 (36.56 %) |
| c=4 cold BGEN | 512 | BIT-EXACT | BIT-EXACT | BIT-EXACT | 330 / 537 (61.45 %) |
| c=8 cold BGEN (8K slot 0) | 1,024 | BIT-EXACT | BIT-EXACT | BIT-EXACT | plain windows (`df2_busy_slots=8`) |
| **Total** | **2,816 / mode** | **2,816 / 2,816** | **2,816 / 2,816** | — | — |

`fast_gate_tier1.json`: **PASS**. `gate_pass.json` (Tier 2): **PASS**.

The informational cross-toolchain check (CUDA 13.0 CAS `0b47770d` vs A′ and vs B, c=1 and c=8, spec_0 and spec_8) is also **bit-exact** in all 6 comparisons. The toolchain change does not alter greedy outputs.

## Cold ABBA — decode and concurrency (`speed_receipt.py --profile iterate`, prefill not profiled)

Each arm started a fresh `serve.server` from its own source tree, so the candidate's `serve/` changes were exercised. Settings: 8K calibrated prompts (8,199 code / 8,210 structured tokens), c=1/4/8, 2 reps, 200 tokens, `--spec 8 --dflash2`, `--answer-room 0 --prompt-cache 0`, all 10,240 experts resident. All 24/24 cells were `valid`. The board stayed at the stock 200 W limit: mean SM clock 2,341–2,365 MHz, 189–191 W, max 74.5 °C.

Each arm then ran a **session-pin probe**: 8 concurrent requests with distinct `x-session-id` + `x-session-conversations: 1`, 200 tokens, 2 rounds.

| Metric (tok/s) | A′ (A1 / A2) | B (B1 / B2) | Δ vs mean A | Δ vs higher A | Separated |
|---|---:|---:|---:|---:|:-:|
| c=1 decode (stream) | 282.68 (284.42 / 280.94) | **287.19** (287.16 / 287.22) | **+1.60 %** | +0.97 % | yes |
| c=1 E2E | 129.23 (132.46 / 126.00) | 127.57 (127.57 / 127.57) | −1.29 % | −3.69 % | no (A spread 5 %, TTFT-dominated) |
| c=4 per-stream | 114.01 (117.94 / 110.08) | 120.86 (118.47 / 123.26) | +6.01 % | +2.48 % | yes |
| c=4 E2E aggregate | 161.52 (163.93 / 159.12) | 163.54 (163.75 / 163.32) | +1.25 % | −0.24 % | no |
| c=8 per-stream | 86.01 (85.39 / 86.62) | 84.63 (84.89 / 84.36) | −1.61 % | −2.30 % | yes |
| **c=8 E2E aggregate** | 182.88 (182.89 / 182.87) | 181.78 (182.27 / 181.29) | **−0.60 %** | −0.61 % | yes |
| c=8 session-pin probe aggregate | 551.80 (554.01 / 549.59) | **555.94** (574.45 / 537.42) | **+0.75 %** | +0.35 % | no |
| Peak VRAM (MiB) | 21,240 | 21,210 | −30 MiB | | |

Tier-2 perf gate (max regression 2 %): c=1 287.19 ≥ 277.03 PASS; c=8 181.78 ≥ 179.22 PASS.

**Interpretation.** The candidate is throughput-neutral on sm_120a, as expected: apart from the 10 QSA-indexer kernels, it is host/serve-side only, and on text-only prompts `rope_off == 0`.
- The c=1 decode gain comes entirely from the structured workload (311.2 vs 299.3–303.9). Code c=1 is flat (263.1–263.3 vs 262.6–264.9).
- The c=8 per-stream and aggregate dips are small (−0.6 % aggregate) but appear in both B legs. Watch them in the RTX PRO 6000 box Tier-3 bracket.
- The `x-session-conversations: 1` slot-pin path does not regress 8-stream aggregate throughput.

## Follow-ups

- Promoted to Tier-3 on the RTX PRO 6000 box flagship and to the `RTX 5060 Ti box` 16 GB low-cache queue through `gpu_run.py settle --promote`.
- Tooling: `compile_stage.py check-ptxas` should fail when `kernels_checked == 0`. `basalt_build.sh` should pass `CUDAFLAGS` explicitly as `-DCMAKE_CUDA_FLAGS` so it does not depend on a fresh cache. It should also find binaries that the project links to `<src>/bin/`.
- Queue hygiene: the baseline CAS on sm_120 cards should match the candidate's toolchain. The CUDA 13.0 vs 13.4 drift changes 1,475 kernels' resource usage.
