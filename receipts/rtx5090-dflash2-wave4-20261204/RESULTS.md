# RTX 5090 32 GB — DFlash2 + Clean Wave-4/5/6 Stack (`Qwen4-35B-A3B-NVFP4`)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9`, `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**

## Summary & Winning Recipe (`lane3/dflash2-wave6-full`, `4849207c8`)

- **Winning branch / commit:** `private lab engine` branch `lane3/dflash2-wave6-full`, commit `4849207c8` (`bins/wave6full`, sha256 `f05ee80f1a484c2fb4dd09e8558cd34e1192af382046cc2d7406b31c595e13f9`)
- **Stack lineage (all parity-clean on pinned control `9e738488`):**
  1. `lane1/dflash2-clean-control` (`86e1b56d`) — DFlash2 CUDA-graphed tap projection + KV commit
  2. `0e5978d0` + `944a95cb` (`wave4/opt2-gdn-qsa-parity-clean`) — A3B GDN & QSA optimizations keeping Q6_K z-gate on reference arithmetic
  3. `aab379f2` (`wave5/dflash2-interwindow-gap-fix`) — solo/batched graphed DFlash2 commit/draft & pipelined host emit
  4. `7466b6e84` (`wave5/dflash2-block-and-policy-opt`) — full block draft on resident `c=1` (run with **`--exp df2_max_t=8,df2_solo_policy=0`** so `DraftPolicy` stays active on graphed solo)
  5. `d44b3143` (`wave6/ka3b-tma-nvfp4-experts`) — SM120 TMA+MMA streaming grouped experts for `kA3b` (`2048x512`, `kNvMaxGroups=640`, `down_stream<40, 512>`, `gu_stream<40, 2048, 2>`)
  6. `ce4ef1ac` + `df24e4d2` (`wave6/ka3b-q80p-vhead-2048`) — `B=64` (`N=2048`) `4+4` bit-plane `q80p` two-stage LM-head screen (`1152 B/row`, `-47%` screen bytes) + `keep==1` draft-seeded exact threshold
- **Exact residency & flags (`10,240/10,240` experts resident on every arm — `every expert is resident`, `0` PCIe swaps):**
  - 8K max `c=1` speed: `--ple-io ram --kv int8 --spec 8 --dflash2 <MODEL_DIR>/RadixArk--Qwen4-35B-A3B-Dflash2 --exp df2_max_t=8,df2_solo_policy=0 --max-running 8` -> **`428.55 tok/s`** HTTP `c=1` mean (`411.26 / 407.94 / 466.45`), peak `21316 MiB`
  - 8K unified low-VRAM (`direct + int8`): `--ple-io direct --kv int8 --spec 8 --exp df2_max_t=8,df2_solo_policy=0` -> **`426.25 tok/s`** HTTP `c=1` (**`1.737x`** vs `direct+int8` plain `245.37`, **`1.954x`** vs `ram+fp16` plain `218.12`), **`402.20 tok/s`** `c=4` agg (`190.68 / 190.08 / 189.82`/stream), **`434.22 tok/s`** `c=8` agg (`110 t/s`/stream), peak `21316 MiB`
  - 64K (`65,536` exact tokens, `direct + int8`, `max_running=1` / `max_running=4`): **`425.48 tok/s`** (`max_running=1`, peak `21080 MiB`) / **`393.72 tok/s`** (`max_running=4`, peak `21994 MiB`, **`1.769x`** vs plain `240.53`)
  - 512K (`524,288` exact tokens, `direct + int8 --kv-resident 0`, `GEN 400`, `10,240/10,240` slots): **`335.41 tok/s`** mean (`311.03 / 319.87 / 375.33`, **`1.547x`** vs plain `216.85`), peak **`26502 MiB`** (`25.88 GiB / 31.84 GiB`)
  - Native engine `GEN 400` at 8,192 exact tokens (`direct + int8`): `8192-code 413.05`, `8192-prose 315.46`, **`8192-structured 810.04 tok/s`** (mean `512.85 tok/s`)

## Hardware, Stock Clocks & Measurement Hygiene

- **Machine:** `RTX 5090 box`, `NVIDIA GeForce RTX 5090` (`sm_120`, 170 SMs, `32,607 MiB` GDDR7, `1,792 GB/s` spec), driver `610.43.02`, VBIOS `98.02.2E.40.7F`, `/usr/local/cuda-13/bin/nvcc`, PCIe `Gen5 x16` max (`Gen1 x16` idle), CPU `AMD Ryzen 9 9950X` (`16c / 32t`), `94,191 MiB` host RAM, `529 GiB` free on `/`.
- **Stock Clocks & Power Disclosure:** `0 MHz` graphics/memory OC offsets; automatic factory dynamic switching (`P0`/`P1`/`P3`/`P8`, SM clock up to `2887–2895 MHz` during 8K burst and `~2542–2580 MHz` sustained during 64K/512K prefill/decode; memory clock `13801–14001 MHz`). Host GPU power limit is configured at **`450.00 W`** (NVIDIA driver default / max `600.00 W`, observed median `404–450 W`, transient peak `468.2 W`).
- **HTTP `--answer-room 0` Hygiene:** `serve.server` defaults to `--answer-room auto`, which triggers a `200`-token thinking cutoff mid-stream on 400-token reasoning completions with `--prompt-cache 0` and re-prefills `~8,392` tokens per request. Passing `--answer-room 0` to `serve.server` disables that mid-stream re-prefill. No `--decode-timing` or `--profile` instrumentation was active on any timed arm.

## Bit-Exact Greedy Parity & Kernel Verification (`10,240/10,240` Slots)

Every promoted binary matched **512/512** greedy IDs across all 4 native fixtures (`conv`, `struct`, `prose`, `code` × `128` IDs = `512`) in BOTH `short` (`c=1`) and `batch` (`c=4`) at `df2_max_t=0`, `8`, and `16` against pinned control `9e738488` (for FP16 KV) / `ref-direct-int8-0` (for INT8 KV) AND same-binary `--spec 0` across all 3 I/O+KV modes (**18/18 checks = `512/512`**):

| Candidate | Commit | `bins/*` SHA256 | RAM FP16 (`6/6`) | Direct FP16 (`6/6`) | Direct INT8 (`6/6`) | Kernel Self-Tests | Verdict |
|---|---|---|---:|---:|---:|---|---|
| `clean` | `86e1b56d` | `354d9e2c` | 512/512 (6/6) | 512/512 (6/6) | 512/512 (6/6) | — | Baseline A |
| `opt2` | `57008b755` | `26de6143` | 512/512 (6/6) | — | — | — | Intermediate |
| `hc` | `0151dc5a9` | `b2b16eb2` | 512/512 (6/6) | 512/512 (6/6) | 512/512 (6/6) | — | REJECT (-1.8% vs opt2) |
| `stack1` | `7ade19cabb` | `2c7962a2` | 512/512 (6/6) | — | — | — | REJECT (`a194cd4a` HC8 drops `acc` to 9–27%) |
| `opt2full` | `8afc49234` | `13277259` | 512/512 (6/6) | — | — | — | Superseded by wave5 |
| `wave5` | `7466b6e84` | `39585933` | 512/512 (6/6) | 512/512 (6/6) | 512/512 (6/6) | — | Superseded by wave6 |
| `wave5vram` | `388803c7` | `b1698e9a` | 512/512 (6/6) | 512/512 (6/6) | 512/512 (6/6) | `native_grouped_parity` 0 fail; `--wide 8 --a3b` 0 rms diff (1438 GB/s) | Peak `ram+int8 c=1` (`431.28`) |
| `wave6tma` | `d44b3143` | `16eff9f3` | 512/512 (6/6) | 512/512 (6/6) | 512/512 (6/6) | Note: standalone test fixture hit `Setup::plan` T=1 `7>cap=4`; 18/18 model PASS | Surged `c=4`/`c=8` |
| `wave6combo` | `6a470ab10` | `3ccd1aff` | 512/512 (6/6) | 512/512 (6/6) | 512/512 (6/6) | — | REJECT (-5..8 tok/s `c=8` vs `wave6tma`) |
| **`wave6full`** | **`4849207c8`** | **`f05ee80f`** | **512/512 (6/6)** | **512/512 (6/6)** | **512/512 (6/6)** | **`q80_vhead_parity 20000 3` OK** (`2048 4+4+seed top_bad=0`) | **WINNER** |

## Cold 8K (`8,192` Exact Input Tokens, `GEN 400`, `reps=3`)

### 1. Cold A/B/A Bracket (`--ple-io ram --kv fp16`)

| Arm | Branch / Flags | `c=1` code / prose / struct | `c=1` mean | `c=4` stream (`agg`) | `c=4` agg mean | `c=8` stream (`agg`) | `c=8` agg mean | Peak VRAM |
|---|---|---|---:|---|---:|---|---:|---:|
| `A1` (`clean`) | `86e1b56d`, `s8`, `df2_max_t=16` | 373.15 / 348.93 / 379.70 | **367.26** | 158.73 / 156.87 / 161.24 (359.96 / 357.38 / 362.84) | 360.06 | 102.07 / 101.53 / 102.30 (413.69 / 411.81 / 413.63) | 413.04 | 21390 MiB |
| **`B` (`wave6full`)** | `4849207c8`, `s8`, `df2_max_t=8,df2_solo_policy=0` | **389.68 / 382.96 / 403.16** | **391.93** | **192.37 / 190.46 / 198.23** (399.40 / 398.32 / 407.07) | **401.60** | **109.63 / 109.06 / 108.53** (429.54 / 427.07 / 425.90) | **427.50** | 21316 MiB |
| `A2` (`clean`) | `86e1b56d`, `s8`, `df2_max_t=16` | 369.63 / 350.22 / 371.40 | **363.75** | 159.61 / 152.30 / 161.08 (360.90 / 355.27 / 362.50) | 359.56 | 101.94 / 102.77 / 102.26 (412.49 / 415.32 / 413.27) | 413.69 | 21392 MiB |
| `plain` (`clean`, `s0`) | `86e1b56d`, `--spec 0`, `reps=2` | 218.15 / 218.11 / 218.10 | 218.12 | 141.43 / 147.33 / 146.85 (339.05 / 346.89 / 345.31) | 343.75 | 103.07 / 103.32 / 103.94 (418.05 / 417.69 / 418.70) | 418.15 | 20312 MiB |

- `A1 -> A2` drift: `c=1` `-0.96%`, `c=4` `-0.14%`, `c=8` `+0.16%`.
- **`wave6full` (`B`) vs `clean` (`A` mean):** `c=1` **`+7.23%`**, `c=4` **`+11.61%`**, `c=8` **`+3.42%`** (and **`1.797x`** vs plain `ram+fp16`).

### 2. Cold 8K INT8 KV Modes (`bins/wave6full`, `s8 df2_max_t=8,df2_solo_policy=0`, `reps=3`)

| Arm | Mode | `c=1` code / prose / struct | `c=1` mean | `c=4` stream (`agg`) | `c=4` agg mean | `c=8` stream (`agg`) | `c=8` agg mean | Peak VRAM |
|---|---|---|---:|---|---:|---|---:|---:|
| **`ram+int8` DFlash2** | `--ple-io ram --kv int8` | **411.26 / 407.94 / 466.45** | **428.55** | 190.67 / 190.36 / 189.75 (402.42 / 402.04 / 402.18) | **402.21** | 110.33 / 109.77 / 110.21 (435.67 / 433.38 / 434.96) | **434.67** | 21316 MiB |
| **`direct+int8` DFlash2** | `--ple-io direct --kv int8` | **415.20 / 407.07 / 456.49** | **426.25** | 190.68 / 190.08 / 189.82 (403.08 / 401.61 / 401.90) | **402.20** | 110.44 / 109.81 / 110.15 (435.27 / 433.00 / 434.40) | **434.22** | 21316 MiB |
| `direct+int8` plain (`s0`) | `--ple-io direct --kv int8`, `reps=2` | 245.03 / 245.98 / 245.10 | 245.37 | — | — | 108.72 / 109.60 / 109.67 (434.10 / 436.28 / 435.81) | 435.40 | 20320 MiB |

### 3. Cold 64K & 512K Long-Context Scaling (`bins/wave6full`, `--ple-io direct --kv int8`, `10,240/10,240` Slots)

| Context | Arm | `max_running` | `kv-resident` | `max_tokens` | `c=1` code / prose / struct | `c=1` mean | Prefill tok/s | `c=4` stream (`agg`) | Peak VRAM | Speedup vs Plain |
|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|
| 65,536 | `wave6full` DFlash2 | 4 | 1 | 400 | 382.66 / 366.20 / 432.29 | **393.72** | 17,455–17,589 | 147.69 / 110.82 / 187.42 (93.29 / 92.92 / 93.49) | 21994 MiB | **1.637x** |
| 65,536 | `wave6full` DFlash2 | 1 | 1 | 400 | 377.37 / 427.48 / 471.60 | **425.48** | 17,483–17,559 | — | 21080 MiB | **1.769x** |
| 65,536 | `wave6full` plain (`s0`) | 4 | 1 | 400 | 240.55 / 239.84 / 241.21 | 240.53 | 17,374–17,590 | — | 20236 MiB | 1.000x |
| 524,288 | `wave6full` DFlash2 | 1 | 0 | 400 | 311.03 / 319.87 / 375.33 | **335.41** | 13,999–14,015 | — | **26502 MiB** | **1.547x** |
| 524,288 | `wave6full` plain (`s0`) | 1 | 0 | 400 | 216.64 / 217.05 / 216.85 | 216.85 | 13,977–14,014 | — | 25616 MiB | 1.000x |

## Sweep, Isolation & Rejected Arms Summary

- **HC8 `mixed_tap` regression (`REJECT`):** `bins/stack1` (`7ade19ca`) and RTX PRO 6000 box `a194cd4a` omit `mixed_tap` in `hc8_gr.cu` / `hc_fused_impl.cuh` `LR==256`, collapsing DFlash2 acceptance to 9–27% (`210.97 tok/s` `c=1`). `bins/hc` (`0151dc5a9`) fixed parity (`512/512`) but regressed `-1.8%` vs `bins/opt2` (`374.79` vs `381.61`), so HC8 was excluded.
- **DFlash2 policy & width sweep on `wave5` (`7466b6e84`):** Disabling `df2_solo_policy=1` (`--exp df2_max_t=8,df2_solo_policy=0`) restored solo acceptance (54–63%, `387.03` vs `365.97` under `df2_solo_policy=1`). `df2_fixed_win=1` (`312.18`), `df2_row_cost=0.005` (`327.29`), `df2_row_cost=0.0` (`312.20`), `df2_max_t=24` (`c=8` `386.97`), and `df2_max_t=32` (`c=8` `388.37`) all regressed and were rejected. `df2_max_t=8` gave the best `c=4`/`c=8` balance.
- **Isolation of `--ple-io direct` vs `--kv int8` (`wave5`):** Switching only to `--ple-io direct --kv fp16` gave `378.11 tok/s` (`-2.3%` vs `ram+fp16` `387.03`), whereas `--ple-io ram --kv int8` jumped to `424.02` (and `431.28` on `wave5vram`), proving quantized `int8` KV cache drives the `+9.5%` 8K `c=1` boost.
- **`wave5vram` vs `wave6tma` vs `wave6combo` vs `wave6full`:** `wave5vram` (`388803c7`) reached the top `ram+int8` `c=1` (`431.28`), while `wave6tma` (`d44b3143`) lifted `c=4` agg (`402.39`) and `c=8` agg (`433.01`). Combining only `4`-warp GU + `gy_cap=64` with `wave6tma` (`wave6combo`) slowed `c=8` (`425.30`). Adding `wave6/ka3b-q80p-vhead-2048` (`4+4` screen + draft-seeded `keep==1`) onto `wave6tma` (`wave6full`, `4849207c8`) delivered the highest overall balance: **`391.93` `ram+fp16` `c=1` / `401.60` `c=4` / `427.50` `c=8`**, **`428.55` `ram+int8` `c=1` / `402.21` `c=4` / `434.67` `c=8`**, **`426.25` `direct+int8` `c=1` / `402.20` `c=4` / `434.22` `c=8`**, **`425.48` at 64K**, and **`335.41` at 512K**.
- **Native engine `GEN 400` at 8,192 exact tokens (`direct + int8`, `s8 df2_max_t=8,df2_solo_policy=0`):** `wave5` `425.40 / 321.52 / 797.13` (mean `514.68 tok/s`); `wave6full` `413.05 / 315.46 / 810.04` (mean `512.85 tok/s`).
