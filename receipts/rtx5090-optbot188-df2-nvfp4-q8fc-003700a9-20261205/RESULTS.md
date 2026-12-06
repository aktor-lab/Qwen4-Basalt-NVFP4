# RTX 5090 32 GB (`sm_120a`, 170 SMs): Q8_0 `fc`/`conv` Planes for NVFP4 DFlash2 Drafter (`--exp df2_nvfp4_q8_fc=1` vs `=0`, `003700a9`) — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **CONDITIONAL (Opt-in VRAM / low-BW knob; REJECT for default / internal run 32–96 GB 1,792 GB/s cards; do NOT promote to RTX PRO 6000).**
  - **Correctness & Tier-0:** **100% PASS.** Host-only C++ change (`0` `.cu`/`.cuh` files touched; `4,001 / 4,001` identical CUDA kernels in `cuobjdump --dump-resource-usage` vs RC1 `4e74c440`, `0 B` SMEM delta, `0` new/increased spills, `0` register deltas; `qwen4exp_df2_nvfp4_q8_test` PASS). **100% bit-exact greedy target token-ID parity** (`4,608 / 4,608` matched tokens across `spec=0` `c=1/8` and `spec=8` `c=1/8`, plus `spec=0` oracle and cold A/A), with **100% identical deterministic draft acceptance** (`c=1` `876/2,912`, `c=8` `630/1,028` across `404` rounds).
  - **Drafter VRAM Delta:** Exact theoretical savings confirmed — DFlash2 drafter weights drop **`430.48 -> 402.36 MiB` (`-28.12 MiB`, `-6.53%`)**, reducing peak GPU VRAM by **`-33.0 MiB` mean** (`22,905 -> 22,872 MiB`, range `-26..-40 MiB`) across all matched ABBA legs.
  - **8K `int8` DFlash2 Matched Cold ABBA (`A1 -> B1 -> B2 -> A2`, identical `003700a9` binary, `c=1, 8`, prefill skipped):**
    - **`c=1` HTTP Decode:** `590.00 -> 586.64 tok/s` (**`-0.57%`** vs `mean(A)` / **`-0.71%`** vs `max(A1, A2)`, `0.29%` A-spread; both B legs strictly below both A legs; `code` `-0.17%`, `structured` `-0.91%`; HTTP E2E `-0.27%`).
    - **`c=1` Engine Decomposition:** Raw verify window latency improves by **`-0.38%`** (`5.047 -> 5.027 ms/win`, `-0.020 ms/win` — matching the `28.125 MiB / 1,792 GB/s = 0.0157 ms/win` bandwidth roof-line), but Q8_0 quantization of `fc` + `conv_a/conv_f` causes a reproducible **`-0.85%`** drop in `c=1` accepted draft length `dl` (`2.925 -> 2.900`, `0.00%` A-spread, driven by `structured` rep 2 `dl 3.1 -> 3.0`), yielding net `-0.45%` engine decode (`578.43 -> 575.80 tok/s`) and `-0.57%` HTTP decode.
    - **`c=8` Summed Stream Decode:** `1,251.84 -> 1,251.08 tok/s` (**`-0.06%`** vs `mean(A)` / **`-0.19%`** vs `max(A1, A2)`, flat within `0.26%` A-spread; `code` `-0.30%`, `structured` `+0.14%`; HTTP E2E `+0.04%`; engine `ms/win` **`-0.40%`**, `40.458 -> 40.295 ms/win`, engine `tps` `+0.37%`, `acc` `70.64% -> 70.80%`, `dl` `2.845 -> 2.841`).
- **Branch & Commit:** `private lab engine` branch `opt/qwen4-rc1-df2-nvfp4-q8fc-swiglu`, commit `003700a9808bc6c4ab68de58b9018a15d87d3fd3` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), binary SHA-256 `a5fa38dee49598a4565c3a5e3029cd6c36deb98be4b4659af80e0ef6dcda45fa` (Ubuntu 24.04 / GCC 13.3.0 / CUDA 13.0.88, `sm_120a`, native `GLIBC_2.38` execution). Both arm A (`df2_nvfp4_q8_fc=0`) and arm B (`df2_nvfp4_q8_fc=1`) ran on the **exact same binary** (`003700a9`), eliminating any compiler or layout confound.

## 1. Direct Independent C++ Diff & Tier-0 Static Audit (`4e74c440..003700a9`)

- **Diff (`5 files, +163/-22`, `0` `.cu`/`.cuh` files modified):**
  - `include/basalt/models/qwen4exp/decode/dflash2_nvfp4_q8.hpp` (new, 43 lines): alignment checks (`rows % 64 == 0`, `K % 128 == 0` matching `wgemm::Format::Q8` `RS=64, CH=128`), exact Q8_0 byte-size math (`34 B / 32 elems`), and `dflash2_nvfp4_small_fmt(bool)`.
  - `include/basalt/models/qwen4exp/decode/dflash2_nvfp4.hpp` (`+3/-2`): generalizes `fc_`, `conv_a`, `conv_f` pointers to `void*` and stores `small_fmt_` (default `wgemm::Format::Bf16`).
  - `src/models/qwen4exp/decode/dflash2_nvfp4.cpp` (`+52/-20`): reads `exp_flag("df2_nvfp4_q8_fc", 0.0)`, sizes `tmp_dev` and `ws_need()` for `small_fmt_`, quantizes `fc.weight` (`[2048, 10240]`: `40.00 -> 21.25 MiB`) and per-layer `conv_a`/`conv_f` (`10 × [512, 2048]`: `20.00 -> 10.625 MiB`) to Q8_0 planes via `quantize_bf16_q8_0` + `wg::q8_planes` at load time, logs `fc/conv=Q8|BF16` and total drafter MiB, and propagates `small_fmt_` into all `fc`, `conv_a`, `conv_f` `wg::Call` sites across solo and batched decode/commit paths. Clean, CUDA-graph safe, and strictly default-off (`df2_nvfp4_q8_fc=0`).
  - `tests/models/qwen4exp/df2_nvfp4_q8_test.cpp` + `CMakeLists.txt`: host unit test verifying alignment guards and exact `60.00 -> 31.875 MiB` (`-28.125 MiB`) byte counts (`ctest -R qwen4exp_df2_nvfp4_q8_test`: **PASS**).
- **Tier-0 Static Gate (`tier0.json`, `sm_120a`):** Differential `cuobjdump --dump-resource-usage` vs RC1 `4e74c440` (`72cc3331...`) confirmed **`4,001 / 4,001` identical CUDA kernels** (`added_kernels: []`, `removed_kernels: []`, `smem_deltas_vs_4e74c440: []`, `new_or_increased_spills_vs_4e74c440: []`, `register_deltas_vs_4e74c440: 0`, max static SMEM `49,152 B <= 101,376 B`).

## 2. Exact Greedy Token-ID Parity (`fast_gate.py --tier 1 --quality-mode exact --parity-first`)

Evaluated on RTX 5090 32 GB (`--kv int8 --ple-io direct --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --deterministic-parity --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65,df2_nvfp4_q8_fc={0|1}`, `parity/gate_pass.json`, `parity/spec0-summary.json`, `parity/spec8-summary.json`).

| Mode | Path / Concurrency | Prompts (`8,192` tok × `128` greedy out) | Exact Token IDs (`q8_fc=1` vs `=0`) | Drafts Accepted / Offered (`q8_fc=0 -> q8_fc=1`) | Drafter Weights / Peak VRAM | Residency / Overlap | Status |
|---|---|---|---:|---|---|---|---|
| Plain (`--spec 0`) | Solo `GEN` (`c=1`, `--max-running 1`) | `2 × 5` fixtures (`f00..f04`) | `1,280 / 1,280` | `0/0 -> 0/0` | `n/a` / `20,762 -> 20,762 MiB` | `10,240/10,240` (`0` CPU) | **PASS** |
| Plain (`--spec 0`) | `BGEN` (`c=8`, `--max-running 8`) | `f00..f07` | `1,024 / 1,024` | `0/0 -> 0/0` | `n/a` / `21,490 -> 21,490 MiB` | `10,240/10,240`, overlap `8/8`, `0` BWAIT | **PASS** |
| DFlash2 (`--spec 8`) | Solo `GEN` (`c=1`, `--max-running 1`) | `2 × 5` fixtures (`f00..f04`) | `1,280 / 1,280` (+ vs `spec_0` oracle & cold A/A) | `876/2,912 -> 876/2,912` (`30.082%`, exact) | **`430.48 -> 402.36 MiB`** (`-28.12 MiB`) / `21,144 -> 21,122 MiB` | `10,240/10,240` (`0` CPU) | **PASS** |
| DFlash2 (`--spec 8`) | `BGEN` (`c=8`, `--max-running 8`) | `f00..f07` | `1,024 / 1,024` | `630/1,028 -> 630/1,028` (`61.284%`, `404` rounds, `dl=2.5594`, exact) | **`430.48 -> 402.36 MiB`** (`-28.12 MiB`) / `22,754 -> 22,714 MiB` (`-40 MiB`) | `10,240/10,240`, overlap `8/8`, `0` BWAIT | **PASS** |
| **Total** | | | **`4,608 / 4,608`** | **100% identical drafts at `c=1, 8`** | **`-28.12 MiB` drafter weights** | **100% resident, `0` BWAIT, `0` mismatches** | **100% BIT-EXACT** |

## 3. Matched Cold ABBA (`A1 -> B1 -> B2 -> A2`) Decode & Concurrency (`8K` `int8` DFlash2)

Every leg launched a fresh Basalt server process on the identical `003700a9` binary with `--answer-room 0 --prompt-cache 0 --kv int8 --ple-io direct --spec 8 --dflash2 <dir>`, `--max-running 8 --max-context 8704`, `--profile iterate` (`code` & `structured` × 2 reps × 200 tok, `c=1, 8`), pre-populated `--cal-cache` (`probe_calls=0`, `cpt_source="cache"`, `valid=true`, calibrated prompt lengths `8,233` / `8,244`, drift `<= 0.635%`). Prefill was skipped per owner directive. Every leg stayed 100% VRAM resident (`10,240/10,240` expert slots, `0.0` CPU experts/layer).

| Concurrency `c` | Metric (`code` + `structured` mean unless noted) | A1 (`q8_fc=0`) | B1 (`q8_fc=1`) | B2 (`q8_fc=1`) | A2 (`q8_fc=0`) | Mean A -> Mean B | vs `mean(A)` | vs `best(A1, A2)` | A1/A2 Spread |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **HTTP Decode (`tok/s`)** | 589.15 | 586.95 | 586.33 | 590.85 | `590.00 -> 586.64` | **`-0.57%`** | **`-0.71%`** | `0.29%` |
| 1 | HTTP `code` / `structured` (`tok/s`) | 544.37 / 633.93 | 543.56 / 630.33 | 542.88 / 629.77 | 543.92 / 637.77 | `544.15->543.22` / `635.85->630.05` | `-0.17%` / `-0.91%` | `-0.21%` / `-1.21%` | `0.08%` / `0.60%` |
| 1 | HTTP E2E (`tok/s`) | 245.23 | 244.38 | 244.26 | 244.71 | `244.97 -> 244.32` | `-0.27%` | `-0.37%` | `0.21%` |
| 1 | Engine Decode (`tok/s`) | 580.50 | 573.68 | 577.93 | 576.35 | `578.43 -> 575.80` | `-0.45%` | `-0.81%` | `0.72%` |
| 1 | Engine `ms/win` (4 req mean) | 5.030 | 5.044 | **5.010** | 5.063 | `5.047 -> 5.027` | **`-0.38%`** | `-0.05%` | `0.66%` |
| 1 | Engine Accept `%` / `dl` | 56.25% / 2.925 | 56.25% / 2.900 | 55.75% / 2.900 | 56.50% / 2.925 | `56.38%->56.00%` / `2.925->2.900` | `-0.67%` / **`-0.85%`** | `-0.88%` / `-0.85%` | `0.44%` / `0.00%` |
| **8** | **Summed Stream Decode (`tok/s`)** | 1,250.24 | 1,251.72 | 1,250.44 | 1,253.44 | `1,251.84 -> 1,251.08` | **`-0.06%`** | `-0.19%` | `0.26%` |
| 8 | HTTP `code` / `structured` (`tok/s`) | 1,151.52 / 1,348.96 | 1,151.36 / 1,352.08 | 1,144.32 / 1,356.56 | 1,151.04 / 1,355.84 | `1,151.28->1,147.84` / `1,352.40->1,354.32` | `-0.30%` / `+0.14%` | `-0.32%` / `-0.11%` | `0.04%` / `0.51%` |
| 8 | HTTP Agg E2E (`tok/s`) | 321.62 | 321.55 | 321.25 | 320.92 | `321.27 -> 321.40` | `+0.04%` | `-0.07%` | `0.22%` |
| 8 | Engine Decode (`tok/s`) / `ms/win` | 82.86 / 40.370 | **83.01 / 40.272** | **82.87 / 40.319** | 82.39 / 40.547 | `82.63->82.94` / `40.458->40.295` | `+0.37%` / **`-0.40%`** | `+0.09%` / `-0.19%` | `0.57%` / `0.44%` |
| 8 | Engine Accept `%` / `dl` | 70.56% / 2.850 | 70.75% / 2.841 | 70.84% / 2.841 | 70.72% / 2.841 | `70.64%->70.80%` / `2.845->2.841` | `+0.22%` / `-0.16%` | `+0.11%` / `-0.33%` | `0.22%` / `0.33%` |
| — | **Drafter Weights Loaded (`MiB`)** | 430.48 (`BF16`) | **402.36 (`Q8`)** | **402.36 (`Q8`)** | 430.48 (`BF16`) | **`430.48 -> 402.36`** | **`-6.53%` (`-28.12 MiB`)** | **`-6.53%`** | `0.00%` |
| — | **Peak GPU VRAM (`MiB`)** | 22,896 | **22,870** | **22,874** | 22,914 | **`22,905 -> 22,872`** | **`-0.14%` (`-33.0 MiB`)** | `-0.10%` | `0.08%` |

- **Telemetry (`board.csv`):** Active median SM clocks `2,752 / 2,737 / 2,752 / 2,722 MHz`; active median power `444.7 / 443.9 / 448.0 / 447.4 W` (at 450 W TDP); max temp `63–65°C`.

## 4. Mechanistic Roof-Line Analysis & Verdict

- **Why throughput does not improve on RTX 5090 (1,792 GB/s, 32 GB):**
  - Quantizing `fc` (`2048 × 10240`) and `10 × conv_a/conv_f` (`512 × 2048`) from BF16 to Q8_0 saves `28.125 MiB` of weight reads per full draft+commit cycle (`18.75 MiB` in `fc` + `9.375 MiB` across `conv_a`/`conv_f`).
  - At RTX 5090's `1,792 GB/s` memory bandwidth, reading `28.125 MiB` less saves at most **`0.0157 ms/win`** (`~0.31%` of a `5.05 ms` `c=1` verify window) — matching our measured `-0.020 ms/win` (`-0.38%` at `c=1`) and `-0.163 ms/win` (`-0.40%` at `c=8`).
  - Meanwhile, on `c=1` `structured` rep 2, Q8_0 quantization of `fc`/`conv` shifts draft acceptance by `-1 pp` / `-0.1` tokens (`dl 3.1 -> 3.0`, reproducible across `B1` and `B2` vs `A1` and `A2`), reducing pooled `c=1` `dl` by `-0.85%` (`2.925 -> 2.900`, `0.00%` A-spread). Because `-0.85% dl` outweighs `-0.38% ms/win`, net `c=1` HTTP decode regresses `-0.57%` while `c=8` stays flat (`-0.06%`).
- **Recommendation:** Keep `--exp df2_nvfp4_q8_fc=0` (default) on 32–96 GB `1,792 GB/s` `sm_120` cards (RTX 5090, RTX PRO 6000); reject from internal run queue so flagship RTX PRO 6000 GPU time is not spent re-testing a non-win. Retain the default-off opt-in knob (`CONDITIONAL`) only for potential VRAM-tight `16 GB` (`448 GB/s`) or low-bandwidth `GB10` (`273 GB/s`) evaluations where `28.125 MiB` has 4–6.5× larger bandwidth leverage or buys resident expert/KV headroom.

## 5. Reproduction

- **Hardware:** NVIDIA GeForce RTX 5090 32 GB (`sm_120a`, 170 SMs, 1,792 GB/s, power limit 450 W (default 600 W)), stock clocks.
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt`, expert profile `qwen4exp-40x256.prof`, external NVFP4 DFlash2 drafter (`RadixArk--Qwen4-35B-A3B-Dflash2`).
- **Common Engine Flags:** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --max-context 8704 --max-running 8 --spec 8 --dflash2 <dir> --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65,df2_nvfp4_q8_fc={0|1}`.
- **Files in this receipt:** `RESULTS.md`, `binaries.sha256`, `tier0.json`, `parity/{gate_pass.json,spec0-summary.json,spec8-summary.json}`, `speed/{audit_summary.json,cal_cache.json}`, `speed/df2-8k-*/{receipt.json,residency.json,leg_done.json,command.txt,bench-command.txt}`.
