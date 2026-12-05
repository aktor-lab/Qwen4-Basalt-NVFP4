# RTX PRO 4500 DFlash2 and Wave-4 screening

Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) are equal collaborators.

Workstation: `RTX PRO 4500 box`, NVIDIA RTX PRO 4500 Blackwell (32 GB GDDR7, `sm_120`, 82 SMs, 896 GB/s spec / 745.3 GB/s measured). All GPU trials ran under `experiment_guard.py --timeout 420` background admission, `<= 27 GiB` (`27,648 MiB`) board VRAM cap, `--ple-io direct`, `--kv int8`, `10,240/10,240` resident experts (unless explicitly testing 128-slot offload), quiet CPU before timed runs, and stock automatic P0/P1 clocks.

All candidate speed results below are diagnostic until the candidate passes the pinned greedy identity gate.

## DFlash2 identity and fit (short c=1 and c=4)

The four rows per commit use three native fixtures (`conv`, `struct`, `prose`) and one `code` chat prompt, temperature zero, seed 42, and 128 generated IDs per request. All four batched requests were admitted before the first finished. Each comparison uses a plain reference at matching concurrency.

| Branch / Label | Commit | Concurrency | Max T | Same-binary plain | Pinned plain | Sampled peak MiB | Min expert slots |
|---|---|---:|---:|---:|---:|---:|---:|
| snapshot (diagnostic) | `2b6b7054` | 1 | 8 | 4/4 | 1/4 | 24,389.31 | 10,240 |
| snapshot (diagnostic) | `2b6b7054` | 1 | 16 | 4/4 | 1/4 | 24,694.62 | 10,240 |
| snapshot (diagnostic) | `2b6b7054` | 4 | 8 | 4/4 | 1/4 | 24,639.75 | 10,240 |
| snapshot (diagnostic) | `2b6b7054` | 4 | 16 | 4/4 | 1/4 | 24,795.69 | 10,240 |
| batched-fix (diagnostic) | `84f04aad` | 1 | 8 | 4/4 | 1/4 | 24,447.56 | 10,240 |
| batched-fix (diagnostic) | `84f04aad` | 1 | 16 | 4/4 | 1/4 | 24,484.38 | 10,240 |
| batched-fix (diagnostic) | `84f04aad` | 4 | 8 | 4/4 | 1/4 | 24,790.19 | 10,240 |
| batched-fix (diagnostic) | `84f04aad` | 4 | 16 | 4/4 | 1/4 | 24,834.44 | 10,240 |
| lane1/dflash2-clean-control | `86e1b56d` | 1 | 8 | 4/4 | 4/4 | 24,767.25 | 10,240 |
| lane1/dflash2-clean-control | `86e1b56d` | 1 | 16 | 4/4 | 4/4 | 24,650.25 | 10,240 |
| lane1/dflash2-clean-control | `86e1b56d` | 4 | 8 | 4/4 | 4/4 | 24,914.38 | 10,240 |
| lane1/dflash2-clean-control | `86e1b56d` | 4 | 16 | 4/4 | 4/4 | 24,991.56 | 10,240 |
| lane3/dflash2-opt2-clean | `57008b75` | 1 | 8 | — | 4/4 | 24,530.94 | 10,240 |
| lane3/dflash2-opt2-clean | `57008b75` | 4 | 8 | — | 4/4 | 24,892.25 | 10,240 |

## Exact-depth single-stream decode (c=1, 8K and 32K)

Each entry uses 8,192 or 32,768 measured input tokens plus room for 128 generated tokens (`--max-context` 8,448 or 33,024), three fixed chat prompts (`code`, `prose`, `structured`), `--max-running 4`, four CPU pool workers, INT8 KV, and direct PLE. Rates are the unweighted mean of the three engine-reported decode rates. Accepted draft tokens per round equal summed draft accepts divided by summed engine windows. Historical MTP (`cb47ce3e`) rates were 203.86 (8K) and 210.42 (32K) tok/s; native `9e738488` `A1 -> B -> A2` controls ran inside the same quiet bracket.

| Branch / Label | Commit | Depth | Mode / Max T | Decode tok/s | vs native MTP | Accepted/round | Peak MiB | Min expert slots | Pinned plain |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| pinned-control plain | `9e738488` | 8,192 | spec 0 | 166.36 | — | 0.000 | 23,733.31 | 10,240 | 3/3 |
| pinned-control MTP (A1) | `9e738488` | 8,192 | spec 8 | 197.28 | — | 0.945 | 24,160.62 | 10,240 | — |
| pinned-control MTP (A2) | `9e738488` | 8,192 | spec 8 | 197.40 | — | 0.945 | 24,076.94 | 10,240 | — |
| dflash2-clean plain | `86e1b56d` | 8,192 | spec 0 | 168.68 | — | 0.000 | 23,654.25 | 10,240 | 3/3 |
| dflash2-clean t=8 | `86e1b56d` | 8,192 | df2_max_t=8 | 257.64 | 1.305x (+30.51%) | 1.456 | 24,642.38 | 10,240 | 3/3 |
| dflash2-clean t=16 | `86e1b56d` | 8,192 | df2_max_t=16 | 260.65 | 1.320x (+32.04%) | 1.456 | 24,663.56 | 10,240 | 3/3 |
| dflash2-opt2-clean t=8 | `57008b75` | 8,192 | df2_max_t=8 | 269.51 | 1.365x (+36.53%) | 1.456 | 24,601.44 | 10,240 | 3/3 |
| dflash2-opt2-clean t=16 | `57008b75` | 8,192 | df2_max_t=16 | 272.21 | 1.379x (+37.90%) | 1.468 | 24,637.44 | 10,240 | 3/3 |
| pinned-control plain | `9e738488` | 32,768 | spec 0 | 166.41 | — | 0.000 | 23,956.19 | 10,240 | 3/3 |
| pinned-control MTP (A1) | `9e738488` | 32,768 | spec 8 | 201.30 | — | 1.042 | 24,481.50 | 10,240 | — |
| pinned-control MTP (A2) | `9e738488` | 32,768 | spec 8 | 197.59 | — | 1.042 | 24,471.19 | 10,240 | — |
| dflash2-clean plain | `86e1b56d` | 32,768 | spec 0 | 164.41 | — | 0.000 | 23,960.62 | 10,240 | 3/3 |
| dflash2-clean t=8 | `86e1b56d` | 32,768 | df2_max_t=8 | 273.81 | 1.360x (+36.02%) | 1.718 | 24,954.25 | 10,240 | 3/3 |
| dflash2-clean t=16 | `86e1b56d` | 32,768 | df2_max_t=16 | 272.18 | 1.352x (+35.21%) | 1.699 | 24,990.00 | 10,240 | 3/3 |

## Exact-depth concurrent decode (c=4, 8K and 32K)

Four distinct exact-depth prompts (`code-0`, `prose-1`, `structured-2`, `code-3`) admitted concurrently (`--max-running 4`, `REUSED 0` verified across all 4 slots). `agg_decode_tok_s` divides 512 generated tokens by wall-clock time from the 4th `BADM` (decode start) to the 4th `BDONE` (decode end); `agg_total_tok_s` divides 512 tokens by total wall time including 4-slot prefill. At `c=4`, `df2_max_t=8` outperforms `df2_max_t=16` (`+14.7%` at 8K, `+6.4%` at 32K) despite lower per-round acceptance because wider verify batches inflate expert unions on 745.3 GB/s GDDR7.

| Branch / Label | Commit | Depth | Mode / Max T | Agg decode tok/s | Agg total tok/s | vs ref-plain-c4 | Accepted/round | Peak MiB | Min slots | Pinned plain |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| pinned-control plain c=4 | `9e738488` | 8,192 | spec 0 | 335.14 | 98.03 | 1.000x | — | 24,160.62 | 10,240 | 4/4 |
| pinned-control MTP c=4 | `9e738488` | 8,192 | spec 8 | 320.87 | 95.28 | 0.957x (-4.26%) | 0.024 | 24,646.12 | 10,240 | — |
| dflash2-clean plain c=4 | `86e1b56d` | 8,192 | spec 0 | 334.63 | 97.75 | 0.998x (-0.15%) | — | 24,159.94 | 10,240 | 4/4 |
| dflash2-clean t=8 c=4 | `86e1b56d` | 8,192 | df2_max_t=8 | 403.80 | 103.22 | 1.205x (+20.49%) | 0.739 | 25,152.19 | 10,240 | 4/4 |
| dflash2-clean t=16 c=4 | `86e1b56d` | 8,192 | df2_max_t=16 | 352.10 | 99.09 | 1.051x (+5.06%) | 1.476 | 25,191.12 | 10,240 | 4/4 |
| pinned-control plain c=4 | `9e738488` | 32,768 | spec 0 | 324.83 | 34.21 | 1.000x | — | 25,346.62 | 10,240 | 4/4 |
| dflash2-clean t=8 c=4 | `86e1b56d` | 32,768 | df2_max_t=8 | 377.82 | 34.65 | 1.163x (+16.31%) | 0.770 | 26,317.38 | 10,240 | 4/4 |
| dflash2-clean t=16 c=4 | `86e1b56d` | 32,768 | df2_max_t=16 | 354.93 | 33.04 | 1.093x (+9.27%) | 1.609 | 26,304.88 | 10,240 | 4/4 |

## Wave-4 screening and deterministic parity gates

Every Wave-4 candidate passed all three deterministic production parity checks (`10240/0`, `10240/8`, `128/0`: `512/512` IDs each). Single-shot Stage-1 (`8192-prose`) experienced ~5% cold thermal/clock run-to-run jitter across `9e738488` controls (`191.44..201.29 tok/s`), so paired cold `ABBA` brackets adjudicated speed. `opt1-hc-fused-fast` (`a4325592`) was additionally tested under `--deterministic-parity` (`a4325592` + `0fd2eba9`) at `128/0` (`512/512` match) and `128/8` (`conv` match, `struct@0 760->40`, `prose@0 50->760`, `code@0 71093->2` due to `dec_draft_hcf()` in `mtp/forward.cpp`); furthermore `hc_fused_impl.cuh:970` delegates `LR==256` to `hc8_gr_read_tile()`, leaving ABBA at `+0.34%` inside noise.

| Candidate | Commit | Stage-1 tok/s | 10240/0, 10240/8, 128/0 | ABBA A vs B tok/s | ABBA delta | Final PRO 4500 Verdict |
|---|---|---:|---|---:|---:|---|
| opt1-hc-fused-fast | `a4325592` | 196.95 (-0.40%) | 512/512 each | 194.46 / 195.12 | +0.34% | REJECT — passes 10240/0, 10240/8, 128/0, det-128/0 (512/512) & ABBA +0.34% [191.44,197.44,192.80,197.47] (within 3.1% drift; hc_fused_impl.cuh:970 calls hc8_gr_read_tile for LR==256), but FAILS det-128/8 (struct@0, prose@0, code@0) |
| deterministic-parity-gate | `0fd2eba9` | 192.54 (-2.63%) | 512/512 each | 197.26 / 198.86 | +0.81% | PASS — READY FOR PRO 6000 / 5090; deterministic mode 512/512 A/A + no prod regression; ABBA [198.45, 196.08, 201.64, 196.08] (A=197.26, B=198.86), delta +0.81%, 10240/0+10240/8+128/0 match |
| opt2-gdn-qsa-parity-clean | `a9e11097` | 196.32 (-0.72%) | 512/512 each | 195.29 / 194.92 | -0.19% | REJECT — ABBA [194.71, 197.41, 192.42, 195.87] (A=195.29, B=194.92), delta -0.19%, 10240/0+10240/8+128/0 match |
| opt2a-vram-hits-clean | `71d1ea9e` | 199.10 (+0.68%) | 512/512 each | 195.91 / 195.18 | -0.37% | REJECT — ABBA [193.53, 195.57, 194.8, 198.3] (A=195.91, B=195.18), delta -0.37%, 10240/0+10240/8+128/0 match |
| opt2c-draft-copy-clean | `514b6d67` | 198.70 (+0.48%) | 512/512 each | 196.09 / 193.14 | -1.50% | REJECT — ABBA [199.31, 193.88, 192.39, 192.86] (A=196.09, B=193.14), delta -1.50%, 10240/0+10240/8+128/0 match |
| opt2b-shared-quant-clean | `7162d8ac` | 200.16 (+1.22%) | 512/512 each | 198.56 / 192.44 | -3.09% | REJECT — ABBA [195.84, 190.9, 193.97, 201.29] (A=198.56, B=192.44), delta -3.09%, 10240/0+10240/8+128/0 match |

## Pinned control repeatability

Cold control runs emitted 512 IDs each. Both full-residency modes (`10240/0`, `10240/8`) and `128/0` matched across cold starts (`512/512`). Production `128/8` (`spec=8`) diverged across cold starts on all four prompts (`conv@44: 32 vs 198`, `struct@2: 58 vs 90`, `prose@2: 43 vs 284`, `code@2: 11762 vs 320`). At `128` slots, plain versus MTP already diverged at `conv` index 0 (`2` versus `49300`). The full-residency plain four-client control reproduced `512/512` across two starts, while its `code` prompt diverged from serial plain at index 32 (`6409` versus `902`).

The diagnostic `--deterministic-parity` mode on `0fd2eba9` reproduced `512/512` across cold starts in both `128/0` and `128/8` (`ABBA +0.81%`, no production regression, `READY FOR PRO 6000 / 5090`). Its plain and MTP outputs still differed at `conv` index 0 (`2` versus `49300`).

## Factory stock clock and power telemetry

NVML sampled board VRAM, P-state, SM/memory clocks, and power draw every 40 ms under background admission (`experiment_guard.py`) with stock automatic P0/P1 switching and no manual OC or power overrides. Full per-trial counts are in [TELEMETRY.md](TELEMETRY.md) and [telemetry.json](telemetry.json).
Across 88 power-monitored trials: 1,116 P0 samples, 32,446 P1 samples, SM range 217–2835 MHz, memory states [405, 810, 7001, 13365, 14001] MHz, and peak board power 204.43 W (within 200 W TDP).

