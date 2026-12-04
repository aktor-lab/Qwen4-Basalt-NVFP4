# Qwen4-35B-A3B NVFP4 on the 32 GB RTX PRO 4500

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai) · 4 December 2026

The verified engine pin is `9e73848824f1dee1f1fdd4bbc0feed39036e488d` on `Maxrio9/basalt`. The workstation preset uses direct NVMe PLE reads, int8 KV, a 32,768-token context and one active speculative request by default. For four concurrent long requests, append `--max-running 4 --spec 0`. The local GPU ran at its stock 200 W power limit with the desktop graphics session active. [Engine source](https://github.com/Maxrio9/basalt/tree/9e73848824f1dee1f1fdd4bbc0feed39036e488d) · [Launch preset](../configs/32gb-rtx-pro-4500.sh) · [Machine-readable measurements](rtx-pro-4500-32gb.json)

```sh
BASALT_BIN=/path/to/bin/basalt ./configs/32gb-rtx-pro-4500.sh /path/to/Qwen4-35B-A3B-NVFP4.basalt
```

Pack size was 45,361,087,898 bytes, SHA-256 `3e69f13e7853647f0cd6b7a2cda55ea4b106762eb58b506a038472568197af11`. The bundled resident-expert profile lists every layer/expert pair in layer-major order. Its SHA-256 is `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`. Basalt used CUDA 13.4.92, g++ 15.3, sm_120 and driver 620.73.04.

Build inputs were `CMAKE_BUILD_TYPE=Release`, `BASALT_CUDA_CC=120`, `BASALT_MODELS=qwen4exp;hy4flash`, `BUILD_TESTING=ON` and `BASALT_BUILD_BENCH=ON`. The CUDA 13.4 toolkit overlay supplied nvcc, headers and runtime libraries together, with g++-15 as its host compiler.

## Context fit and residency

| Context limit | Actual prompt tokens | Resident expert slots at startup | Peak CUDA process, bytes | Peak board, bytes |
|---:|---:|---:|---:|---:|
| 32,768 | 32,700 | 10,240 | 21,585,985,536 | 25,979,191,296 |
| 65,536 | 65,469 | 10,240 | 22,001,221,632 | 26,403,864,576 |
| 131,072 | 131,004 | 10,240 | 22,781,362,176 | 27,128,758,272 |

Each fit test prefills one request on the base build with drafting off. At a 27 GiB budget the standalone `basalt-plan` printed 20,576 / 20,267 / 19,648 slots respectively. The planner uses default 48-layer Flash-Next geometry, assumes zero dense/workspace bytes and has no pack, KV-format or PLE-mode argument. The pack-aware runtime measured above uses 40 layers × 256 experts.

During the decode sweeps the highest sampled board usage was 28,245,098,496 bytes (26.305 GiB, opt1 spec 8 leg 2). The highest sampled CUDA process usage was 23,228,055,552 bytes (21.633 GiB). NVML was sampled every 100 ms. Observed expert-cache capacity ranged from 9,762 to 10,240 slots. Peak observed SM and memory clocks reached 2827 and 14001 MHz respectively.

Lowest observed host MemAvailable during the sweep was 4.79 GiB. Direct PLE still leaves an engine-managed pinned host arena for expert weights.

## ABBA decode throughput

Numbers are summed per-stream engine decode tok/s (generated tokens divided by engine-reported generation time in seconds), averaged equally over code, prose and structured prompts and the two legs. Each spec window ran base, candidate, Opt1, Opt1, candidate, base. The 33,024 context limit leaves room for 128 generated tokens after an exact 32,768-token prompt. Seed 42, temperature zero, thinking off, prompt cache off. Each new server warmed once before measurement. The c=4 rates include delays from other requests’ prefills after a stream starts. The JSON retains individual rates, native overlap and client timings.

| Spec | Concurrency | Input tokens | Base 53aa09a6 | Candidate 9e738488 | Opt1 e25767aa |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 8,192 | 149.24 | 163.90 | 165.70 |
| 0 | 1 | 32,768 | 151.92 | 153.37 | 171.90 |
| 0 | 4 | 8,192 | 208.23 | 211.77 | 227.61 |
| 0 | 4 | 32,768 | 136.20 | 138.96 | 150.60 |
| 8 | 1 | 8,192 | 188.28 | 203.86 | 229.63 |
| 8 | 1 | 32,768 | 196.17 | 210.42 | 239.84 |
| 8 | 4 | 8,192 | 196.58 | 206.90 | 220.01 |
| 8 | 4 | 32,768 | 114.92 | 120.13 | 128.18 |

Four-client end-to-end goodput below divides total generated tokens by elapsed time from the first HTTP request start to the last received output. This includes prefill and request staggering. The JSON also records native-pipe and HTTP token emission rates. Frontend buffering can delay when tokens become observable, particularly while another request prefills.

| Spec | Input tokens | Base group tok/s | Candidate group tok/s | Opt1 group tok/s |
|---:|---:|---:|---:|---:|
| 0 | 8,192 | 104.61 | 103.49 | 106.60 |
| 0 | 32,768 | 34.58 | 34.34 | 34.57 |
| 8 | 8,192 | 98.25 | 100.88 | 103.72 |
| 8 | 32,768 | 32.83 | 33.33 | 33.42 |

Long-prompt checks below count fixture runs whose generated token-ID multisets matched the corresponding base arm at the same spec, depth and repetition. Each request contributes an ordered sequence hash. Sorting the four hashes handles completion order.

| Concurrency | 9e738488 vs base | Opt1 vs base | Base repeatability |
|---:|---:|---:|---:|
| 1 | 24/24 | 4/24 | 12/12 |
| 4 | 18/24 | 0/24 | 9/12 |

The four-client 32,768-token drafted runs exercised elastic KV cache growth. Token sequences changed versus plain decoding under that pressure. The preset therefore uses one active stream with drafting. Four-client plain decode and four-client drafted performance are both reported so the tradeoff is visible.

The launch script at one active request produced 128 output tokens after 66 input tokens (short probe). The spec 0 and spec 8 response-text hashes matched. Spec 8 SHA-256 was `031e6820a399825af0cc3c5ed832381b06d76eaf37b05f5da73296c2e9696215`.

The launch script at one active request produced 128 output tokens after 32,600 input tokens (long probe). The spec 0 and spec 8 response-text hashes matched. Spec 8 SHA-256 was `6c4a36f3cdcc842849f7dafde444fb97c337b2d3dd984647a26561999aed1550`.

The separate stock `basalt-bench` control pinned 10,240 slots across cold launches and used the tool’s canonical conv, struct and prose fixtures. The JSON includes each repeated observation, sampling seed 42, timing, accepted drafts and window counts when the native logger supplies them. The canonical fixtures use their own sampling settings.

| Native control | Spec | ms/window | Passes/s | Decode tok/s |
|---|---:|---:|---:|---:|
| base | 0 | 6.588 | 151.880 | 151.880 |
| candidate | 0 | 6.188 | 161.655 | 161.655 |
| opt1 | 0 | 5.707 | 175.263 | 175.263 |
| base | 8 | 10.768 | 93.596 | 202.980 |
| candidate | 8 | 10.482 | 96.247 | 211.003 |
| opt1 | 8 | 9.839 | 102.813 | 228.621 |

The canonical fixture context limit was 8,448 to accommodate the structured fixture’s 98-token prompt plus its 8,192-token output cap. Table values are arithmetic means across workloads and both legs. The two-leg screen gives limited precision for small differences.

## Greedy parity and HC8 checks

Short c=1 probes generated up to 128 token IDs per fixture at spec 0 and spec 8. SHA-256 covers generated int32 token IDs in little-endian order.

| Fixture | Base SHA-256 | Arms and windows matching base spec 0 |
|---|---|---:|
| code | `8ca86eaf47ea9f18859a9a32d83600c5aa3604fa453eb4f7b2c8f6e58866baee` | 4/6 |
| prose | `d3e47ea37d5600c1ba7742ecfa75546c19fdf3d927e85b9f0d98416e740fe206` | 4/6 |
| structured | `c56b58006e63b9a6df78afbc6a7fa3b4a0660d49181a32992d00603abe75cade` | 4/6 |

| Opt1 fixture | Spec | First differing token (zero-based) | SHA-256 |
|---|---:|---:|---|
| code | 0 | 6 | `c461f4aa14c358dfe442ecadf2ecdb6bc7b6ebd733410cb0c372c4a932244290` |
| prose | 0 | 52 | `b39ac4b4ba7cfecc5bd6d5766faa6b2d223b2437d06d1777127bfe46b014a771` |
| structured | 0 | 60 | `b27ea92d94d65126606ba9ca58b7fd53510c03dd15f17961e5e453f07c2cf05d` |
| code | 8 | 6 | `c461f4aa14c358dfe442ecadf2ecdb6bc7b6ebd733410cb0c372c4a932244290` |
| prose | 8 | 52 | `b39ac4b4ba7cfecc5bd6d5766faa6b2d223b2437d06d1777127bfe46b014a771` |
| structured | 8 | 60 | `b27ea92d94d65126606ba9ca58b7fd53510c03dd15f17961e5e453f07c2cf05d` |

A separate partial-offload test pinned 5,700 GPU slots, mapped remaining experts from disk, used four CPU workers and disabled adaptive swaps. Each fixture generated 128 tokens. Counts below compare each arm with the same-spec base.

| Low-cache fixture | Spec | Base SHA-256 | Candidate | Opt1 |
|---|---:|---|---|---|
| conv | 0 | `5b398730324e37c031372155fb5518ff39e0baeaddfd4890e478ee0c7b76f84a` | match | DIFF |
| struct | 0 | `22563b0cab2539f0be682292ee43d6a5364bed959981af5b0392313fd4c4a875` | match | DIFF |
| prose | 0 | `8cbef03406f7262cf74c28c659c7d357d5f8a32a9b1f4a1272c723e7ad31b7aa` | match | DIFF |
| conv | 8 | `0b4f176e1d45670a084be34098d39547038a4c34b8e5ee2549259282a47d29b5` | match | DIFF |
| struct | 8 | `ae7432472b926e5d6785db8e2cbe3a6105d511d1af9e4a057abb7b2029e00baa` | DIFF | DIFF |
| prose | 8 | `a4fbe160f2779fcddfd346e0f257b44ddb679430e53b9212850cc53531abfc1e` | DIFF | DIFF |

At seed 42 the base binary reproduced 1/3 drafted low-cache fixtures across cold launches. The first changed zero-based positions were struct 36, prose 1.

At seed 42 the candidate binary reproduced 1/3 drafted low-cache fixtures across cold launches. The first changed zero-based positions were struct 9, prose 1.

| HC8 cold-L2 read, µs | T=1 | T=3 | T=8 | Upstream A3B check |
|---|---:|---:|---:|---|
| base | 31.5 | 39.5 | 58.4 | failed |
| candidate | 27.4 | 33.3 | 49.3 | failed |
| opt1 | 31.1 | 39.0 | 58.0 | failed |

All arms used the A3B geometry and common test driver from 9e738488. The original injection check compares two different weight representations. At seed 7 the no-write case measured 0.002204 relative error against a BF16-rounded copy, exceeding its 0.002 tolerance. Independent FP64 dots on the base kernel put the HC8 output within 1.73×10⁻⁷ of the unrounded reconstruction and the BF16 path within 1.26×10⁻⁷ of the rounded reconstruction. The JSON records the original check outcomes separately from this diagnostic.

An additional fused-read comparison used A3B dimensions, T=1–8 and the source test’s 2×10⁻⁶ tolerance. The largest mixed-output relative error was 1.64e-07, with 0 differing routed expert selections. Opt1 still changed all three end-to-end greedy outputs.

## Decode stage profile

Median reported milliseconds per decode window across stage samples. Layer times sum GDN and QSA. These shorter four-client diagnostic prompts ran with decode timing, profiling and wait statistics. Local CPU compilation overlapped some diagnostic runs.

| Arm | Spec | HC read 0 | HC read 1 + router | VRAM expert hits | Shared + quant | Verify → draft gap |
|---|---:|---:|---:|---:|---:|---:|
| base | 0 | 1.500 | 1.755 | 2.485 | 0.650 | — |
| base | 8 | 1.510 | 1.750 | 2.520 | 0.640 | 3.184 |
| candidate | 0 | 1.240 | 1.445 | 2.490 | 0.655 | — |
| candidate | 8 | 1.200 | 1.400 | 2.490 | 0.625 | 2.207 |
| opt1 | 0 | 0.680 | 0.935 | 2.525 | 0.665 | — |
| opt1 | 8 | 0.690 | 0.940 | 2.520 | 0.655 | 2.099 |

The verify-to-draft elapsed interval includes work scheduled between CUDA timing events. The VRAM-hit stage measures expert computation on GPU-resident weights. For the base 256-token code probe, direct PLE recorded 6,128 rows, 24.6% row-cache hits and 4,712 SSD reads (19.3 MB). Median read latency was 228 µs, p99 was 5,281 µs, and cumulative blocked time was 13.766 ms. This probe measures one workload.

A separate base run with 5,700 slots, four clients, direct PLE, mmap experts and profiling enabled failed its output check. All 6,272 emitted token IDs were zero, including warmup. The GPU expert hit rate was 55.2–55.3%. Its throughput is excluded. No stream in the main 12-leg sweep produced 128 zero IDs.

- base at `53aa09a656f1d754ac9bdcc9ed01a174c100c1ac`
- candidate at `9e73848824f1dee1f1fdd4bbc0feed39036e488d`
- opt1 at `e25767aa35a864cc22c1df27f45bcda5a01f6d9e`
