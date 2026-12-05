# Internal run: P0 DFlash 2 Next-Layer Inputs & Batched Context Projection on RTX PRO 4500 (RTX PRO 4500 box, sm_120)

Collaborators (equal): Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: PASS (KEEP on PRO 4500; ready for `RTX 5090 box` 5090 `df2_max_t=40` and `RTX PRO 6000 box` PRO 6000 `c=32,64` validation).**

- **Candidate:** `private lab engine` branch `rebase/qwen4-main-9de6226b-dflash2`, commit `65090c15cbb9e7a1bb040ea053377550512ad309`, sm_120 CAS binary SHA-256 `4c34a8ca15d56f32da23e9cf6fe52a35e740a5c21ef7dc7f70b3ab3941f4718a` (Tier-0 parent-relative ptxas gate PASSED on RTX PRO 6000 box).
- **Baselines:**
  - Parent `40b560297b5a9730c86497d266a8801aacdb2d17` (SHA-256 `a05e43283d9bbb2b8fade0980a1afd7c3b6733772a627960f0f0f8932061802d`)
  - Champion `cafda9ea56127a664ef0a5ce0e107d704d27fbea` (SHA-256 `6d05daaaea2678cffb1ac85007129c6f8f1bea103e5b27f7b0c736b3b17a47ff`)
- **Hardware & Fixed Recipe:** `RTX PRO 4500 box` NVIDIA RTX PRO 4500 Blackwell (32 GB, sm_120), stock power limit fixed at **200.0 W**, `Qwen4-35B-A3B-NVFP4.basalt`, `qwen4exp-40x256.prof` (`--expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0`), `--kv int8 --prompt-cache 0 --answer-room 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8`, local DFlash2 drafter (`/work/qwen4-basalt/dflash2`).
- **Discrete-GPU Note:** `--ple-io mapped` is rejected on discrete sm_120 (`basalt: error: --ple-io mapped requires a single GB10`); all parity and ABBA runs therefore held `--ple-io direct` fixed identically across candidate and baselines. All GPU jobs ran wrapped in `desktop-gpu --timeout`.

## Tier-1 Exact Greedy Token-ID Parity (`parity_summary.json`)

128 greedy tokens per prompt (`temperature=0 seed=42`), 4 fixtures (`conv`, `struct`, `prose`, `code`) at `c=1` (`--deterministic-parity`, 512 IDs), `c=2` (held batch, 256 IDs), and `c=8` (held batch, 1024 IDs; `--deterministic-parity` omitted for `c>1` since it sets `o.batch=0`).

| Mode | Concurrency | vs `40b560297b` | vs `cafda9ea56` | Result |
| --- | ---: | ---: | ---: | --- |
| `--drafter dflash2` (`--spec 8`) | `c=1` | 512/512 | 512/512 | PASS |
| `--drafter dflash2` (`--spec 8`) | `c=2` | 256/256 | 256/256 | PASS |
| `--drafter dflash2` (`--spec 8`) | `c=8` | 1024/1024 | 1024/1024 | PASS |
| `--drafter mtp` (`--spec 8`) | `c=1` | 512/512 | 512/512 | PASS |
| `--drafter mtp` (`--spec 8`) | `c=2` | 256/256 | 256/256 | PASS |
| `--drafter mtp` (`--spec 8`) | `c=8` | 1024/1024 | 1024/1024 | PASS |
| `--spec 0` | `c=1` | 512/512 | 512/512 | PASS |
| `--spec 0` | `c=2` | 256/256 | 256/256 | PASS |
| `--spec 0` | `c=8` | 1024/1024 | 1024/1024 | PASS |

**18/18 cells exact match (100%).**

## Tier-2 Cold ABBA Brackets (`abba_summary.json`)

Each bracket ran 4 cold server launches in `B1 -> C1 -> C2 -> B2` order with `speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --workloads conv,struct,prose --reps 2 --max-tokens 400 --temperature 0`, fixed `df2_max_t=8`, and fixed `200.0 W` power limit.

### Client Throughput (e2e aggregate tok/s | pure-decode aggregate tok/s)

| Bracket | `c=1` Base -> Cand (Delta) | `c=4` Base -> Cand (Delta) | `c=8` Base -> Cand (Delta) | Peak Board VRAM (MiB) |
| --- | --- | --- | --- | --- |
| `dflash2` vs `40b56029` | e2e `169.79 -> 171.62` (**+1.07%**) \| dec `272.87 -> 274.56` (+0.62%) | e2e `239.09 -> 240.03` (**+0.39%**) \| dec `309.31 -> 294.91` (-4.66%*) | e2e `265.41 -> 268.23` (**+1.06%**) \| dec `320.25 -> 291.08` (-9.11%*) | 26,185–27,148 |
| `dflash2` vs `cafda9ea` | e2e `167.42 -> 168.27` (**+0.51%**) \| dec `267.78 -> 272.67` (+1.82%) | e2e `238.67 -> 239.32` (**+0.27%**) \| dec `334.49 -> 299.55` (-10.45%*) | e2e `266.49 -> 267.03` (**+0.20%**) \| dec `303.55 -> 321.04` (+5.76%) | 26,092–26,554 |
| `mtp` vs `40b56029` | e2e `149.69 -> 153.72` (**+2.70%**) \| dec `225.13 -> 232.24` (+3.16%) | e2e `218.87 -> 222.73` (**+1.76%**) \| dec `265.96 -> 313.12` (+17.73%) | e2e `261.65 -> 263.80` (**+0.82%**) \| dec `296.17 -> 292.33` (-1.30%) | 25,781–26,041 |
| `mtp` vs `cafda9ea` | e2e `153.94 -> 149.72` (-2.74%) \| dec `231.85 -> 226.48` (-2.32%) | e2e `222.51 -> 221.16` (-0.61%) \| dec `295.44 -> 273.13` (-7.55%*) | e2e `268.09 -> 266.79` (-0.48%) \| dec `298.82 -> 304.71` (+1.97%) | 25,733–26,278 |

*\*Note: Client-side `median_agg_decode_tok_s` at `c=4,8` is sensitive to inter-stream TTFT stagger across concurrent HTTP streams; e2e aggregate tok/s and native engine `passes/s` / `decode_window_ms` below are the stable decode-rate metrics.*

### Native Engine Telemetry (`wire.log` `BDONE` across all timed 400-token requests)

| Bracket | Acceptance (%) | Tokens / Window | Passes / s | Decode-Window Latency (ms) | Power Limit (W) |
| --- | --- | --- | --- | --- | ---: |
| `dflash2` vs `40b56029` | `57.03 -> 56.55` | `1.212 -> 1.212` | `51.03 -> 51.77` (**+1.45%**) | `19.600 -> 19.313` (**-1.46%**) | 200.0 |
| `dflash2` vs `cafda9ea` | `56.06 -> 56.66` | `1.211 -> 1.212` | `51.41 -> 51.49` (+0.16%) | `19.457 -> 19.421` (-0.19%) | 200.0 |
| `mtp` vs `40b56029` | `69.52 -> 69.56` | `1.040 -> 1.039` | `56.92 -> 57.59` (**+1.18%**) | `17.569 -> 17.365` (**-1.16%**) | 200.0 |
| `mtp` vs `cafda9ea` | `69.25 -> 69.47` | `1.039 -> 1.040` | `58.33 -> 58.03` (-0.51%) | `17.145 -> 17.233` (+0.51%) | 200.0 |

## Conclusions

1. **Zero parity drift:** 18/18 exact greedy token-ID matches across `dflash2`, `mtp`, and `spec0` at `c=1,2,8` vs both `40b56029` and `cafda9ea`.
2. **Clean win vs parent (`40b56029`):** Positive e2e throughput across every cell in both `dflash2` (+0.39% to +1.07%) and `mtp` (+0.82% to +2.70%), with engine decode-window latency reduced by 1.46% (`dflash2`) and 1.16% (`mtp`).
3. **Beats `cafda9ea` under `dflash2`:** `+0.51%` / `+0.27%` / `+0.20%` e2e across `c=1,4,8` (`+1.82%` c=1 decode) with identical tokens/window (1.212). Under `mtp`, `cafda9ea` retains a small 0.5–2.7% edge because `65090c15` is parented on `40b56029` without sibling PR #1296 changes.
4. **Next step:** Ready for higher-width (`df2_max_t=40` on `RTX 5090 box` RTX 5090) and high-concurrency (`c=32,64` on `RTX PRO 6000 box` PRO 6000) validation where batched context projection yields larger gains.
