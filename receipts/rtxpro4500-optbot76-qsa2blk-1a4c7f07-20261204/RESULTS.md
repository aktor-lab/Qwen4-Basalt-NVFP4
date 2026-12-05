# RTX PRO 4500 32 GB (`RTX PRO 4500 box`, `sm_120`): optbot76 QSA int8 two-block prompt attention + split-slot fix (`1a4c7f07`) vs `6fea4593`

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **RTX PRO 4500 verdict: KEEP. Parity is 100%, long prefill is +3.1–3.3% (engine pp), decode is neutral, and nothing regressed. It is not a `>=+5%` breakthrough.**
> - **Tier-1 exact greedy parity (`--deterministic-parity`)**: **PASS**. Baseline A/A is clean. The candidate matches **1152/1152** token IDs in `--spec 0` and **1152/1152** in `--spec 8 --drafter dflash2 --dflash2 <NVFP4 dir>`. Each run includes **two calibrated 32768-token prompts** on the long int8 QSA prompt-attention path. Consecutive position-0 `zero_slot` reuse passes 4/4 per mode, and DFlash2 matches the `spec0` oracle 9/9.
> - **Cold ABBA long prefill (`c=1`, `--max-tokens 1`)**: engine prompt processing is **+3.13% at 32K** (`9873 -> 10182` tok/s) and **+3.34% at 131K** (`9273 -> 9582` tok/s). Streaming TTFT is **-2.94%** at 32K (`3.332 -> 3.234 s`) and **-3.97%** at 131K (`14.215 -> 13.651 s`). At 131K both candidate legs beat both baseline legs. At 32K, C2 ties B1. **131072 fits** in 32 GB, with a board peak of 26.4–26.8 GiB including about 3.6 GiB of desktop compositor and browser use.
> - **Cold ABBA decode sanity (8K, `c=1,4,8`, DFlash2 `df2_max_t=8`)**: the raw means are +4.45% / +2.58% / +3.25% E2E. This comes from a slow first baseline leg (B1 c=1 decode 254 tok/s vs 292 tok/s on B2). Comparing B2 with the mean of C1 and C2 gives **-0.3% / +0.9% / +1.4%** E2E, which is **neutral**. Decode does not use the QSA prompt-attention path.
> - **Split-slot regression**: **N/A** on a single-GPU RTX PRO 4500.

Queue item: Item #88 (`RTX PRO 4500 box`, worker `rtxpro4500-pro4500-optbot76-qsa2blk`, `lease_epoch=8`, card `queue/basalt-sm120/001-optbot76-qsa-int8-2blk-sm120.json`).

## Binaries and fixed setup

| Role | Repo / branch / commit | Binary SHA-256 (verified on `RTX PRO 4500 box`) |
|---|---|---|
| Candidate (`C`) | `Maxrio9/basalt-lab` `rebase/qwen4-main-9de6226b-wave8-qsa2blk` `1a4c7f073aabe5f684a9faf156c2b479f0999675` | `0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be` |
| Baseline (`B`) | `6fea45931921c69e71ea48935dcafc3044f28420` (Item #72 PRO 4500 parity PASS) | `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05` |

- **Binaries**: no build. Both were copied from CAS `rtxpro6000:/scratch/cas/<sha>/basalt` directly to `RTX PRO 4500 box` over SSH, and their SHA-256 was checked there (`SHA256SUMS.txt`). `tier0.json` comes from the same CAS entry: QSA dynamic shared memory goes from 76,304 B to 42,512 B per block, with no new spills or stack.
- **Hardware**: `RTX PRO 4500 box`, NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120`). The power limit was **200.0 W** (stock) on every arm, read from `board.csv`. This is a live desktop: the compositor, browser and IDE hold about 3.6 GiB and some GPU time, the same as in Items #72 and #79. Each GPU job ran under `desktop-gpu --timeout`.
- **Model, drafter and profile**: `./qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt`, NVFP4 DFlash2 drafter `./qwen4-basalt/dflash2`, expert profile `qwen4exp-40x256.prof`.
- **Fixed flags on all arms**: `--kv int8 --prompt-cache 0 --answer-room 0 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8,df2_solo_policy=0`.
- **Expert placement**: every leg logs `expert cache 10240 slots, 16.88 GiB of VRAM` and `adaptive swaps off` (`speed/prompt_chunking.txt`).

## 1. Tier-1 exact greedy parity (`--deterministic-parity --max-running 1 --max-context 34816`)

The sequence runs on one reused solo slot with 128 greedy tokens per request (`temperature=0 seed=42`, EOS disabled): `["conv", "struct", "32k", "prose", "code", "conv", "32k", "prose", "struct"]`. That is 9 × 128 = 1152 tokens per session.
- `32k` is `fixtures/32k.ids`, exactly **32768** chat-templated prompt tokens. It is the same calibrated fixture used for Item #77 on the RTX 5090.
- `conv`, `struct` and `prose` are `basalt-src/data/bench/*.ids`. `code` is `cache/code.ids`, the same short fixtures as Items #72 and #79.
- Engine prompt chunking was `auto: 34816 tokens` in all 6 sessions.
- For each mode, the run order was baseline `ref-a`, then baseline `ref-b` (A/A), then the candidate.

| Mode | Baseline A/A | Candidate vs `6fea4593` | `zero_slot` self-check (positions 5–8) | vs `spec0` oracle | Verdict |
|---|---|---:|---|---|---|
| `--spec 0` | PASS (1152/1152) | **1152 / 1152** | PASS (4/4, including the 32K repeat) | PASS (9/9) | **PASS** |
| `--spec 8 --drafter dflash2 --dflash2 <dir>` | PASS (1152/1152) | **1152 / 1152** | PASS (4/4, including the 32K repeat) | PASS (9/9) | **PASS** |

Each 32K request (prefill plus 128 tokens) took 3.65–4.54 s on the baseline and 3.57–4.07 s on the candidate.

## 2. Cold ABBA long prefill (`B1/C1/C2/B2`, `c=1`, `--max-tokens 1`)

These legs used `speed_receipt.py --calibrate-prompts --contexts 32768,131072 --concurrency 1 --max-tokens 1 --reps 3 --workloads code,prose,structured --nonce-seed abba-v1`.
- Server settings: `--max-context 135168 --max-running 1 --spec 8 --drafter dflash2 --dflash2 <dir>`, with a fresh server for each leg.
- Prompt chunking was `auto: 65536 tokens, a 384-slot ring` on all four legs. The prompt path borrowed 6,883 slots (11.34 GiB), and 131K prompts were read in 2 chunks.
- Actual prompt tokens (median code/prose/structured): 32772–32831 and 131058–131101, with the same fixture order on every leg.
- Peak board VRAM was 26,445 / 26,801 / 26,605 / 26,472 MiB, including about 3.6 GiB of desktop use. The power limit was 200.0 W.

| Context | Metric | B1 | C1 | C2 | B2 | Baseline (mean B) | Candidate (mean C) | Delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32768 | Engine pp tok/s (server log) | 10005.5 | 10345.5 | 10019.0 | 9740.0 | 9872.8 | 10182.3 | **+3.13%** |
| 32768 | Streaming TTFT (s) | 3.288 | 3.181 | 3.287 | 3.375 | 3.332 | 3.234 | **-2.94%** |
| 32768 | Wall-clock prompt_tokens / TTFT | 9979.8 | 10317.3 | 9984.4 | 9724.3 | 9852.1 | 10150.9 | **+3.03%** |
| 131072 | Engine pp tok/s (server log) | 9311.0 | 9675.0 | 9489.0 | 9234.5 | 9272.8 | 9582.0 | **+3.34%** |
| 131072 | Streaming TTFT (s) | 14.187 | 13.594 | 13.708 | 14.244 | 14.215 | 13.651 | **-3.97%** |
| 131072 | Wall-clock prompt_tokens / TTFT | 9241.7 | 9643.0 | 9565.5 | 9203.5 | 9222.6 | 9604.3 | **+4.14%** |

Engine pp values are medians of the `done pp=…` server lines within ±3% of each target, 12 requests per leg per context. At 131K both candidate legs are faster than both baseline legs, so the ranges do not overlap. At 32K, C2 (10019) is level with B1 (10006), so the 32K gain is less certain.

## 3. Cold ABBA decode sanity (`B1/C1/C2/B2`, 8K, `c=1,4,8`)

These legs used `speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --workloads conv,structured,prose --max-tokens 400 --reps 3 --temperature 0 --nonce-seed abba-v1`.
- Speculation: `--spec 8 --drafter dflash2 --dflash2 <dir>` with `df2_max_t=8,a3b_down_stream_min=65,df2_solo_policy=0`.
- Server settings: `--max-context 16384 --max-running 8`, so `c=4` and `c=8` used real batched slots. Prompt chunking was `auto: 16384 tokens`.
- Actual prompt tokens were 8235 / 8206 / 8239.

| Concurrency | Metric (mean of 3 workloads) | B1 | C1 | C2 | B2 | Baseline | Candidate | Delta | B2 vs mean C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | Decode (stream) tok/s | 254.0 | 288.4 | 284.1 | 292.0 | 272.97 | 286.23 | +4.86% | -1.96% |
| `c=1` | Aggregate E2E tok/s | 162.3 | 179.3 | 176.6 | 178.4 | 170.36 | 177.95 | +4.45% | -0.28% |
| `c=1` | TTFT (s) | 0.892 | 0.852 | 0.865 | 0.881 | 0.887 | 0.859 | -3.16% | -2.6% |
| `c=4` | Aggregate E2E tok/s | 234.8 | 244.8 | 245.0 | 242.7 | 238.73 | 244.90 | +2.58% | +0.90% |
| `c=4` | Stream tok/s (per request) | 118.4 | 129.0 | 126.8 | 129.1 | 123.74 | 127.89 | +3.35% | -0.9% |
| `c=8` | Aggregate E2E tok/s | 260.1 | 274.3 | 272.8 | 269.8 | 264.97 | 273.59 | +3.25% | +1.40% |
| `c=8` | Stream tok/s (per request) | 77.9 | 80.8 | 80.5 | 80.3 | 79.11 | 80.62 | +1.92% | +0.4% |
| All | Acceptance / `dl` (all `done` rows) | 63.1% / 1.445 | 66.0% / 1.406 | 66.4% / 1.447 | 66.7% / 1.453 | | | flat | |
| All | Peak VRAM (`board.csv`) / power limit | 26,433 MiB | 26,999 MiB | 26,516 MiB | 27,188 MiB | 200.0 W | 200.0 W | 0 | |

- **Passes/s and decode-window latency at `c=1`** (stream decode ÷ mean `dl`): baseline 188.4 passes/s at 5.308 ms per window, candidate 200.7 passes/s at 4.982 ms. Excluding B1, B2 gives about 201 passes/s at 4.98 ms, the same as the candidate.
- **B1 is the outlier.** Its prose c=1 decode was 234 tok/s, against 286–309 tok/s on the other legs. B1 was the first decode server after the prefill block, on a shared desktop GPU. The candidate does not change the decode kernels (the QSA two-block change only affects prompt attention), and B2 matches or beats the candidate at c=1. **Decode is neutral.** The raw +4.5% c=1 figure is not a candidate effect.
- Client `median_agg_decode_tok_s` at c=4/8 is distorted by TTFT stagger, as noted in Items #57, #69 and #72. Aggregate E2E is the reliable throughput metric.

## 4. Split-slot regression

**N/A on a single-GPU RTX PRO 4500.** `RTX PRO 4500 box` has one GPU, so `--gpu-mode split` with two or more active slots cannot run here. `--deterministic-parity` does not cover that path. This arm stays open for an authorized multi-GPU non-Vault host.

## Breakthrough assessment

There is **no `>=+5%` parity-clean breakthrough on the RTX PRO 4500**. The int8 QSA two-block prompt-attention change gives a consistent long-context prefill gain: engine pp is +3.1% at 32K and +3.3% at 131K, and TTFT is 2.9–4.0% lower. That is about twice the RTX 5090 gain (+1.75–1.78%, Item #77). The likely reason is that the power-limited 200 W PRO 4500 has fewer SMs, so the higher QSA occupancy from cutting dynamic shared memory by 44% per block makes up a larger share of prefill time. Decode is unchanged. Greedy output is bit-identical to `6fea4593` in every tested mode, including the 32K long int8 QSA path. The card stays queued for `RTX PRO 6000 box` (PRO 6000).

## Files

- `parity/summary.json`, `parity/{ref-a,ref-b,cand}-{spec0,dflash2_ext}/{cmd.json,rows.json,engine.log,wire.log}`: Tier-1 parity results with token IDs.
- `fixtures/32k.ids`: the calibrated 32768-token parity prompt.
- `speed/summary-b73802.json`: ABBA aggregates. `speed/summary_raw.json` holds the per-leg cells, engine pp, VRAM and power.
- `speed/{pf,dec}-{B1,C1,C2,B2}/`: `command.txt`, `receipt.json`, `sanity.json`, `harness.log`, `server.log`, `wire.log` (native DONE/BDONE), `board.csv`, `engine_excerpt.log` and `vram_end.txt` for each leg.
- `speed/prompt_chunking.txt`: the prompt-chunk, borrowed-slot, expert-cache and adaptive-swap lines for every leg.
- `harness/`: `tier1_parity.py`, `run_leg.sh`, `run_all.sh`, `summarize.py`, `aggregate.py`, `launch_capture.py` and `speed_receipt.py`. `logs/` holds the parity and ABBA driver logs.
- `SHA256SUMS.txt` and `tier0.json`.
