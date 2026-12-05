# RTX 5090 32 GB (`RTX 5090 box`, `sm_120`): optbot76 QSA int8 two-block prompt attention + split-slot fix (`1a4c7f07`) vs `6fea4593`

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **RTX 5090 32 GB verdict: KEEP. Parity is 100%, long prefill is +1.7–1.8%, decode is neutral, and nothing regressed. It is not a `>=+5%` breakthrough.**
> - **Tier-1 exact greedy parity (`--deterministic-parity`)**: **PASS**. Baseline A/A is clean. The candidate matches **1152/1152** token IDs in `--spec 0` and **1152/1152** in `--spec 8 --dflash2 <NVFP4 dir>`. Each run includes **two calibrated 32768-token prompts**, which take the long int8 QSA prompt-attention path. `zero_slot` reuse also passes 4/4 per mode, and DFlash2 matches the `spec0` oracle.
> - **Cold ABBA long prefill (`c=1`, `--max-tokens 1`)**: engine prompt processing is **+1.78% at 32K** (`18066 -> 18388` tok/s) and **+1.75% at 131K** (`17481 -> 17787` tok/s). Streaming TTFT is **-1.70%** at 32K (`1.823 -> 1.792 s`) and **-1.73%** at 131K (`7.511 -> 7.381 s`). Both candidate legs are faster than both baseline legs (no overlap). **131072 fits** in 32 GB with a peak of 22,820 MiB.
> - **Cold ABBA decode sanity (8K, `c=1,4,8`, DFlash2 `df2_max_t=40`)**: aggregate E2E is **+0.56% / +0.84% / +1.17%**. Acceptance (62.7% vs 62.7%) and `dl` (2.660 vs 2.664) are unchanged. Speed is neutral within noise.
> - **Split-slot regression**: N/A on a single-GPU RTX 5090. No non-Vault layer-split configuration exists on this lane, and `--deterministic-parity` does not cover `--gpu-mode split`. That arm stays open for multi-GPU hosts.

Queue item: Internal run (`RTX 5090 box`, worker `rtx5090-5090-optbot76-qsa2blk`, `lease_epoch=26`, card `queue/basalt-sm120/001-optbot76-qsa-int8-2blk-sm120.json`).

## Binaries and fixed setup

| Role | Repo / branch / commit | Binary SHA-256 (verified on `RTX 5090 box`) |
|---|---|---|
| Candidate (`C`) | `private lab engine` `rebase/qwen4-main-9de6226b-wave8-qsa2blk` `1a4c7f073aabe5f684a9faf156c2b479f0999675` | `0c1c45f422213eb240bf16b30626ac28389212b28d9f0ee223088031db42c2be` |
| Baseline (`B`) | `6fea45931921c69e71ea48935dcafc3044f28420` (internal run KEEP, cached on `RTX 5090 box`) | `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05` |

- **Binaries**: no rebuild. The candidate came from CAS `rtxpro6000:/scratch/cas/0c1c45f4…/basalt` over `RTX PRO 6000 box -> RTX PRO 4500 box -> RTX 5090 box`. Tier-0 from `tier0.json` shows QSA dynamic shared memory going from 76,304 B to 42,512 B, registers from 255 to 251, and no new spills or stack.
- **Hardware**: `RTX 5090 box` (`forge`), NVIDIA GeForce RTX 5090 32 GB (`sm_120`). The power limit was **450.0 W** on every arm, read from `board.csv`.
- **Model, drafter and profile**: `<models>/Qwen4-35B-A3B-NVFP4.basalt`, NVFP4 DFlash2 drafter `<models>/RadixArk--Qwen4-35B-A3B-Dflash2`, expert profile `<work>/qwen4-work/qwen4exp-40x256.prof`.
- **Fixed flags on all arms**: `--kv int8 --prompt-cache 0 --answer-room 0 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1`.
- **Expert placement**: all 10,240 slots are resident and pre-filled from the profile, with 0 swaps on every arm.

## 1. Tier-1 exact greedy parity (`--deterministic-parity --max-running 1 --max-context 34816`)

The parity sequence runs on one reused solo slot, 128 greedy tokens per request: `["conv", "struct", "32k", "prose", "8192-code", "conv", "32k", "prose", "struct"]`, for 9 × 128 = 1152 tokens per session.
- `32k` is `fixtures/32k.ids`: exactly **32768** chat-templated prompt tokens, built from the frozen 8192 fixture bodies by `harness/make32k.py`.
- Engine prompt chunking was `auto: 34816 tokens` on both binaries.
- For each mode, the run order was baseline `ref-a`, then baseline `ref-b` (A/A), then the candidate.

| Mode | Baseline A/A | Candidate vs `6fea4593` | `zero_slot` self-check | vs `spec0` oracle | Verdict |
|---|---|---:|---|---|---|
| `--spec 0` | PASS (1152/1152) | **1152 / 1152** | PASS (4/4, incl. 32K repeat) | PASS (9/9) | **PASS** |
| `--spec 8 --dflash2 <NVFP4 dir>` | PASS (1152/1152) | **1152 / 1152** | PASS (4/4, incl. 32K repeat) | PASS (9/9) | **PASS** |

Each 32K request (prefill plus 128 tokens) took 2.10–2.25 s on the baseline and 2.00–2.21 s on the candidate.

## 2. Cold ABBA long prefill (`B1/C1/C2/B2`, `c=1`, `--max-tokens 1`)

These legs used `speed_receipt.py --calibrate-prompts --contexts 32768,131072 --concurrency 1 --max-tokens 1 --reps 3 --workloads code,prose,structured --nonce-seed abba-v1`.
- Server settings: `--max-context 135168 --max-running 1`, with the same speculation setting as section 3 (`--spec 8 --dflash2`).
- Prompt chunking: the engine log shows `auto: 65536 tokens, a 384-slot ring` on all four legs, with the prompt path borrowing 6,883 slots (11.34 GiB). The excerpt is in `speed/prompt_chunking.txt`.
- Actual prompt tokens (code/prose/structured): 32796/32840/32807 and 131077/131067/131088.
- Every leg ran the same fixture order. Peak VRAM was 22,820 MiB and the power limit was 450.0 W on every leg.

| Context | Metric | B1 | C1 | C2 | B2 | Baseline (mean B) | Candidate (mean C) | Delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 32768 | Engine pp tok/s (server log) | 18120.5 | 18398.0 | 18377.0 | 18011.5 | 18066.0 | 18387.5 | **+1.78%** |
| 32768 | Streaming TTFT (s) | 1.817 | 1.791 | 1.793 | 1.828 | 1.823 | 1.792 | **-1.70%** |
| 32768 | Wall-clock prompt_tokens / TTFT | 18062.8 | 18322.7 | 18305.4 | 17947.5 | 18005.2 | 18314.1 | **+1.72%** |
| 131072 | Engine pp tok/s (server log) | 17506.0 | 17789.5 | 17785.0 | 17456.5 | 17481.3 | 17787.3 | **+1.75%** |
| 131072 | Streaming TTFT (s) | 7.502 | 7.381 | 7.382 | 7.521 | 7.511 | 7.381 | **-1.73%** |
| 131072 | Wall-clock prompt_tokens / TTFT | 17471.3 | 17759.3 | 17756.1 | 17427.9 | 17449.6 | 17757.7 | **+1.77%** |

The engine pp values are medians of the `done pp=…` telemetry lines within ±3% of each target, 12 requests per leg per context. The two candidate legs are within 0.12% of each other, and the two baseline legs within 0.6%.

## 3. Cold ABBA decode sanity (`B1/C1/C2/B2`, 8K, `c=1,4,8`)

These legs used `speed_receipt.py --calibrate-prompts --contexts 8192 --concurrency 1,4,8 --max-tokens 400 --reps 3`.
- Speculation: `--spec 8 --dflash2 <NVFP4 dir>` with `df2_max_t=40`, `a3b_down_stream_min=65` and `df2_solo_policy=0`.
- Server settings: `--max-context 16384 --max-running 8`, so `c=4` and `c=8` used real batched slots. Prompt chunking was `auto: 16384 tokens`.
- Actual prompt tokens were 8225/8215/8236.

| Concurrency | Metric (mean of 3 workloads) | B1 | C1 | C2 | B2 | Baseline | Candidate | Delta |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | Decode tok/s | 581.2 | 576.7 | 573.5 | 573.3 | 577.27 | 575.11 | -0.37% |
| `c=1` | Aggregate E2E tok/s | 342.6 | 343.6 | 342.7 | 339.9 | 341.27 | 343.18 | **+0.56%** |
| `c=1` | Passes/s / decode-window latency | | | | | 217.02 / 4.608 ms | 215.88 / 4.632 ms | -0.53% |
| `c=4` | Aggregate E2E tok/s | 448.1 | 451.7 | 452.0 | 448.1 | 448.08 | 451.86 | **+0.84%** |
| `c=4` | Stream tok/s (per request) | 244.7 | 241.7 | 242.6 | 235.1 | 239.89 | 242.11 | +0.93% |
| `c=4` | Client aggregate decode tok/s | 520.1 | 520.4 | 521.8 | 550.2* | 535.12 | 521.11 | -2.62%* |
| `c=8` | Aggregate E2E tok/s | 491.5 | 497.2 | 496.7 | 490.8 | 491.18 | 496.91 | **+1.17%** |
| `c=8` | Stream tok/s (per request) | 149.6 | 148.9 | 149.0 | 150.1 | 149.85 | 148.96 | -0.59% |
| `c=8` | Client aggregate decode tok/s | 529.8 | 535.5 | 535.0 | 615.5* | 572.66 | 535.28 | -6.53%* |
| All | Acceptance / `dl` (117 tg=400 requests per leg) | 62.77% / 2.659 | 62.80% / 2.664 | 62.58% / 2.664 | 62.68% / 2.662 | 62.73% / 2.660 | 62.69% / 2.664 | flat |
| All | Peak VRAM (`board.csv`) / power limit | 23,212 MiB | 23,210 MiB | 23,208 MiB | 23,216 MiB | 450.0 W | 450.0 W | 0 |

\* These are `speed_receipt.py` client-side `median_agg_decode_tok_s` artifacts, the same ones described in internal run. When staggered TTFT shrinks `max(end)-max(ttft)`, individual runs spike: B2 structured reported 637.6 at `c=4` and 807.7 at `c=8`. Leaving out the spiking B2 leg, B1 vs mean C is +0.2% at `c=4` and +1.0% at `c=8`. The server-side live aggregate was about 1,150–1,290 tok/s at `c=8` on both arms. Aggregate E2E is the reliable throughput metric here, and it improves slightly at every concurrency.

## 4. Split-slot regression

**N/A on a single-GPU RTX 5090.** `RTX 5090 box` has one GPU, so `--gpu-mode split` with two or more active slots cannot run here. Neither the candidate's split-slot fix nor the baseline reproduction is covered on this host. Run this arm on a multi-GPU lane (`RTX PRO 6000 box` or another authorized non-Vault split host).

## Breakthrough assessment

There is **no `>=+5%` parity-clean breakthrough on RTX 5090**. The int8 QSA two-block prompt-attention change brings a small, consistent prefill gain at long context (+1.7–1.8% engine pp, -1.7% TTFT at both 32K and 131K). The 44% cut in dynamic shared memory per block (76,304 B to 42,512 B) probably raises QSA block occupancy on `sm_120`, but prompt attention is only part of prefill time on this MoE pack. Decode does not change. Greedy output is bit-identical to `6fea4593` in every tested mode, including the 32K long int8 QSA path. The queue card stays open for `RTX PRO 6000 box` (PRO 6000) and `RTX PRO 4500 box` (PRO 4500).

## Files

- `parity/summary.json`, `parity/run.log`, `parity/{ref-a,ref-b,cand}-{spec0,dflash2_ext}/{cmd.json,rows.json}`: Tier-1 parity results with token IDs.
- `fixtures/32k.ids`: the calibrated 32768-token parity prompt.
- `speed/summary-731792.json`: ABBA aggregates. `speed/summary_raw.json` holds the per-leg cells, engine pp, VRAM and power.
- `speed/{pf,dec}-{B1,C1,C2,B2}/`: `command.txt`, `receipt.json`, `sanity.json`, `harness.log`, `server_telemetry.log` and `vram_end.txt` for each leg.
- `speed/prompt_chunking.txt`: the engine prompt-chunk and borrowed-slot lines for every leg.
- `harness/`: `tier1_parity.py`, `make32k.py`, `run_leg.sh`, `run_all.sh`, `summarize.py` and `aggregate.py`.
- `binaries.sha256` and `tier0.json`.
