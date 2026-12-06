# RTX 5060 Ti 16 GB — internal run follow-up: default-mode history probe and 16 GB re-pin to `ea100a1e` + profile `ac2ea854`

By Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal collaborators.

Host: RTX 5060 Ti box (RTX 5060 Ti 16 GB, GPU 0 only), 32 GB host RAM, driver 595.71.05. Clocks: default 180 W power limit (`power.limit` = `power.default_limit` = `power.max_limit` = 180 W), max SM clock 3090 MHz, no clock lock, no active clock-event reasons. Hashes and sizes: [`provenance.json`](provenance.json).

| | Old (current public 16 GB row) | New (re-pin) |
|---|---|---|
| Engine | `6278d542` (binary `5ff94f81…`) | `ea100a1e` = `6278d542` + `a9a12277` + `ea100a1e` (binary `8ee1a06a…`) |
| Expert profile | `2a49b086…` (`40,980 B`) | `ac2ea854…` (`81,940 B`) |
| Pack | `85d2c8607e` (sha256 `40f7b2c0…`, `46,176,601,478 B`) | same |
| DFlash2 drafter | external RadixArk (`model.safetensors` `50dd263e…`) | same |

## 1. Is a solo request after a busy round equal to the same request on a fresh server? (default mode)

**Yes, on the fixed engine.** Setup: the shipped `tools/start.sh --tier 16gb` command at `--max-running 8`, no `--deterministic-parity`, on the native `--serve` wire so logprobs can be compared. Each request is 64 greedy tokens with 5 logprob alternatives per token, on four distinct 8,192-token prompts. Each busy launch runs two `bgen8` rounds, each followed by four solo requests, in two round orders (X and Y, reversed). Every post-busy solo is compared with the same prompt on its own freshly started server.

| Engine | Profile / mode | Requests with identical ids | Identical ids + logprobs | Identical logprob rows | First divergence |
|---|---|---|---|---|---|
| `8ee1a06a` (fixed) | `ac2ea854` DFlash2 | 16/16 | 16/16 | 1,024/1,024 | none |
| `8ee1a06a` (fixed) | `2a49b086` DFlash2 | 16/16 | 16/16 | 1,024/1,024 | none |
| `8ee1a06a` (fixed) | `ac2ea854` MTP | 16/16 | 16/16 | 1,024/1,024 | none |
| `5ff94f81` (stock `6278d542`) | `ac2ea854` DFlash2 | 4/16 | 0/16 | 4/1,024 | logprob row 0–1; token 20 / 25 / 53 |
| `5ff94f81` (stock `6278d542`) | `2a49b086` DFlash2 | 0/16 | 0/16 | 4/1,024 | logprob row 0–1; token 19 / 29 / 34 / 52 |
| `5ff94f81` (stock `6278d542`) | `ac2ea854` MTP | 4/16 | 0/16 | 4/1,024 | logprob row 0–1; token 20 / 25 / 53 |

On the fixed engine: 48/48 requests and 3,072/3,072 logprob rows are identical. On stock: 0/48 are identical with logprobs and 8/48 with ids only.

Mechanism: on stock, the running-slot count kept the value from the busy round when the next prompt was read. The solo request therefore ran its first windows with batch-window rounding and diverged from the first logprob row. `a9a12277` resets that count when a prompt is read with no slot decoding, in every mode, so the default path no longer depends on history for this case. One history dependence remains in default mode, inside a batch: a stream left alone at the end of a batch switches to solo windows mid-stream. `ea100a1e` holds batch windows for such a stream only under `--deterministic-parity`. This affects streams within a busy round, not a request sent after it.

Files: [`probe/`](probe/) (`probe_def.sh`, `measure_probe.py`, `run_probe.sh`, `check_def.py`, configs from `mkcfg2.py`, raw per-launch JSON, `logs/dp-summary.json`).

## 2. Speed: old vs new on the shipped `tools/start.sh --tier 16gb` command

Harness: qwen4 `bench/speed_receipt.py --profile iterate` (8K context, 2 reps, `max_tokens` 160, prompt calibration), workloads prose / code / conv / structured, temperature 0. The server is `basalt serve` over HTTP, launched by `start.sh` with `--max-running c`, one server start per cell. DFlash2 uses `--mode dflash2 --dflash2 <RadixArk dir>`; plain uses `--mode plain`. Arms ran in A1 B1 B2 A2 order per cell (A = old, B = new). Each value is the mean of the two arms on a side. The exact command per arm is in `speed/sp-*/command.txt`.

**Primary metric:** the harness's `median_agg_decode_tok_s` (the `http` columns in `speed/speed-summary.json`), measured client-side over HTTP. It is the total decoded tokens (completion tokens − 1 per stream) divided by the window from the earliest first token to the last stream's end, median over the 2 reps. At c=1 that is the decode rate of the single stream, without prefill. At c=4 and c=8 it is the aggregate over all streams, not a per-stream rate, but the window also contains the later streams' serialized 8K prefills (see the TTFT note below), so it is lower than the c=1 rate and is not a steady-state decode throughput. The per-stream rate (`median_stream_tok_s`) and the whole-batch rate including prefill (`median_agg_tok_s`) are in each `speed/sp-*/receipt.json`. It includes the chat template and the server's default thinking budget (80 thinking tokens, then a wrap-up). At c>1 the 8K prompts of the other streams are read one after another, so these numbers are much lower than native-wire decode and are not comparable to the public row's 104.8 / 154.4 / 195.1. Compare old and new only within this table. The conv cells drifted 1.16% from the 8,192-token target, above the 1% tolerance set for this run, so the harness marks them invalid. The drift is identical in every arm, so the old/new comparison still holds.

### DFlash2 (8K), tok/s, old → new

| row | prose | code | conv (harness-invalid)* | structured |
|---|---|---|---|---|
| c=1 (per stream, decode only) | 35.8 → **41.6** (+16.1%) | 36.3 → **38.8** (+7.0%) | 35.7 → **40.6** (+13.7%) | 36.6 → **41.0** (+11.9%) |
| c=4 (aggregate, window incl. later prefills) | 25.0 → **30.7** (+22.7%) | 24.8 → **27.2** (+9.8%) | 28.0 → **29.5** (+5.4%) | 25.0 → **27.9** (+11.6%) |
| c=8 (aggregate, window incl. later prefills) | 25.3 → **25.9** (+2.4%) | 25.9 → **28.6** (+10.7%) | 26.5 → **25.8** (−2.5%) | 26.1 → **30.2** (+15.6%) |
| c=1 engine `tg` | 117.4 → **155.2** (+32.3%) | 124.3 → **124.2** (−0.0%) | 115.0 → **139.1** (+20.9%) | 126.6 → **147.6** (+16.6%) |

### Plain (`--spec 0`, 8K), tok/s, old → new

| row | prose | code | conv (harness-invalid)* | structured |
|---|---|---|---|---|
| c=1 (per stream, decode only) | 34.3 → **39.3** (+14.5%) | 34.3 → **38.0** (+10.8%) | 34.2 → **39.1** (+14.3%) | 34.7 → **38.9** (+12.2%) |
| c=4 (aggregate, window incl. later prefills) | 26.3 → **29.4** (+11.7%) | 25.6 → **29.6** (+15.8%) | 29.1 → **33.7** (+15.7%) | 29.9 → **30.3** (+1.4%) |
| c=8 (aggregate, window incl. later prefills) | 24.4 → **32.3** (+32.3%) | 27.4 → **27.2** (−0.9%) | 27.3 → **34.1** (+25.1%) | 25.6 → **31.3** (+22.6%) |
| c=1 engine `tg` | 86.5 → **103.2** (+19.3%) | 87.3 → **97.4** (+11.5%) | 86.0 → **101.9** (+18.6%) | 89.0 → **102.2** (+14.7%) |

\*conv figures are harness-invalid: prompt drift 1.16% > 1% tolerance (all arms alike).

The "c=1 engine `tg`" row is the server's own generation rate for the measured 160-token requests: the median of the `tg=160 … t/s` lines in `server.log`. At c>1 those per-stream rates are dominated by the other streams' prefills (TTFT up to 11.6 s), so no engine-side aggregate is given there.

Why the new side is faster: profile `ac2ea854` keeps more of the hot experts in the VRAM tier. The expert-cache hit rate went from 61.5% to 78.8% (DFlash2 c=1), 60.6% to 77.7% (c=4), 54.6% to 74.8% (c=8), and 68.3% to 83.4% (plain c=1). This A/B changes the engine and the profile together, so it does not separate their effects. The two serve fixes only touch slot bookkeeping between requests and batch windows. Peak VRAM is the same on both sides: 13,068–14,024 MiB with DFlash2 and 14,338–14,420 MiB plain.

Arm repeatability (mean over workloads, including the harness-invalid conv cells; first arm / second arm): DFlash2 c=1 A 36.1 / 36.1, B 40.3 / 40.6; c=4 A 26.0 / 25.4, B 28.0 / 29.6; c=8 A 27.3 / 24.6, B 27.9 / 27.4. Plain c=1 A 34.4 / 34.4, B 38.7 / 38.9; c=8 A 28.0 / 24.4, B 31.7 / 30.8.

Files: [`speed/`](speed/) (`speedq.sh`, `speed1.sh`, the `start.sh` copy used, `speed_receipt.py`, `analyze_speed.py`, `speed-summary.json`, and for each arm: receipt, server log, command, `clock_state.csv`, GPU trace, binary hash).

## 3. MTP fit check with `ac2ea854` (long-context recipe)

The fixed engine `8ee1a06a` with `ac2ea854`, using the `start.sh --tier 16gb --mode mtp` commands for `--context 33280` (`--expert-cache 6000`) and `--context 131072` (`--expert-cache 5700`), loads and serves two 8K greedy requests each. Results: no errors, ready in 4.3 s, peak VRAM 13,468 / 13,074 MiB. Prompts longer than 8K were not run with `ac2ea854`. Files: [`fit/`](fit/).

## Not covered here

- `ac2ea854` changes greedy output relative to `2a49b086` on the `85d2c8607e` pack (README, earlier receipts). The earlier run's gates checked serving parity of each profile with itself, not output quality across profiles.
- Before this pin can be published, the public `qwen4-nvfp4-opt-candidates` branch must be fast-forwarded from `6278d542` to `ea100a1e`. `scripts/install.sh` fetches the pinned commit from that branch.
