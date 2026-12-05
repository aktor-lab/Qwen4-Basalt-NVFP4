# RTX PRO 6000 Blackwell 96 GB (`RTX PRO 6000 box`): KV cache quality and speed, `--kv fp16` vs `int8` vs `k8v5` vs `k8v4` (internal run, queue `007-kv-int8-vs-fp16-quality-eval`), 2026-12-04

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Verdicts

| KV mode | Verdict on PRO 6000 | Archive ID |
|---|---|---|
| `int8` | **KEEP** as the PRO 6000 default. Mean KL 0.0137 nats, top-1 agreement 97.4%, 6/6 needles at 64K and 128K, speed equal to or better than fp16, −1.2 GiB at 128K | `basalt-pro6000-kv-int8-quality-eval-keep` |
| `k8v5` | **REJECT** on PRO 6000. More KL than int8 (0.0157), about 11% slower than fp16 at c=1 and 16% slower at 64K E2E, saves only 0.4 GiB more than int8 at 128K | `basalt-pro6000-kv-k8v5-quality-eval-reject` |
| `k8v4` | **REJECT** on PRO 6000. Highest KL (0.0176), about 11% slower than fp16 at c=1 and 14% slower at 64K E2E, saves only 0.6 GiB more than int8 at 128K | `basalt-pro6000-kv-k8v4-quality-eval-reject` |

All three quantized modes keep 6/6 needle retrieval at 64K and 128K. On a 96 GB card none of them is needed for capacity: at 128K one session uses 22.4 to 24.2 GiB. That leaves speed and KL as the deciding factors, and on both of them int8 is best. k8v5 and k8v4 only make sense on cards where the extra KV savings decide whether a context fits.

## 1. Logprob KL and top-1 agreement vs `--kv fp16`, teacher-forced, full vocabulary

| Mode | KL mean | KL p95 | KL p99 | KL max | Top-1 agree | Greedy exact prefix (6 × 512) |
|---|---|---|---|---|---|---|
| `fp16` repeat (noise floor) | **0** | 0 | 0 | 0 | 100.00% | 3072/3072 |
| `int8` | **0.0137** | 0.0673 | 0.227 | 1.81 | **97.36%** | 601/3072 |
| `k8v5` | 0.0157 | 0.0830 | 0.247 | 4.57 | 97.04% | 602/3072 |
| `k8v4` | 0.0176 | 0.0902 | 0.294 | 2.42 | 97.07% | 564/3072 |

Short (19 to 98 token) vs 8K prompts:

| Mode | short KL mean / p95 / top-1 | 8K KL mean / p95 / top-1 |
|---|---|---|
| `int8` | 0.0089 / 0.0388 / 97.98% | 0.0186 / 0.0894 / 96.74% |
| `k8v5` | 0.0099 / 0.0514 / 97.59% | 0.0214 / 0.1061 / 96.48% |
| `k8v4` | 0.0130 / 0.0687 / 97.27% | 0.0222 / 0.1103 / 96.88% |

Greedy prefix per prompt (`code`, `prose`, `structured`, `code_8k`, `prose_8k`, `structured_8k`): int8 66/6/512/17/0/0, k8v5 65/0/512/0/0/25, k8v4 4/6/512/17/0/25. Structured JSON stays identical for all 512 tokens in every mode. Prose diverges at token 0 to 6, the same as the internal run parity note.

Method (`scripts/kl_eval.py`):
- Raw `basalt --serve` engine at spec 0, solo, `--max-context 9216`, EOS disabled.
- Six fixed prompts from `rtxpro6000:/scratch/work/lane1-pro6000/fixtures`: `code.ids`, `prose.ids`, `struct.ids` (66, 19 and 98 tokens) and `8192-{code,prose,structured}.ids` (8192 tokens each).
- fp16 greedy-decodes 512 tokens per prompt. Each prompt plus its fp16 continuation is the reference stream (`kl/ref_streams.json`).
- Every mode teacher-forces the same streams with the engine's `score=<len(prompt)-1> score_top=0 ppl_t=16` request, which writes whole-vocabulary f32 log-probability rows. That gives 3072 scored rows per mode.
- KL is the exact KL(fp16 ‖ mode) over the whole vocabulary. Top-1 agreement compares the argmax of the two rows.
- The greedy exact prefix compares each mode's own 512-token greedy decode with the fp16 decode.
- An fp16 repeat in a fresh engine gives exactly 0 KL on every row, so all KL above is error from the KV mode, not run-to-run noise.
- The KL run took about 37 to 41 s per mode.

## 2. Multi-needle retrieval at 64K and 128K

Six needles (`IMPORTANT RECORD: the access code for the <name> vault is <7 digits>.`) sit at depths 10/26/42/58/74/90% in a seeded synthetic town chronicle. Prompt lengths, calibrated through the server: **64,435** tokens (64K) and **129,527** tokens (128K). Requests use temperature 0, thinking off, `max_tokens` 200 and the champion server config. A needle counts as found when its exact code appears on the answer line that names its vault. The run scripts are `scripts/run_kv_eval.py` and `needle_calibration.json`.

| Mode | 64K needles | 64K peak VRAM | 64K prefill / decode tok/s | 128K needles | 128K peak VRAM | 128K prefill / decode tok/s |
|---|---|---|---|---|---|---|
| `fp16` | **6/6** | 22,850 MiB | 22,073 / 682.6 | **6/6** | 24,210 MiB | 20,991 / 646.4 |
| `int8` | **6/6** | 22,272 MiB | 20,050 / 723.0 | **6/6** | 23,006 MiB | 21,247 / 663.5 |
| `k8v5` | **6/6** | 21,902 MiB | 16,396 / 643.9 | **6/6** | 22,574 MiB | 17,530 / 671.5 |
| `k8v4` | **6/6** | 21,834 MiB | 16,832 / 641.9 | **6/6** | 22,438 MiB | 17,932 / 632.1 |

Decode tok/s here comes from 83-token DFlash2 answers, taken from the server's `done` lines. These are single requests, so treat them as indicative only. Prefill for k8v5 and k8v4 is 16 to 20% slower than for fp16 and int8.

## 3. Speed receipts

`speed_receipt.py` settings: `--calibrate-prompts`, `--answer-room 0`, `--prompt-cache 0`, code/prose/structured × 3 reps × 400 tokens, temperature 0. The server runs the champion config: `--spec 8 --dflash2 --exp df2_max_t=8,df2_solo_policy=0 --ple-io direct --max-context 131072`.

Arm order: `A1 fp16 → B1 int8 → C k8v5 → D k8v4 → B2 int8 → A2 fp16`, then `C2 k8v5 → D2 k8v4` at `--max-running 8`. fp16 and int8 are the means of their bracketed pairs. k8v5 and k8v4 are the means of their runs at max-running 1 and max-running 8.

"Decode" is the median per-stream decode rate × c. "E2E" is the median aggregate including TTFT.

### 8K context

| Mode | c=1 E2E / decode | c=4 E2E / decode | c=8 E2E / decode | Peak VRAM (8K sweep) |
|---|---|---|---|---|
| `fp16` | 299.41 / 437.33 | 463.52 / 899.14 | 532.21 / 1163.18 | 24,042 MiB (c=8) |
| `int8` | **309.52 / 460.66** (+3.4% / +5.3%) | 470.12 / 895.67 (+1.4% / −0.4%) | **542.64 / 1185.01** (+2.0% / +1.9%) | 23,122 to 23,130 MiB (c=8) |
| `k8v5` | 267.25 / 391.85 (−10.7% / −10.4%) | not run (solo only) | not run | 21,346 to 21,724 MiB |
| `k8v4` | 267.38 / 390.60 (−10.7% / −10.7%) | not run (solo only) | not run | 21,344 to 21,710 MiB |

### 64K context, c=1

| Mode | E2E | Decode | TTFT | Prefill tok/s | Peak VRAM |
|---|---|---|---|---|---|
| `fp16` | 99.09 | 430.68 | 3.10 s | 21,097 | 22,994 to 24,054 MiB |
| `int8` | 98.99 (−0.1%) | **447.30** (+3.9%) | 3.13 s | 20,907 to 20,922 | 22,360 to 22,964 MiB |
| `k8v5` | 83.51 (−15.7%) | 384.15 (−10.8%) | 3.72 to 3.78 s | 17,351 to 17,612 | 21,970 to 22,918 MiB |
| `k8v4` | 85.04 (−14.2%) | 388.23 (−9.9%) | 3.67 s | 17,870 to 17,873 | 21,898 to 22,784 MiB |

Every cell is `valid` (prompt tokens within 2%: 8208/8198/8219 at 8K and 65503/65547/65514 at 64K).

Noise between bracketed repeats: fp16 c=1 E2E 297.4 vs 301.4 (1.4%), int8 c=1 E2E 314.6 vs 304.5 (3.3%). The int8 gains at c=4 and c=8 are therefore within noise. Its c=1 decode gain (+5.3%, both int8 runs above both fp16 runs) and 64K decode gain (+3.9%) are consistent across runs.

k8v5 and k8v4 at max-running 8 instead of 1 changed c=1 by at most ±4%, so their slowdown comes from the kernels, not the slot count. `k8v5_mr8_probe.log` shows that k8v5 also starts with 8 slots.

The peak VRAM ranges mix runs with different slot counts (1 vs 8), and the elastic KV pool grows during a run. Use the 128K needle peaks in section 2 for the per-mode KV footprint.

## Provenance

- Hardware: `RTX PRO 6000 box`, NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, `sm_120`), `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, stock clocks.
- An unrelated CPU-only build (`basalt-1263-16gb-fix`, ninja `-j16`) was running on the host during part of this run. GPU 0 was dedicated to this run the whole time.
- Binary: `40b560297b5a9730c86497d266a8801aacdb2d17`, the native `RTX PRO 6000 box` build at `/scratch/work/basalt-1263-rebase/build/bin/basalt` (repo HEAD verified), sha256 `a05e43283d9bbb2b8fade0980a1afd7c3b6733772a627960f0f0f8932061802d`. It is the same binary as the internal run Tier-3 KEEP. The sha256 `71268e7c…` named in the queue item is the hub deb13 build used on `RTX 5090 box` (RTX 5090), and it is not present on `RTX PRO 6000 box`. No compile was needed for this run.
- Model: `/scratch/models/Qwen4-35B-A3B-NVFP4.basalt`. DFlash2 drafter: `/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2`. Expert profile: `qwen4exp-40x256.prof`.
- Files:
  - `kl/kl_summary.json` (sha256 `ebef5954…`) and the per-mode `kl/<mode>/{cmd.json,greedy.json,*.kl.npy,*.top1.npy,engine.log,wire.log}`
  - `serve_summary.json` (sha256 `b1efa90b…`) and `serve/*.{cmd.json,receipt.json,server.log,harness.log,gpu.csv}`
  - `kv_eval_summary.json`, with the bracketed means and the needle prefill/decode figures
  - `scripts/` (`kl_eval.py`, `run_kv_eval.py`, `post.py`, `speed_receipt.py`)
- The full-vocabulary fp16 reference rows (2.9 GB of `.lp.npy`) are kept only on `rtxpro6000:/scratch/work/kv-quality/kl/fp16/`.
