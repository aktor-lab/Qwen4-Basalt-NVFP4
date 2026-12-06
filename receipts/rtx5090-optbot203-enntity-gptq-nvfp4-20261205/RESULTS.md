# RTX 5090 32 GB (`sm_120a`): Enntity GPTQ NVFP4 → `.basalt` quality + speed vs the current Basalt pack — internal run

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: REJECT as a replacement for the current pack on `sm_120` (RTX 5090).** The Enntity GPTQ NVFP4 experts convert losslessly and decode at the same per-step speed. However, they do **not** measurably improve quality on our paired gate, and they **lose 8–22% DFlash2 throughput** because the RadixArk-trained DFlash2 drafter accepts fewer tokens on them (mean `dl` 2.98 → 2.35, accept 59% → 47%).
- **The target "beat 0.0196 KLD vs BF16" was not measured directly.** No BF16 Qwen4-35B-A3B checkpoint or BF16 reference file exists on RTX 5090 box, so the BF16-reference quality suite could not run. What ran instead is a **paired** gate against the current pack, described in §2. A definitive BF16-reference KLD needs a reference build on a host with ≥96 GB (for example `RTX PRO 6000 box`).
- **Baseline identity:** the current RTX 5090 box pack `~/models/Qwen4-35B-A3B-NVFP4.basalt` (sha256 `e8aa71d2…`) was converted from **RadixArk/Qwen4-35B-A3B-NVFP4** (calibrated experts, Q6_K dense). It is therefore the pack behind the published **0.0196 ± 0.0022** KLD row, not the jesdga RTN pack (0.0230).
- **Zero builds and zero CUDA edits.** The engine is RC1 `4e74c440` CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`. The converter and serve layer come from `private lab engine` `feat/qwen4-convert-enntity-gptq-nvfp4` @ `8ebdcf00d5b65cd3d94cbce68d035988e439d404`, which is 4e74c440 plus Python converter changes only. All GPU work ran through `the internal benchmark runner`. Prefill was not benchmarked (owner policy). Clocks were stock, power limit 450 W.

## 1. Conversion (CPU, RTX 5090 box)

| Pack | Command | Sections / size | Time | sha256 |
|---|---|---|---:|---|
| **A**: Enntity GPTQ NVFP4 experts (lossless type-40) + GPTQ-MXFP8 dense → Q6_K | `convert.py --checkpoint ENNTITY --out …-Q6K.basalt --workers 16` | 17 / 42.257 GiB | 88 s | — |
| **A + DFlash2**: RadixArk DFlash2 attached in place | `convert.py --drafter RadixArk--Qwen4-35B-A3B-Dflash2 --into …-Q6K.basalt --undo-dir undo-A` | 18 / 46,176,591,073 B | 3 s | `f4263ecd91cdd52759e0689fd34f5857cc91158927b985eb8cb518368be8d73a` |
| **A-Q8**: same experts + GPTQ-MXFP8 dense → Q8_0 | `convert.py --checkpoint ENNTITY --dense-q8-0 --out …-Q8D.basalt --workers 16` | 17 / 42.574 GiB | 88 s | `292dec745785c44b9240edb9ff426c0c3d26da05120282b7b049bb556ed5c650` |
| **B**: hybrid `--dense-from BF16` | — | — | — | **skipped: no local BF16 `Qwen/Qwen4-35B-A3B`** |

- The source checkpoint is `Enntity/Qwen4-35B-A3B-NVFP4` @ `1b897f6298f069b4c738eed6fb00499cdb82ea90` (Apache-2.0, 18 shards). Shard hashes are in `enntity_checkpoint.sha256`.
- Both Enntity packs load with 10,240 / 10,240 experts resident and 0 CPU experts. The embedded DFlash2 section loads through `--drafter dflash2-nvfp4` and gives the same acceptance as `--dflash2 DIR` (§3).

## 2. Quality gate: paired, teacher-forced (`harness/quality.py`)

- **Corpus:** 110 Qwen4 chat-rendered conversations (thinking off; `<|im_end|>` = 248046), with 25,440 scored assistant rows. The assistant turns are the datasets' own answers. The sources are 40 × `HuggingFaceH4/ultrachat_200k` test_sft, 40 × `ise-uiuc/Magicoder-OSS-Instruct-75K`, and 30 × `openai/gsm8k` test (all MIT).
- **Scoring:** `basalt-4e74c440 --serve --kv fp16 --prompt-cache 0 --ppl-out` with `GEN 1 score=N score_top=256 ppl_t=16`, the protocol of `tools/quality_suite/basalt_score.py`. The A/A rerun of the baseline is **byte-identical**: 16,086,052 B of rows over 10 conversations.
- **Metrics:** KLD(P‖test) is computed over P's top-256 plus a leftover bucket. Error bars are conversation-bootstrap (2,000 resamples); ± is one standard error.

| vs current pack **P** (RadixArk-calibrated) | KLD(P‖test) mean | median | p99 | top-1 agree | ΔNLL test − P (nats) | PPL ratio |
|---|---:|---:|---:|---:|---:|---:|
| **A** (Enntity, Q6_K dense) | 0.0260 ± 0.0019 | 0.0022 | 0.347 | 95.74 ± 0.19% | **+0.0050 ± 0.0021** (95% CI +0.0010…+0.0090) | 1.0050 |
| **A-Q8** (Enntity, Q8_0 dense) | 0.0252 ± 0.0018 | 0.0021 | 0.316 | 95.77 ± 0.20% | +0.0022 ± 0.0022 (CI −0.0021…+0.0064) | 1.0022 |
| A-Q8 vs A (dense Q8_0 vs Q6_K only) | 0.0086 ± 0.0007 | 0.0007 | 0.120 | 97.60% | −0.0028 ± 0.0015 | 0.9972 |

| NLL on the dataset answers, by kind (PPL) | chat | code | reasoning | all (nats) |
|---|---:|---:|---:|---:|
| P (RadixArk) | 2.8340 | **1.5142** | **1.7994** | **0.7524** |
| A (Enntity Q6_K) | 2.8325 | 1.5302 | 1.8178 | 0.7573 |
| A-Q8 (Enntity Q8_0) | **2.8277** | 1.5217 | 1.8178 | 0.7545 |

How to read this:
1. The two calibrations **disagree with each other about as much as either disagrees with BF16**: the mutual KLD is 0.026, against 0.0196–0.0230 for each pack vs BF16 on the upstream page. Enntity's GPTQ codes are therefore a genuinely different rounding, not a refinement of RadixArk's.
2. On human-written answers, Pack A has **higher** NLL than the RadixArk pack: +0.0050 nats, whose 95% CI excludes 0. The gap comes from code (+0.0105) and reasoning (+0.0102), while chat is −0.0005. Pack A-Q8 is statistically indistinguishable from P.
3. Q8_0 dense recovers about half of A's gap (−0.0028 nats). That is consistent with the audit's double-quantization hypothesis (GPTQ-MXFP8 → Q6_K), but A-Q8 still does not beat P.
4. **No evidence** supports the audit's predicted uplift ("beat 0.0196"). NLL on dataset answers is a proxy, not KLD vs BF16. The BF16-reference run (§Next) is the only way to settle the 0.0196 question.

Coding sanity (greedy, thinking off, `--kv int8`, `--spec 0`): **12/12 on all three packs**. That is 4 Go tasks (`gofmt -l` clean + `go vet` + exact `go run` output, Go 1.24.4), 4 Python tasks (exec + asserts) and 4 JSON tasks (parse + keys). This set is too easy to separate the packs: all three are clean, including Go `gofmt`.

## 3. Speed: cold bracketed P1 → E1 → Q1 → Q2 → E2 → P2 (`harness/abba-15c0e6.py`)

Each leg is a fresh `serve.server` on the identical `4e74c440` binary, differing **only in `--model`**. The serve flags are `--max-context 8704 --max-running 32 --expert-cache 10240 --resident-experts --ple-io direct --kv int8 --prompt-cache 0 --answer-room 0 --suffix-draft 0 --adapt-swaps 0 --peer-adapt-swaps 0 --exp a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1`. The bench is `speed_receipt.py --profile iterate --contexts 8192 --concurrency 1,8 --workloads code,structured --reps 2 --max-tokens 200 --calibrate-prompts`. All cells are `valid` with `cpt_source=cache`. Every leg ran 100% resident.

The table shows the mean of the two legs for HTTP per-stream decode in tok/s (stream) and aggregate E2E. The engine-side `agg_decode` at c=8 swings ±100% between legs because of prefill overlap, so it is not used.

| Panel | Cell | P stream | **A** stream (Δ) | A-Q8 stream (Δ) | P E2E | A E2E (Δ) | A-Q8 E2E (Δ) |
|---|---|---:|---:|---:|---:|---:|---:|
| plain | code c=1 | 332.92 | 334.73 (**+0.5%**) | 319.75 (−4.0%) | 183.82 | 184.70 (+0.5%) | 180.52 (−1.8%) |
| plain | struct c=1 | 333.44 | 334.04 (**+0.2%**) | 319.44 (−4.2%) | 188.43 | 188.68 (+0.1%) | 185.01 (−1.8%) |
| plain | code c=8 | 139.25 | 144.56 (+3.8%) | 137.61 (−1.2%) | 316.85 | 320.78 (+1.2%) | 317.81 (+0.3%) |
| plain | struct c=8 | 142.59 | 145.12 (+1.8%) | 138.16 (−3.1%) | 318.20 | 320.56 (+0.7%) | 317.60 (−0.2%) |
| DFlash2 | code c=1 | 499.99* | 512.91 (+2.6%) | 460.12 (−8.0%) | 223.50 | 226.19 (+1.2%) | 216.17 (−3.3%) |
| DFlash2 | struct c=1 | 685.64 | 534.17 (**−22.1%**) | 497.47 (−27.4%) | 263.36 | 237.76 (**−9.7%**) | 231.32 (−12.2%) |
| DFlash2 | code c=8 | 137.89 | 124.59 (**−9.6%**) | 112.66 (−18.3%) | 309.06 | 299.59 (−3.1%) | 292.99 (−5.2%) |
| DFlash2 | struct c=8 | 162.68 | 132.12 (**−18.8%**) | 124.70 (−23.4%) | 323.21 | 305.75 (−5.4%) | 302.97 (−6.3%) |

\*The P DFlash2 code c=1 legs were 483.99 / 515.98 (A spread 6.4%). The +2.6% for A in that cell is inside the noise.

| DFlash2 acceptance (server `done` rows, 72 per arm) | mean `dl` | median `dl` | accept % |
|---|---:|---:|---:|
| P (RadixArk pack + RadixArk drafter) | **2.982** | 2.95 | **59.0** |
| A (Enntity, `--dflash2 DIR`) | 2.347 | 2.30 | 47.4 |
| A (Enntity, **embedded** drafter `--drafter dflash2-nvfp4`, 36 rows) | 2.353 | 2.30 | 47.4 |
| A-Q8 | 2.362 | 2.40 | 48.2 |

- **Per-step decode parity is confirmed.** Plain c=1 is +0.2…+0.5% and plain c=8 E2E is +0.7…+1.2%, as expected from the identical type-40 expert layout. Peak VRAM is the same: 21,758 MiB plain and 23,6xx MiB DFlash2.
- **The loss is the drafter.** RadixArk's DFlash2 was distilled against RadixArk's quantized target. On Enntity's target, acceptance drops 21% (dl 2.98 → 2.35), which wipes out the speculative gain on structured output. This confirms the caveat flagged in the audit.
- **Q8_0 dense costs about 4% plain c=1 decode** (+324 MiB VRAM) on the 5090.

## Verdict and next steps

- **REJECT** Enntity GPTQ NVFP4 as the default 5090 / `sm_120` pack. There is no measured quality gain (Pack A is +0.0050 nats worse; A-Q8 is ±0) and DFlash2 is −3…−10% E2E and −10…−22% per stream.
- **Converter branch `8ebdcf00` works end to end on real Enntity weights.** `--checkpoint` standalone, `--dense-q8-0` and `--drafter --into` all ran (`--dense-from` was untested because there was no BF16). It is safe to merge as a converter feature, independent of this verdict.
- **Open, not run here:**
  1. A BF16-reference quality-suite KLD (Qwen4 markup) on `RTX PRO 6000 box` for P, A and A-Q8. This is the only way to settle "beat 0.0196".
  2. Pack B (`--dense-from` BF16) once a BF16 checkpoint is local.
  3. A DFlash2 drafter re-distilled against the Enntity target, without which Enntity cannot compete on speculative decode.

## Files

- `harness/`: `convert.sh`, `quality.py` (corpus, score, compare, coding), `abba-15c0e6.py`, `agg-9e18fc.py`.
- `quality/`: `paired_vs_P.json`, `paired_Q_vs_E.json`, `corpus_meta.json`, `rows.sha256` (the raw row files stay on RTX 5090 box), `rows-*/engine-command.txt`, and `coding-*/` (responses, code, `coding.json`).
- `speed/`: per-leg `receipt.json`, `leg_done.json` (telemetry, dl, board), `residency.json`, `command.txt`, `bench-command.txt`, and `summary-b23022.json`.
- `packs.sha256`, `binaries.sha256`, `enntity_checkpoint.sha256`, `host_env.txt`, `convert.log`.
