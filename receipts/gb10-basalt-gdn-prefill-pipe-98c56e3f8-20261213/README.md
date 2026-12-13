# DGX Spark GB10 (sm_121) Basalt GDN Fused Conv+Chunk Prefill Qualification (98c56e3f8)

**Equal Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) · `Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>`

## 1. Summary

This receipt qualifies commit `98c56e3f8bf091884ffe7dd903c984fb54993669` (`gdn_prompt: fuse 4-tap causal conv into exact FP32 pipelined chunk recurrence`, 4 files `+381/-58`) on `aktor-lab/basalt` branch `qwen4-nvfp4-gb10` against baseline `fe4aa1ed818998f41a5008480da34a49374e6ce2` on NVIDIA DGX Spark GB10 (`sm_121`, 121 GiB unified LPDDR5X).

The change eliminates the standalone `gdn_conv` DRAM round-trip (`536.8 MB/layer` at 8K context) on the exact FP32 GDN prompt path via `gdn_prepare_fused_kh_kernel` and a 2-stage cooperative `cp.async` `gdn_chunk_fused_kernel`.

- **Exact parity (`KL = 0.0`):** `5/5` greedy prompts (`288` tokens) on `--spec 0`, `--spec 8 --drafter dflash2-nvfp4` (`c=1` and `c=8` `8/8`), `--kv nvfp4`, and Track B `--looped --loop-passes 2` (`T=2`).
- **8K Prefill (`c=1, 4, 8`):** Strictly separated UP (`sep_up=true`) on **12/12** workload cells (`+1.97%` to `+3.66%`).
- **8K Decode:** `c=1` neutral (`-1.34%` to `+1.72%`, expected for a prefill-only kernel); `c=8` strictly separated UP (`sep_up=true`) on **4/4** workload cells (`+1.31%` to `+2.80%`).
- **Long-Context & Reliability:** `32K` NIAH PASS, `60K` NIAH PASS, `16/16` multi-slot soak PASS, `prefill_cancel_sync_test` PASS, `--lora` CLI supported.

## 2. Hardware & Clock Telemetry (`stock: true`)

- **GPU:** NVIDIA GB10 DGX Spark (`121 GiB` unified LPDDR5X, `sm_121`)
- **Clock Mode:** Uncapped (`stock: true`). Note that this qualification run was uncapped (`stock: true`), whereas earlier GB10 decode receipts (`2564611b5f` / `48f559942`) used a `2,200 MHz` SM clock cap (`stock: false`).
- **Live `nvidia-smi` Telemetry (`A1 -> B1 -> B2 -> A2`):**

| Leg | Samples | SM Clock Median / Max (MHz) | Power Median / Max (W) | Temp Median / Max (°C) |
| --- | ---: | ---: | ---: | ---: |
| `A1` (`fe4aa1ed8`) | `976` | `2,424.0` / `2,496.0` | `64.52` / `71.82` | `83.0` / `89.0` |
| `B1` (`98c56e3f8`) | `957` | `2,424.0` / `2,463.0` | `64.86` / `70.70` | `81.0` / `89.0` |
| `B2` (`98c56e3f8`) | `956` | `2,418.0` / `2,463.0` | `65.70` / `71.79` | `84.0` / `90.0` |
| `A2` (`fe4aa1ed8`) | `976` | `2,424.0` / `2,463.0` | `64.44` / `71.79` | `83.0` / `89.0` |

## 3. Commits & Provenance

| Artifact | Reference | SHA-256 Digest |
| --- | --- | --- |
| Baseline engine (`qwen4-nvfp4-gb10`) | `fe4aa1ed818998f41a5008480da34a49374e6ce2` | `c976dd77c6b315095d3975a648a25e0e60276b0fcd9384b2a5b834f7b1566b04` (binary) |
| Candidate engine (`qwen4-nvfp4-gb10`) | `98c56e3f8bf091884ffe7dd903c984fb54993669` | `dabdb24cfd9e288de537b6c90a1b6b76b1f9bae227077ca483f47d14e4c6513e` (binary) |
| Weights (Pack B-Q6K) | `Qwen4-35B-A3B-NVFP4.basalt` | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Expert profile | `qwen4-35b-a3b` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |

Candidate diff scope (`4` files, `+381/-58`):
- `include/basalt/kernels/gdn_prompt.hpp`
- `include/basalt/models/qwen4exp/prefill/kernels.hpp`
- `src/kernels/cuda/gdn_prompt.cu`
- `src/models/qwen4exp/prefill/gdn.cpp`

## 4. Tier-0 `ptxas -v` Audit (`sm_121a`)

All entry functions in `src/kernels/cuda/gdn_prompt.cu` compiled with `0 B` stack frame, `0 B` spill stores, and `0 B` spill loads:

| Kernel | Registers | Barriers | Static SMEM | Stack / Spills |
| --- | ---: | ---: | ---: | --- |
| `gdn_prepare_fused_kh_kernel<48>` | `48` | `1` | `37,120 B` | `0 B` stack, `0 B` spills |
| `gdn_chunk_fused_kernel<48, 64, 2>` | `122` | `1` | — | `0 B` stack, `0 B` spills |
| `gdn_prepare_fused_kh_kernel<32>` | `48` | `1` | `33,536 B` | `0 B` stack, `0 B` spills |
| `gdn_chunk_fused_kernel<32, 32, 3>` | `162` | `1` | — | `0 B` stack, `0 B` spills |

## 5. Parity, Long-Context, Soak & Feature Coexistence

| Check | Result | Details |
| --- | --- | --- |
| `--spec 0` greedy parity | PASS | `5/5` prompts, `288` tokens, exact match (`KL = 0.0`) |
| `--spec 8 --drafter dflash2-nvfp4` parity | PASS | `5/5` single-stream (`288` tokens) + `c=8` batched `8/8` exact match (`KL = 0.0`) |
| Coexistence `--kv nvfp4` | PASS | `5/5` exact match (`288` tokens) |
| Coexistence Track B `--looped --loop-passes 2` (`T=2`) | PASS | `5/5` exact match (`288` tokens) |
| `32K` NIAH | PASS | `29,058` prompt tokens, needle `BLUE-FALCON-9432` |
| `60K` NIAH | PASS | `54,060` prompt tokens, needle `AMBER-ORCHID-6081` |
| Multi-slot soak | PASS | `16/16` PASS (`5.1s` wall) |
| `prefill_cancel_sync_test` | PASS | `cancel_should_stop`, `abort_chunk_execute` |
| `--lora` | PASS | CLI supported |

## 6. Full `--profile qualify` Cold ABBA (`8192` ctx, `c=1,4,8`)

Protocol: `8192` ctx, `c=1,4,8`, `reps=3`, `max_tokens=256`, `--calibrate-prompts`, `thinking=off`, `T=0`, cold `A1 -> B1 -> B2 -> A2` (`stock: true`).

### 6.1 8K Prefill (per-stream tok/s — `12/12` `sep_up=true`)

| Concurrency | Workload | `A1 / A2` (`fe4aa1ed8`) | `B1 / B2` (`98c56e3f8`) | Delta | Strictly Separated |
| --- | --- | ---: | ---: | ---: | --- |
| `c=1` | `prose` | `4316.9 / 4298.7` | `4456.5 / 4454.6` | `+3.43%` | `sep_up=true` |
| `c=1` | `code` | `4278.4 / 4269.6` | `4408.6 / 4452.6` | `+3.66%` | `sep_up=true` |
| `c=1` | `conv` | `4341.3 / 4288.0` | `4475.2 / 4407.8` | `+2.94%` | `sep_up=true` |
| `c=1` | `structured` | `4295.7 / 4283.0` | `4347.9 / 4399.7` | `+1.97%` | `sep_up=true` |
| `c=4` | `prose` | `1088.5 / 1078.1` | `1117.5 / 1110.3` | `+2.83%` | `sep_up=true` |
| `c=4` | `code` | `1084.3 / 1073.3` | `1117.3 / 1117.2` | `+3.56%` | `sep_up=true` |
| `c=4` | `conv` | `1081.9 / 1082.5` | `1118.1 / 1114.5` | `+3.15%` | `sep_up=true` |
| `c=4` | `structured` | `1077.9 / 1072.6` | `1099.0 / 1100.4` | `+2.27%` | `sep_up=true` |
| `c=8` | `prose` | `542.2 / 537.1` | `558.2 / 557.5` | `+3.37%` | `sep_up=true` |
| `c=8` | `code` | `541.4 / 539.4` | `557.8 / 559.6` | `+3.39%` | `sep_up=true` |
| `c=8` | `conv` | `541.3 / 540.9` | `557.5 / 554.7` | `+2.77%` | `sep_up=true` |
| `c=8` | `structured` | `537.3 / 538.6` | `557.4 / 557.0` | `+3.58%` | `sep_up=true` |

### 6.2 8K Decode (tok/s — `c=1` neutral, `c=8` `4/4` `sep_up=true`)

| Concurrency | Workload | `A1 / A2` (`fe4aa1ed8`) | `B1 / B2` (`98c56e3f8`) | Delta | Strictly Separated |
| --- | --- | ---: | ---: | ---: | --- |
| `c=1` | `prose` | `105.38 / 105.19` | `104.86 / 105.30` | `-0.20%` | neutral |
| `c=1` | `code` | `124.12 / 123.62` | `121.71 / 124.56` | `-0.59%` | neutral |
| `c=1` | `conv` | `100.42 / 98.73` | `101.57 / 101.01` | `+1.72%` | neutral |
| `c=1` | `structured` | `164.24 / 164.47` | `159.92 / 164.39` | `-1.34%` | neutral |
| `c=8` | `prose` | `95.29 / 94.62` | `97.27 / 97.39` | `+2.50%` | `sep_up=true` |
| `c=8` | `code` | `96.74 / 96.56` | `99.44 / 99.28` | `+2.80%` | `sep_up=true` |
| `c=8` | `conv` | `96.35 / 96.17` | `97.56 / 97.49` | `+1.31%` | `sep_up=true` |
| `c=8` | `structured` | `95.27 / 95.35` | `97.51 / 97.38` | `+2.24%` | `sep_up=true` |

### 6.3 `c=4` 8K Decode & Caveat Disclosure

- `c=4` `structured` decode: `102.88 / 102.74 -> 103.61 / 104.00` (`+0.97%`, `sep_up=true`).
- **Caveat Disclosure:** On `c=4` `prose`, `code`, and `conv`, `median_agg_decode_tok_s` exhibited a symmetric early-completion batch-overlap artifact across both arms (`B1 code 240.68`, `A2 conv 209.49`, `A2 prose 122.12`). Clean decode behavior is established by `c=1` (neutral, expected for a prefill-only kernel) and `c=8` (`4/4` `sep_up=true`, `+1.31%..+2.80%`).
