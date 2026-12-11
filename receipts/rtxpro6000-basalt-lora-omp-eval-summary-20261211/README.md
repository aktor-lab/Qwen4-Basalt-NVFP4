# RTX PRO 6000 Blackwell — Matched-Harness `oh-my-pi` (`omp`) LoRA Evaluation Summary (`--lora omp`)

**Co-authors:** Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`) & Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`), equal collaborators.

**Upstream Credits:**
- **`wolfiesch`** — [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) (Apache-2.0, pinned commit `06c6afa80e7f9954ed7d77d15aad0127a3293833`; `--lora omp` preset)
- **`can1357/oh-my-pi`** — [`can1357/oh-my-pi`](https://github.com/can1357/oh-my-pi) (`omp/19.4.11` open-source CLI coding-agent harness)
- **`harness-hub`** — `40`-tensor OMP comparison LoRA arm (`omp_hh`)

> [!IMPORTANT]
> **Disclosure — Non-Public Evaluation Suite & Pre-Release Engine Build:**
> 1. **Non-public evaluation suite:** Results below come from an internal `240`-task deterministic coding/agentic evaluation suite (`17` compiled suites `n=170` + `3` task packs `n=70`, zero LLM judge; not a public benchmark release), executed end-to-end inside the real open-source `can1357/oh-my-pi` (`omp/19.4.11`) CLI coding-agent harness with its native system prompt (`14,100–14,559 B`) and built-in + MCP tools preserved.
> 2. **Pre-release engine build:** Measured on a pre-release `sm_120` Basalt load-time LoRA build (`313fdaf8482d`) serving Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`) on NVIDIA RTX PRO 6000 Blackwell 96 GB (`stock 600 W` power limit; `--kv int8`, `--ple-io ram`, `--resident-experts`, `--expert-cache 10240`, `--max-context 131072`, `--max-running 32`, `--spec 8 --drafter dflash2-nvfp4`, `--exp q80p_2048=1`, `--answer-room 8192`) rather than the later pinned public branch heads (`39f8290b` / `81ec9cc45`), using the same load-time PEFT weight-merge path (`250` promoted `Q6_K->Q8_0` tensors, `0` `.cu`/`.cuh` kernel diffs vs default-OFF; see [`blackwell-basalt-load-time-lora-20261211/README.md`](../blackwell-basalt-load-time-lora-20261211/README.md)).

---

## 1. Verified Adapter Artifact (`--lora omp`)

| Preset | Repository | Pinned Commit SHA | File | Size (Bytes) | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| `omp` | [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) | `06c6afa80e7f9954ed7d77d15aad0127a3293833` | `adapter_config.json` | `1,401` | `1ee1e5a961764ed8bc3341ad25535e32e2916e50a00c1aa94c92cfb6c6faf66f` |
| `omp` | [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) | `06c6afa80e7f9954ed7d77d15aad0127a3293833` | `adapter_model.safetensors` | `76,755,200` | `e90db3faf59d24b3ec7c3433565d5aa57d094ef824d2ad34aafeed8246cf66f4` |

---

## 2. Evaluation Protocol & Hardware Envelope

- **Hardware:** NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120`), `stock 600 W` power limit (`0 MHz` OC offset).
- **Engine & Weights:** Pre-release `sm_120` Basalt (`313fdaf8482d`) serving Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`, `46,176,596,756 B`, SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`) with `--kv int8 --ple-io ram --resident-experts --expert-cache 10240 --max-context 131072 --max-running 32 --spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1 --answer-room 8192`.
- **Harness:** `can1357/oh-my-pi` (`omp/19.4.11`), native system prompt (`14,100–14,559 B`), built-in + MCP tools preserved, `preserve_thinking=true` verified end-to-end.
- **Paired Sweep Parameters:** `n=240` paired tasks (`17` compiled suites `n=170` + `3` task packs `n=70`), `--effort xhigh`, `T=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `max_tokens=32768`, `concurrency=12`, `seed=20261221`, `inference_seed=1001`, `timeout=600s`, `max_tool_turns=20`, deterministic zero-LLM-judge grading.
- **Server Health:** `0` Basalt HTTP non-200 errors across all `720` sweep tasks (`3 × 240`) + `6` pre-sweep smoke checks.

---

## 3. Headline Paired Results (`n=240`)

| Arm | Adaptation / Load Merge | Solved (`n=240`) | Pass Rate (95% Wilson CI) | Mean Score | Δ vs `omp_base` (Exact McNemar `p`, 95% Boot CI) | Console Wall (Agg Tok/s) | Mean / Med Tok/Task | Tok/Solved | `FORMAT_ERROR` | `600s` Timeouts | Internal 32K Caps | Tool Calls | DFlash2 Accept % (Med Dec / E2E tok/s) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`omp_base`** | Unadapted base (`0` LoRA tensors) | `89/240` | `37.08%` `[31.22%, 43.35%]` | `0.3856` | — | `3,295.8 s` (`1,023.8`) | `14,059` / `5,392.5` | `37,911` | `123` | `16` | `12` | `724` | `74.71%` (`113.7` / `111.9`) |
| **`omp_hh`** | `40`-tensor OMP LoRA (`705.5 ms` merge) | `96/240` | `40.00%` `[34.01%, 46.31%]` | `0.4189` | `+2.92 pp` (`p=0.2810`, `[-1.67, +7.50]` pp) | `2,035.0 s` (`1,201.8`) | `10,190` / `4,014.0` | `25,476` | `133` | `0` | `8` | `631` | `73.51%` (`114.5` / `112.3`) |
| **`omp_wolfiesch`** | `--lora omp` (`wolfiesch/Qwen4-35B-A3B-omp-v3-lora:1.0`, `250` tensors, `3,114.6 ms` merge) | **`129/240`** | **`53.75%`** `[47.43%, 59.95%]` | **`0.5679`** | **`+16.67 pp`** (**`p=1.616e-07`**, `[+10.83, +22.92]` pp, `50` rescued / `10` regressed) | **`1,633.0 s`** (**`2.02x` faster**, `1,190.5`) | `8,100` / `3,493.5` | **`15,070`** (**`-60.2%`**) | **`79`** (`-35.8%`) | `1` | **`0`** | `848` | `69.78%` (`109.9` / `106.7`) |

- **Head-to-head LoRA comparison (`omp_wolfiesch` vs `omp_hh`):** **`+13.75 pp`** (`129/240` vs `96/240`, exact two-sided McNemar **`p=1.026e-07`**, 95% paired bootstrap CI `[+9.17, +18.75]` pp, `37` `omp_wolfiesch`-only / `4` `omp_hh`-only).

---

## 4. Six-Area Breakdown (`n=240`)

| Area | `n` | `omp_base` | `omp_hh` | `omp_wolfiesch` | Exact McNemar `omp_wolfiesch` vs `omp_base` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `calibration` | `30` | `3/30` (`10.0%`) | `5/30` (`16.7%`) | **`12/30` (`40.0%`)** | **`p=0.0225`** |
| `coding` | `40` | `7/40` (`17.5%`) | `10/40` (`25.0%`) | **`14/40` (`35.0%`)** | **`p=0.0156`** |
| `instruction` | `55` | `34/55` (`61.8%`) | `33/55` (`60.0%`) | `34/55` (`61.8%`) | `p=1.0000` |
| `long_context` | `20` | `0/20` (`0.0%`) | `0/20` (`0.0%`) | **`5/20` (`25.0%`)** | `p=0.0625` |
| `reasoning` | `40` | `6/40` (`15.0%`) | `9/40` (`22.5%`) | **`24/40` (`60.0%`)** | **`p=0.000534`** |
| `tool_use` | `55` | `39/55` (`70.9%`) | `39/55` (`70.9%`) | **`40/55` (`72.7%`)** | `p=1.0000` |

- Within `tool_use`, `omp_wolfiesch` was the only arm to pass tasks in the MCP `tool_recovery_sandbox` suite (**`2/10`** vs `0/10` on `omp_base` and `0/10` on `omp_hh`).

---

## 5. Key Mechanistic Findings & Caveats

1. **Persona/Format Rescue + Broad Capability Gains:** Out of `50` tasks rescued by `omp_wolfiesch` over `omp_base`, `41/50` (`82.0%`) eliminated markdown/prose `FORMAT_ERROR` wrappers induced by `omp`'s native persona (overall `FORMAT_ERROR` dropped `-35.8%`, `123 -> 79`), alongside genuine pass-rate gains in `reasoning` (`24/40` vs `6/40`), `coding` (`14/40` vs `7/40`), `calibration` (`12/30` vs `3/30`), `long_context` (`5/20` vs `0/20`), and MCP `tool_recovery_sandbox` (`2/10` vs `0/10`).
2. **Shared Multi-Turn Structural `FORMAT_ERROR` (`20/20`):** Two multi-turn instruction suites accounted for `20/20` identical structural `FORMAT_ERROR`s across all three arms when executed inside the agentic harness.
3. **DFlash2 Acceptance vs End-to-End Speed Trade-off:** `omp_wolfiesch` showed modestly lower DFlash2 draft acceptance (`69.78%` vs `74.71%` on `omp_base`), which slightly lowered per-token median decode speed (`113.7 -> 109.9 tok/s`, E2E `111.9 -> 106.7 tok/s`), yet **halved total wall time** (`1,633.0 s` vs `3,295.8 s`, **`2.02x` faster**) by cutting tokens per solved task by **`-60.2%`** (`37,911 -> 15,070`) and eliminating `15/16` `600s` timeouts (`16 -> 1`) and `12/12` internal 32K length caps (`12 -> 0`).
