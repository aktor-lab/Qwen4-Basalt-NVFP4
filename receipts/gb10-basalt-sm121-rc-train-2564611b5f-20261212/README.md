# DGX Spark GB10 (`sm_121`) Basalt 5-Commit RC Train Qualification (`2564611b5f` vs `642ef8f63e`) — **KEEP**

- **Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Prior-art credit:** Upstream `jesdga95/basalt` + `aktor-lab/basalt` `qwen4-nvfp4-gb10` (`642ef8f63ec817258c530940e37c7729fa8e7b0f`)
- **Public Engine Branch & Commit:** `aktor-lab/basalt` `qwen4-nvfp4-gb10` @ **`2564611b5fa9e4c3aecd01e406f494932b97f44e`** (5-commit linear stack atop `642ef8f63ec817258c530940e37c7729fa8e7b0f`):
  1. `f40aadb42` — `qwen4exp/attn: lock v1_g8_vote_2buf as single sm_121 G<=8 fast path`
  2. `5bad3376b` — `gdn_prompt_bf16(sm_121): lock cooperative 2-stage key-head-swizzled recurrence as single fast path`
  3. `4619c2d8c` — `qwen4exp/prefill: sm_121 gr_up_mix_kernel<RT> 128x32 ST=3 vec4 streaming + hoisted 4-stream ILP`
  4. `df4d1172a` — `qwen4exp(sm_121): default df2_solo_policy=0 on GB10 for measured DF2 + suffix verify depth`
  5. `2564611b5` — `kernels/q6k_mmvq: lock exact all-K regfold half-SMEM + nb<=4 half-SMEM fast path on sm_121`
- **Hardware:** NVIDIA DGX Spark GB10 121 GiB (`sm_121a`)
- **Live SM Clock & Power Telemetry Disclosure (`stock: false`):**
  - Although `nvidia-smi --query-gpu=clocks.max.sm` reports `3,003 MHz`, live 500 ms active sampling across all 4 ABBA legs and soak/NIAH observed SM clocks capped at **2,184 MHz median / 2,190 MHz max** (`~2,200 MHz` limit), active median power **40.18–40.76 W** (peak **45.93–47.76 W**), and max temperature **76–80 °C**. Disclosed explicitly as **`stock: false`**.
- **Pinned Assets:**
  - Pack B-Q6K: `Qwen4-35B-A3B-NVFP4.basalt` — SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`
  - Expert profile: `configs/profiles/qwen4exp-40x256.prof` — SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`
- **Verdict:** **KEEP** (all qualification gates PASS; `stock: false` `~2,200 MHz` clock limit disclosed)

---

## 1. Tier-0 `ptxas -v` Register & Stack Audit
- Scoped modified entry functions (`gdn_chunk_coop_kernel`, `prompt_attn_warp`, `gr_up_mix_kernel`, `native_q6k_mma`, `native_q80_mma`): **`52` ptxas records checked, `0` register spills, `0 B` stack frame, `max_smem_bytes=16896 <= 101376`, `0` violations**.

## 2. Exact Greedy Token-ID Identity
- Verified across 4 workloads (`prose`, `code`, `conv`, `structured`), `temperature=0.0`, `seed=42`, `128` completion tokens each, comparing both UTF-8 SHA-256 and `/tokenize` token-ID sequences:
  - `cand --spec 0` vs `base --spec 0`: **4/4 exact greedy token-ID identity** (`128/128` tokens each)
  - `cand --spec 8 --drafter dflash2-nvfp4` vs `base --spec 8 --drafter dflash2-nvfp4`: **4/4 exact greedy token-ID identity** (`128/128` tokens each)
  - `cand --spec 8 --drafter dflash2-nvfp4` vs `cand --spec 0`: **4/4 exact greedy token-ID identity** (`128/128` tokens each)
- **Result:** **12/12 exact greedy token-ID identity** (no full-vocab logits were dumped in this qualification run).

## 3. Cold ABBA (`A1 -> B1 -> B2 -> A2`, `--spec 8 --drafter dflash2-nvfp4`, `--kv int8`)
Fresh server per leg (`reps=3`, `max-tokens=256`, `temperature=0.0`, `--calibrate-prompts`, `stock: false` `2,184–2,190 MHz` live SM clock cap). Per-workload `prose`, `code`, `conv`, and `structured` results:

| Context | Conc | Workload | Stream Decode A -> B (tok/s) | Decode Delta | Sep | Prefill A -> B (tok/s) | Prefill Delta | Sep | TTFT A -> B (s) | TTFT Delta |
|---:|---:|---|---:|---:|:---:|---:|---:|:---:|---:|---:|
| 4096 | 1 | `prose` | 99.62 -> 109.31 | **+9.73%** | Yes | 3745.1 -> 3819.1 | **+1.98%** | Yes | 1.105 -> 1.083 | **-1.95%** |
| 4096 | 1 | `code` | 130.69 -> 139.28 | **+6.57%** | Yes | 3755.8 -> 3818.2 | **+1.66%** | Yes | 1.104 -> 1.086 | **-1.63%** |
| 4096 | 1 | `conv` | 95.19 -> 104.28 | **+9.55%** | Yes | 3756.8 -> 3825.4 | **+1.82%** | Yes | 1.113 -> 1.093 | **-1.80%** |
| 4096 | 1 | `structured` | 113.06 -> 116.63 | **+3.16%** | Yes | 3760.8 -> 3837.1 | **+2.03%** | Yes | 1.106 -> 1.083 | **-1.99%** |
| 8192 | 1 | `prose` | 91.94 -> 105.64 | **+14.91%** | Yes | 4161.5 -> 4222.9 | **+1.48%** | Yes | 1.980 -> 1.951 | **-1.47%** |
| 8192 | 1 | `code` | 121.69 -> 123.28 | **+1.31%** | Yes | 4142.4 -> 4244.8 | **+2.47%** | Yes | 1.992 -> 1.944 | **-2.41%** |
| 8192 | 1 | `conv` | 90.78 -> 100.09 | **+10.26%** | Yes | 4133.6 -> 4252.9 | **+2.89%** | Yes | 2.005 -> 1.948 | **-2.82%** |
| 8192 | 1 | `structured` | 158.88 -> 158.96 | **+0.05%** | No | 4147.6 -> 4242.4 | **+2.28%** | Yes | 1.978 -> 1.934 | **-2.22%** |
| 4096 | 4 | `prose` | 55.00 -> 55.53 | **+0.97%** | Yes | 951.0 -> 969.2 | **+1.91%** | Yes | 4.349 -> 4.268 | **-1.87%** |
| 4096 | 4 | `code` | 62.80 -> 60.85 | -3.10% | No | 948.4 -> 1037.7 | **+9.42%** | Yes | 4.372 -> 4.056 | **-7.23%** |
| 4096 | 4 | `conv` | 53.39 -> 53.57 | +0.34% | No | 950.5 -> 968.4 | **+1.88%** | Yes | 4.399 -> 4.317 | **-1.84%** |
| 4096 | 4 | `structured` | 58.17 -> 65.06 | **+11.83%** | Yes | 1165.4 -> 964.4 | -17.25% | No | 3.870 -> 4.310 | +11.40% |
| 4096 | 8 | `prose` | 31.75 -> 31.65 | -0.30% | No | 477.5 -> 484.4 | **+1.45%** | Yes | 8.662 -> 8.538 | **-1.43%** |
| 4096 | 8 | `code` | 32.74 -> 32.81 | +0.21% | No | 476.5 -> 483.9 | **+1.56%** | Yes | 8.701 -> 8.566 | **-1.55%** |
| 4096 | 8 | `conv` | 31.89 -> 32.16 | +0.85% | No | 475.2 -> 486.4 | **+2.34%** | Yes | 8.799 -> 8.596 | **-2.30%** |
| 4096 | 8 | `structured` | 31.80 -> 31.82 | +0.06% | No | 478.6 -> 485.4 | **+1.41%** | Yes | 8.685 -> 8.564 | **-1.40%** |

**Disclosed non-separated `c=4` jitter:**
- `4K c=4 code` stream decode (`-3.10%`, `62.80 -> 60.85 tok/s`) and `4K c=4 structured` prefill (`-17.25%`, `1165.4 -> 964.4 tok/s`, TTFT `+11.40%`) are **non-separated** single-leg jitter cells (A/B intervals overlap) and are explicitly disclosed rather than hidden behind a composite mean.
- `4K c=8` decode is flat (`-0.30%` to `+0.85%`, `0/4` separated), while `4K c=8` prefill improves `+1.41%` to `+2.34%` (`4/4` separated).

## 4. Long-Context NIAH & Soak (`--max-context 65536 --kv int8 --spec 8 --drafter dflash2-nvfp4`)
- **`niah_32k`** (`27,571` prompt tokens): exact passkey `'749281'` retrieved (**PASS**, `22.11 s`)
- **`niah_60k`** (`53,821` prompt tokens): exact passkey `'385914'` retrieved (**PASS**, `12.34 s`)
- **20-request mixed soak** (12 sequential + 2× `c=4` bursts): **20/20 HTTP 200**, min `MemAvailable` **57.02 GiB** (**PASS**)

## 5. Regression Checks
- **`prefill_cancel_sync_test`:** **PASS** (`rc=0`)
- **`--lora`** (load-time PEFT adapter): **PASS** (HTTP 200, 57 tokens, coherent output)
- **Opt-in `--kv nvfp4` (`--spec 8 --drafter dflash2-nvfp4`):** **PASS** (`c=1` HTTP 200 + `c=4` 4/4 HTTP 200)
