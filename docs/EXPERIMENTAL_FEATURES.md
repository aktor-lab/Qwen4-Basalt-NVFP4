# Experimental Features & Workload Routing Guide

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)**

Back to [`README.md`](../README.md) · [`MANUAL_INSTALL.md`](MANUAL_INSTALL.md) · [`BENCHMARKS.md`](../BENCHMARKS.md) · [`tools/README.md`](../tools/README.md)

Every default recipe in this repository runs clean, unmodified base `Qwen4-35B-A3B` (`KL = 0.0`, zero extra adapter downloads). All experimental options documented below are **strictly opt-in** (except `--ple-io auto` selecting host RAM staging on `>= 64 GB` RAM `sm_120` hosts, which is bit-exact).

---

## Workload-Routing Summary

| Feature / Flag | Default | What it does | Measured effect | When to enable vs keep OFF |
|---|---|---|---|---|
| **Looped Qwen4-35B** (`--looped` / `--loop-adapter alesha-v3` / `--loop-passes 1\|2\|3`, `--loop-cd-omega 0.0`) | `OFF` | Runs core layers `12..27` twice per token (`40 -> 56` effective layers without bigger weights; [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT) | `27/30` (`90.0%`) vs `83.3%` AIME 2026 at `-18.1%` completion tokens on GB10; `+5.45 pp` on PRO 6000; `~0.72–0.79x` raw tok/s (`77.3%` DFlash2 acceptance); `~173 MiB/session` KV | **Enable** for standalone hard math & coding. **Keep OFF** with `wolfiesch-omp-v3` (`--lora omp`, layer collision) or inside Cortheon v2.11 (`T=1` beats `T=2`). Keep `--loop-cd-omega 0.0` (`Proofs25`: `44% -> 24%` at `omega=0.15`). |
| **LoopCD Thinking Wrap Guard** (`--loopcd-mode wrap`) | `OFF` | Zero-weight inference-time repetition detector (Basalt Patch `0001`, `serve/loopcd.py`) that emits `</think>` at a safe boundary if reasoning repeats verbatim thought loops | Saves `-7k` to `-18k` wasted tokens on real loops; `0` false wraps; DFlash2-safe; `KL = 0.0` when `OFF` | **Enable** on long reasoning or agent runs (standalone or paired with `--looped` / `--lora`). **Keep OFF** for strict unmodified base benchmarks. |
| **Optional Harness LoRA Adapters** (`--lora omp` / `--lora hermes` / `<owner/repo>[:scale]`) | `OFF` | Load-time PEFT merge (`Q6_K -> Q8_0`, `0%` decode overhead, `KL = 0.0` when `OFF`) | `wolfiesch-omp-v3` (`--lora omp`): `+16.67 pp` & `2.02x` speedup inside OMP; `harness-hub-hermes` (`--lora hermes`): Hermes Agent adaptation | **Enable `--lora omp`** only for OMP & coding; **keep OFF** for pure math/ILP/reasoning (`-57%` brevity regresses solves), with `--looped` (layer collision), or inside Cortheon. |
| **Cortheon v2.11.0 Companion Orchestrator** ([`Maxrio9/loopcd-cortheon`](https://github.com/Maxrio9/loopcd-cortheon), MIT, external proxy) | `OFF` (external) | Multi-candidate coding + verification/repair proxy wrapping Basalt's OpenAI API, hardware-gated (`c4 >= 400 tok/s`) with automatic `direct` routing on non-coding tasks | `60/71` (`84.51%`) overall | **Enable** on fast GPUs (`c4 >= 400 tok/s`) for hard coding; always run Basalt at `T=1` (no `--looped`) and zero `--lora`. **Keep OFF** below `c4 = 400 tok/s`. |
| **GB10 NVFP4 KV + TC `verify_attn`** (`--tier spark --kv nvfp4`) | `--kv int8` | Switches GB10 (`98c56e3f8`) KV cache to NVFP4 with Tensor-Core `verify_attn` + 1-exchange FWHT-256 | `code +3.01%`, `conv +20.50%`, `structured +27.48%` at `c=1` (`2,200 MHz` cap); NIAH `4,216` tok & `256/256` soak PASS | **Enable** for single-slot `c=1` on GB10 ([receipt](../receipts/gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md)). **Keep `--kv int8`** for `c=8`/`c=64` batches or bit-exact parity. |
| **GB10 Tier-B1 Fast-Lossy Prefill** (`-- --exp prefill_p2=1` / `prefill_l2_strip=1`) | `OFF=0` | `prefill_p2=1`: W8A8 INT8 TC + BF16 prefill; `prefill_l2_strip=1`: `Tc=128` L2-resident HC strip prefill (`qwen4-nvfp4-gb10`) | `prefill_p2=1`: `4K +33.73%`, `8K +30.23%`, `32K +14.93%` (`upper95_kl = 0.000020`); `prefill_l2_strip=1`: `4K +3.00%`, `8K +1.95%` (`max_kl = 0.005784`) | **Enable** for prompt-heavy GB10 workloads ([B1 receipt](../receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md) · [`2564611b5f` P2](../receipts/gb10-basalt-2564611b5f-prefill-p2-20261213/README.md)). **Keep OFF** under `--deterministic-parity` (refused with `rc=2`). |
| **GB10 Tier-B2 Scaled GDN State** (`-- --exp gdn_state_dtype=fp16_scaled` / `fp8_scaled`) | Exact `FP32` | Compresses GDN recurrent state for batched GB10 serving | `fp16_scaled` (`c>=8`): `+5.27%..+23.90%` (`KL 0.0160/0.0212`), `c=1` code `-5.96%`; `fp8_scaled` (`c>=64`): `+32.88%` stream / `-900 MiB` (`KL 0.0262/0.0368`, `prose_long` PPL `1.0580`), `c=1` prose `-20.84%` | **Enable** only at `c>=8` (`fp16_scaled`) or `c>=64` (`fp8_scaled`). **Keep OFF** for `c=1` or strict parity ([fp16s](../receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md) · [fp8s](../receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)). |
| **PLE Table in Host RAM & Runtime Toggles** (`--ple-io auto\|ram\|direct`, `-- --vram-elastic`, `-- --suffix-draft 0`) | `auto` (`ram` on `>=64 GB` RAM `sm_120`); `vram-elastic` `OFF`; `suffix-draft 3` `ON` across all 5 tiers (`sm_120` & `sm_121`) | `--ple-io ram` stages the `~20.3 GiB` PLE table in THP host RAM; `-- --vram-elastic` opts in to manual HTTP VRAM resize on `spark`; `-- --suffix-draft 0` disables the default hybrid suffix drafter | `--ple-io ram`: bit-exact `+1.85%..+4.92%` decode on PRO 6000; `--suffix-draft 3`: `KL = 0.0`, `+10.10%` `code_edit_short` / `+7.73%` `rag_verbatim` on `sm_120` (`c=8` ABBA non-regressing, `64/64` soak PASS), `+6.15%..+13.24%` on `sm_121` | Keep `--ple-io auto` (`direct` on `<64 GB` RAM). Opt in `-- --vram-elastic` only if manually resizing `spark` VRAM; keep `suffix-draft 3` ON unless matching baseline (`--suffix-draft 0`). |

---

## 1. Looped Qwen4-35B (`--looped` / `--loop-adapter` / `--loop-passes` / `--loop-cd-omega`)

**What it does:** Instead of adding weights to disk or VRAM checkpoints, Basalt runs transformer core layers `12..27` twice per generated token (`T=2` recurrent passes, expanding `40 -> 56` effective layers using a small `51.3 MB` MIT gated-workspace checkpoint and `1.2 KB` `.json` sidecar).

**Measured effect:**
- **GB10 (`T=2, omega=0.0`):** lifts `AIME 2026` accuracy from `83.3% -> 90.0%` (`27/30`) at `-18.1%` completion tokens.
- **PRO 6000 (`T=2, omega=0.0`):** `+5.45 pp` overall.
- **Throughput & KV trade-off:** `~0.72–0.79x` raw per-token decode rate (`77.3%` DFlash2 acceptance) and `~173 MiB/session` of extra KV cache.

**When to enable vs keep OFF:**
- **Enable** (`--looped`) for standalone hard math and coding problems where deeper single-model reasoning pays off.
- **Keep OFF** when running `wolfiesch-omp-v3` (`--lora omp`) because both adapt overlapping core layers (layer collision), and keep OFF (`T=1`) inside Cortheon v2.11 where multi-candidate search beats `T=2`.

> [!WARNING]
> **`--loop-cd-omega` defaults strictly to `0.0` (`OFF`):** untrained non-zero `omega` regresses adversarial flaw-checking (`Proofs25`: **`44% -> 24%`** at `omega=0.15`), whereas `T=2 (omega=0.0)` lifts `AIME 2026` **`83.3% -> 90.0%`** at **`-18.1%`** completion tokens (`0.79x` per-token rate, **`77.3%`** DFlash2 acceptance). Leave `--loop-cd-omega` at `0.0` (`OFF`) unless evaluating a checkpoint trained specifically with LoopCD-Hidden.

### CLI Flags, Pinned Digests & Examples

```bash
# Default (off — clean base model, no extra download, no LoopCD wrap guard)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt

# Opt-in Track B Looped Qwen4 preset alesha-v3 (T=2, --loop-cd-omega 0.0 OFF)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --looped

# Opt-in Looped Qwen4 (T=2, omega=0.0) paired with Patch 0001 DFlash2-safe LoopCD wrap guard
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --looped --loopcd-mode wrap

# Custom pass count (1|2|3), custom HF repo[:file], or local checkpoint
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --looped --loop-passes 3
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --loop-adapter owner/looped-repo:ckpt.safetensors --loop-passes 2
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --loop-adapter ./my-loop/ckpt_best.safetensors

# Optional: pre-stage during install and emit the launch command with --looped / --loopcd-mode wrap wired in
./scripts/install.sh --download-weights --looped --loopcd-mode wrap
```

| Flag | Target / Upstream Source | Pinned Revision & Notes |
|---|---|---|
| *(omitted / `--no-looped` / `--loop-adapter off`)* | Base `Qwen4-35B-A3B` | Default; `0` extra download, unmodified base behavior |
| `--looped` / `--loop-adapter alesha-v3` | [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (**Jason Titus**, MIT) | Revision `1574631bdf25566d969a65292cc41234da4228c8`: `ckpt_best_alesha_v3.safetensors` (`51,253,688` B, SHA-256 `81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130`) + `ckpt_best_alesha_v3.json` (`1,236` B, SHA-256 `a740d572cac82ce4b3f6e9fdbbdc339d77dbae97527adc29b222ba48a49f4de0`). Defaults to `--loop-passes 2` (`T=2`), `--loop-cd-omega 0.0` (`OFF`). |
| `--loop-adapter <owner/repo>[:file.safetensors]` | Any Hugging Face looped repo + `.json` sidecar | Cached into `<weights-dir>/loops/`; defaults filename to `ckpt_best.safetensors` + `ckpt_best.json` unless `:<file>` is passed |
| `--loop-passes 1\|2\|3` | Core pass count `T` | Defaults to `2` when `--looped` / `--loop-adapter` is set |
| `--loop-cd-omega <float>` / `--loop-cd-ref prev\|first` | LoopCD-Hidden latent extrapolation | Default `0.0` (`OFF`); keep `0.0` unless evaluating a LoopCD-Hidden trained checkpoint |

**Cache, capability guards & engine pins:** [`tools/loop_resolve.py`](../tools/loop_resolve.py) validates binary `.safetensors` headers/payloads and required `.json` sidecars (rejecting empty files, HTML error pages, Git LFS pointers, and SHA-256 mismatches for `alesha-v3`), honors `QWEN4_LOOPED`, `QWEN4_LOOP_ADAPTER`, `QWEN4_LOOP_PASSES`, `QWEN4_LOOP_CD_OMEGA`, `QWEN4_LOOP_CD_REF`, and `QWEN4_LOOP_CACHE_DIR`, and leaves raw `-- --loop-...` passthrough intact. `tools/start.sh` checks `basalt --list-flags` before launching so older unpatched Basalt binaries fail fast with an actionable error. All 5 pinned `aktor-lab/basalt` branches (`fa5665091`, `eee32b19b`, `7b4773dbe`, `98c56e3f8`, `33fbafcc4`) now ship Track B opt-in support (`KL = 0.0` when `OFF`, dual-arch re-gated in [`receipts/blackwell-basalt-track-b-looped-qwen4-loopcd-20261213/README.md`](../receipts/blackwell-basalt-track-b-looped-qwen4-loopcd-20261213/README.md)) and the host-only Hybrid Suffix Drafter (`--suffix-draft 3` ON by default, `--suffix-draft 0` opt-out, `KL = 0.0`; [`receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md`](../receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md)).

---

## 2. LoopCD Thinking Wrap Guard (`--loopcd-mode wrap`)

**What it does:** A zero-weight inference-time repetition detector in Basalt Patch `0001` (`serve/loopcd.py`) that monitors generated reasoning tokens and cleanly injects `</think>` at a safe boundary if the model traps itself repeating verbatim thought loops.

**Measured effect:** Saves **`-7k` to `-18k`** wasted tokens on real degenerate loops with **`0` false wraps**, full **DFlash2 compatibility**, and **`KL = 0.0` when `OFF`**. Runs standalone on unlooped base `Qwen4-35B-A3B`, paired with `--lora`, or paired alongside `--looped`.

```bash
# Standalone Patch 0001 LoopCD wrap guard on unlooped base Qwen4-35B-A3B
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --loopcd-mode wrap

# Paired with --lora omp (keep --looped OFF when using --lora omp)
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora omp --loopcd-mode wrap

# Pre-stage launch command during install
./scripts/install.sh --download-weights --loopcd-mode wrap
```

Honor `QWEN4_LOOPCD_MODE=wrap|off` and raw `-- --loopcd-mode ...` passthrough; `tools/start.sh` checks `basalt serve --help` for `--loopcd-mode` before launch so unpatched binaries fail fast.

---

## 3. Optional Harness LoRA Adapters (`--lora`)

**What it does:** Merges PEFT LoRA weights into dense projections at model load time (`Q6_K -> Q8_0` dense promotion, **`0%` decode overhead**, **`KL = 0.0` when `OFF`**, verified `GREEDY IDENTICAL` across `--spec 0` vs `--spec 8` with `71.26%–72.67%` DFlash2 acceptance — see [dual-arch gate receipt](../receipts/blackwell-basalt-load-time-lora-20261211/README.md) and [OMP eval summary](../receipts/rtxpro6000-basalt-lora-omp-eval-summary-20261211/README.md)).

**Workload routing & caveats:**
- **`--lora omp` ([`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora), `wolfiesch`, Apache-2.0):** Enables `wolfiesch-omp-v3`. Wins big inside OMP & coding (`+16.67 pp` accuracy lift and `2.02x` speedup inside OMP). **Keep OFF** for pure math, ILP, or open-ended reasoning (its `-57%` brevity regresses multi-step solves), with `--looped` (overlapping layer collision), or inside Cortheon v2.11.
- **`--lora hermes` ([`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview), `harness-hub`, Apache-2.0):** Opt-in Hermes Agent adaptation / latency reduction.

```bash
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora omp
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora hermes
./tools/start.sh --tier 32gb-5090 --basalt-bin ./bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --lora omp:0.8 --loopcd-mode wrap
```

See also [`MANUAL_INSTALL.md#optional-harness-lora-adapters`](MANUAL_INSTALL.md#optional-harness-lora-adapters).

---

## 4. Cortheon v2.11.0 Companion Orchestrator (`loopcd-cortheon`)

**What it does:** An optional external OpenAI-compatible proxy ([`Maxrio9/loopcd-cortheon`](https://github.com/Maxrio9/loopcd-cortheon), MIT) running in front of Basalt's `serve` endpoint. On hard coding tasks it runs multi-candidate generation plus verification/repair, while automatically routing non-coding prompts via `direct` pass-through.

**Measured effect & routing rules:**
- **`60/71` (`84.51%`)** overall.
- **Hardware gate (`c4 >= 400 tok/s`):** Keep OFF below `c4 = 400 tok/s`.
- **Basalt pairing:** Always launch Basalt at **`T=1` (keep `--looped` OFF)** and **zero `--lora`** (`--lora off` / omitted).

---

## 5. GB10 & PLE Launch Toggles (`tools/start.sh`)

All toggles below are wired in [`tools/start.sh`](../tools/start.sh) (note: `tools/start.sh` automatically merges `--exp` CSV flags from `-- --exp ...` with tier defaults):

| Option / Pass-Through | Default | Details & Trade-offs |
|---|---|---|
| `--tier spark --kv nvfp4` | `--kv int8` | Opt-in NVFP4 KV cache + upstream `jesdga95/basalt` Tensor-Core `verify_attn` + 1-exchange FWHT-256 on GB10 (`98c56e3f8`, single-slot `--max-running 1`). Gains `code +3.01%`, `conv +20.50%`, `structured +27.48%` at `2,200 MHz` cap (`NIAH 4,216` tok, `256/256` soak PASS; [receipt](../receipts/gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md)). Keep `--kv int8` for `c=8`/`c=64` batches or bit-exact parity. |
| `-- --exp prefill_p2=1` / `prefill_l2_strip=1` | `OFF=0` | Tier-B1 fast-lossy GB10 prefill (never default, refused with `rc=2` under `--deterministic-parity`). `prefill_p2=1` (W8A8 INT8 TC + BF16 prefill): `4K +33.73%`, `8K +30.23%`, `32K +14.93%` (`upper95_kl = 0.000020`). `prefill_l2_strip=1`: `4K +3.00%`, `8K +1.95%` (`max_kl = 0.005784`). See [B1 receipt](../receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md) & [`2564611b5f` P2](../receipts/gb10-basalt-2564611b5f-prefill-p2-20261213/README.md). |
| `-- --exp gdn_state_dtype=fp16_scaled` / `fp8_scaled` | Exact `FP32` | Tier-B2 compressed GDN recurrent state for batched GB10 serving only. `fp16_scaled` (`c>=8` only; not for `c=1`): `+5.27%..+23.90%`, `KL 0.0160 / up95 0.0212` ([fp16s](../receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)). `fp8_scaled` (`c>=64` only; not for `c<64`): `+32.88%` stream / `-900 MiB`, `KL 0.0262 / up95 0.0368`, `prose_long` PPL `1.0580` ([fp8s](../receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)). |
| `--ple-io auto\|ram\|direct\|mapped` | `auto` | On discrete `sm_120` tiers, `auto` selects `ram` when host `MemTotal >= 60 GiB` (stages `~20.3 GiB` PLE table in THP host RAM, bit-exact `+1.85%..+4.92%` decode on PRO 6000, [receipt](../receipts/rtxpro6000-callita-ple-io-ram-4e74c440-20261205/RESULTS.md)), else `direct`; `spark` always uses `mapped`. Env: `QWEN4_PLE_IO`. |
| `-- --vram-elastic` | `OFF` | Opt in to manual HTTP VRAM resize on `--tier spark` (Elastic KV stays enabled by default). |
| `-- --suffix-draft 0` | `3` across all 5 tiers (`sm_120` & `sm_121`) | Disables the default hybrid suffix drafter alongside DFlash2 (`--suffix-draft 3`: `KL = 0.0`, `+10.10%` `code_edit_short`, `+7.73%` `rag_verbatim`, `c=8` ABBA non-regressing, `64/64` multi-slot soak PASS on `sm_120` — [receipt](../receipts/sm120-basalt-hybrid-suffix-drafter-20261213/README.md); `+6.15%..+13.24%` on `sm_121`) when matching baseline. |

---

## 6. Upstream Credits & Equal Collaborators

- **Equal collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)** ([Aktor Lab](https://github.com/aktor-lab)), building on [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`CallitaCrushes/blackwell-builder-lab`](https://github.com/CallitaCrushes/blackwell-builder-lab).
- **Looped Qwen4 & LoopCD upstream authors and references (`--looped` / `--loopcd-mode wrap`):**
  - **`boernerpascal`** & **`woodsonl`** ([`jesdga95/basalt#1845`](https://github.com/jesdga95/basalt/pull/1845)) — shared looped adapter engine architecture & CUDA kernels in Basalt
  - **`florian862-art`** ([`jesdga95/basalt#1427`](https://github.com/jesdga95/basalt/pull/1427)) — LoopCD-Hidden latent extrapolation architecture (`--loop-cd-omega`, `--loop-cd-ref`)
  - **`ronald337k`** ([`ashhart/TensorFold#6324`](https://github.com/ashhart/TensorFold/pull/6324) & [`#6582`](https://github.com/ashhart/TensorFold/pull/6582)) — TensorFold looped adapter & LoopCD-Hidden implementation
  - **Jason Titus** ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), [`jasontitus/loopedqwen`](https://github.com/jasontitus/loopedqwen), MIT) — `alesha-v3` gated-workspace looped Qwen4-35B-A3B checkpoint
  - **Alexey** (`@superalesha` / [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)) — looped adapter methodology & checkpoint architecture (`alesha-v3`)
  - **Apple** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) & **EMNLP 2026** ([`arXiv:2609.24196`](https://arxiv.org/abs/2609.24196)) — underlying research foundations
- **Optional Harness LoRA adapters (`--lora`):**
  - **`wolfiesch`** ([`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora), Apache-2.0) — `--lora omp`
  - **`harness-hub`** ([`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview), Apache-2.0) — `--lora hermes`
