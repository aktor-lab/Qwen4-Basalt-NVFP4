# Basalt Load-Time PEFT `--lora` Empirical Gate Receipt (`sm_120a` & `sm_121a`)

**Co-authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal collaborators.

All 5 public `aktor-lab/basalt` release branches have passed the full empirical verification gate on both Blackwell desktop/workstation (`sm_120a`) and DGX Spark GB10 (`sm_121a`) targets with zero kernel regressions, bit-exact default-OFF parity (`KL = 0.0`), zero decode regression, and verified live load-time adapter merging + DFlash2 speculative decoding health.

---

## 1. Public `aktor-lab/basalt` Branches & Diff Scope

Each public branch sits strictly `+1` commit linearly atop its previous public `aktor-lab/basalt` HEAD (`15 files changed, 1641 insertions(+), 7 deletions(-)` per branch, `0` `.cu`/`.cuh` diffs).

| Public Branch (`aktor-lab/basalt`) | Previous Public Base SHA | Pinned `--lora` Head SHA | Diff Scope |
| --- | --- | --- | --- |
| [`qwen4-nvfp4-gb10`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-gb10) | `5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e` | [`1ed0b204991c2f5a1d1fc5d48c487e6f830e6ea5`](https://github.com/aktor-lab/basalt/commit/1ed0b204991c2f5a1d1fc5d48c487e6f830e6ea5) | `15 files (+1641 / -7)`, `0` `.cu`/`.cuh` |
| [`qwen4-nvfp4-pro6000`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-pro6000) | `ff35c2968fc6001c7f78494d72d6adc2927c03df` | [`39f8290bb010f451b53016e2ac9f0255d37f18b8`](https://github.com/aktor-lab/basalt/commit/39f8290bb010f451b53016e2ac9f0255d37f18b8) | `15 files (+1641 / -7)`, `0` `.cu`/`.cuh` |
| [`qwen4-nvfp4-rtx5090`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-rtx5090) | `c48d591075171755de8501f8126f1260a74cf00d` | [`e5b12041023bf725a956c4157eacf5cb49c5b543`](https://github.com/aktor-lab/basalt/commit/e5b12041023bf725a956c4157eacf5cb49c5b543) | `15 files (+1641 / -7)`, `0` `.cu`/`.cuh` |
| [`qwen4-nvfp4`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4) | `33a4465253044ca53b78a4356ece6e9754b04aea` | [`b0f65f3fc4237e49a6235b083ebeea40e2ff47d2`](https://github.com/aktor-lab/basalt/commit/b0f65f3fc4237e49a6235b083ebeea40e2ff47d2) | `15 files (+1641 / -7)`, `0` `.cu`/`.cuh` |
| [`qwen4-nvfp4-opt-candidates`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-opt-candidates) | `542f0a75a642fb2ecdc0be2644a92ce00ee856f2` | [`b1221a49f1bd7c6ae4505e91e0c71174af4cdc6a`](https://github.com/aktor-lab/basalt/commit/b1221a49f1bd7c6ae4505e91e0c71174af4cdc6a) | `15 files (+1641 / -7)`, `0` `.cu`/`.cuh` |

---

## 2. Pinned Hugging Face Adapter Presets

Both built-in optional presets (`--lora omp` and `--lora hermes`, default: off) were resolved via the Hugging Face Hub API and verified by SHA-256 checksum and byte size after download on both target testbenches.

| Preset | Repository | Pinned Commit SHA | File | Size (Bytes) | SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| `omp` | [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) | `06c6afa80e7f9954ed7d77d15aad0127a3293833` | `adapter_config.json` | `1,401` | `1ee1e5a961764ed8bc3341ad25535e32e2916e50a00c1aa94c92cfb6c6faf66f` |
| `omp` | [`wolfiesch/Qwen4-35B-A3B-omp-v3-lora`](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) | `06c6afa80e7f9954ed7d77d15aad0127a3293833` | `adapter_model.safetensors` | `76,755,200` | `e90db3faf59d24b3ec7c3433565d5aa57d094ef824d2ad34aafeed8246cf66f4` |
| `hermes` | [`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview) | `eec5d84dd91dd32648fc66e2ba278bee8dfd7f78` | `adapter_config.json` | `1,149` | `32d954b590bed16737ad0c864c4a4d0a830ffb4d98b692d7752ae4ed5d91df71` |
| `hermes` | [`harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview`](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview) | `eec5d84dd91dd32648fc66e2ba278bee8dfd7f78` | `adapter_model.safetensors` | `27,537,056` | `e947c220a6ca3068853fa54de714b3b2ef63275c4eff4dbbe2f9cfa4909be601` |

---

## 3. Hardware & Clock/Power Disclosures

- **`sm_120a` Testbench:** NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120a` / `120a-real`), `600.00 W` stock power limit.
- **`sm_121a` Testbench:** NVIDIA DGX Spark GB10 121 GiB (`sm_121a`), stock GPU clocks (`3,003 MHz` max; optional `2,200 MHz` clock lock service `inactive`), zero memory-guard breaches.

---

## 4. Gate (a): `ptxas` Kernel Resource & Compile Verification

| Architecture | Comparison | Base Kernels | Candidate / Recompiled Kernels | Property Diffs | Spill / Stack Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `sm_120a` | `qwen4-nvfp4-pro6000` (`39f8290b`) vs `ff35c2968fc6` | `8281` | `8281` (`normalized_kernel_set_equal=true`) | `0` | Spill stores `31628 -> 31628`, spill loads `73496 -> 73496`, stack `21176 -> 21176` B, max regs `255`, max smem `48128` B, violations `769 -> 769` |
| `sm_121a` | `qwen4-nvfp4-gb10` (`1ed0b204`) vs `5095a549dcfc` | `8592` | `0` recompiled `.cu` kernels | `0` | Base spill stores `37008`, spill loads `83100`, stack `20240` B (`765` pre-existing violations); recompiled max stack/spills `0` |

- All 4 `sm_120a` branches (`qwen4-nvfp4-pro6000`, `qwen4-nvfp4`, `qwen4-nvfp4-rtx5090`, `qwen4-nvfp4-opt-candidates`) compiled cleanly on `120a-real` and passed `qwen4exp_lora_test`, `--dry-run`, and `--list-flags`.
- `qwen4-nvfp4-gb10` (`1ed0b204`) compiled cleanly on `sm_121a` and passed `qwen4exp_lora_test`, `--dry-run`, and `--list-flags`.

---

## 5. Gate (b): Default-OFF (`--lora` Unset) Parity & Paired ABBA Throughput

### Logprob & Greedy Parity

| Target | Logprob Parity (`555` rows, `--spec 0 --kv fp16`) | Greedy Identity (`384` tok, `--kv int8`, `--spec 0`) | Greedy Identity (`384` tok, `--kv int8`, `--spec 8`) |
| --- | --- | --- | --- |
| `sm_120a` | `kl_mean=0.0`, `kl_max=0.0`, `max_abs_logit_diff=0.0`, `top1_match=1.0` | `GREEDY IDENTICAL` | `GREEDY IDENTICAL` |
| `sm_121a` | `kl_mean=0.0`, `kl_max=0.0`, `max_abs_logit_diff=0.0`, `top1_match=1.0` | `GREEDY IDENTICAL` | `GREEDY IDENTICAL` |

### Paired ABBA Decode & Prefill (`A = previous public HEAD`, `B = pinned --lora HEAD` default-OFF)

| Target | Decode `A1 / B1 / B2 / A2` (tok/s) | Decode Mean `A` vs `B` (Delta) | `ms/window` `A` vs `B` (Delta) | `passes/s` `A` vs `B` (Delta) | `pp16384` Engine tok/s `A` vs `B` (Delta) |
| --- | --- | --- | --- | --- | --- |
| `sm_120a` | `912.738 / 911.99 / 913.266 / 912.324` | `912.531` vs `912.628` (`+0.011%`) | `5.5496` vs `5.5505` (`+0.015%`) | `180.1925` vs `180.1635` (`-0.016%`) | `18488.2` vs `18674.2` (`+1.006%`) |
| `sm_121a` | `186.349 / 185.481 / 185.822 / 185.66` | `186.0045` vs `185.6515` (`-0.19%`; overlapping arms) | `27.3141` vs `27.3658` (`+0.19%`) | `36.611` vs `36.5415` (`-0.19%`) | `4229.285` vs `4234.105` (`+0.114%`) |

---

## 6. Gate (c): Live `--lora` Merge, Coherent Output & DFlash2 Health

| Target | Preset | Tensors Merged (`Q6_K -> Q8_0`) | Load Merge Time | Divergence & Coherency vs Base | Greedy `--spec 0` vs `--spec 8` | `bench` Decode & DFlash2 Acceptance |
| --- | --- | ---: | --- | --- | --- | --- |
| `sm_120a` | `omp` | `250` (`250`) | `3034.8 ms` (`serve`) / `2980.9 ms` (`bench`) | `3/3` coherent diverged | `GREEDY IDENTICAL (288 tokens)` | `900.87 tok/s`, `5.6797 ms/window`, `176.065 passes/s`, `72.37%` (`7560/10447`) |
| `sm_120a` | `hermes` | `40` (`40`) | `630.0 ms` (`serve`) / `592.4 ms` (`bench`) | `3/3` coherent diverged | `GREEDY IDENTICAL (288 tokens)` | `910.948 tok/s`, `5.5802 ms/window`, `179.204 passes/s`, `71.26%` (`7457/10464`) |
| `sm_121a` | `omp` | `250` (`250`) | `832.3 ms` | `3/3` coherent diverged | `GREEDY IDENTICAL (288 tokens)` | `180.542 tok/s`, `28.4739 ms/window`, `35.12 passes/s`, `72.67%` (`7539/10375`) |
| `sm_121a` | `hermes` | `40` (`40`) | `220.4 ms` | `3/3` coherent diverged | `GREEDY IDENTICAL (288 tokens)` | `186.596 tok/s`, `27.54 ms/window`, `36.311 passes/s`, `72.53%` (`7427/10240`) |
