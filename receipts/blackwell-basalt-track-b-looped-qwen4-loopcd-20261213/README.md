# Blackwell `sm_120a` & `sm_121a` Track B Qualification — Opt-In Looped Qwen4-35B, LoopCD Wrap Guard & `-Werror=dangling-else` Fix (`2026-12-13`)

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

**Verdict:** **PASS** across both `sm_120a` (NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB, `stock: true`, `600 W`) and `sm_121a` (NVIDIA DGX Spark GB10 121 GiB, `clock_cap_mhz: 2200`, `stock: false`).

## Scope & Promoted Public `aktor-lab/basalt` Commits

All 5 public `aktor-lab/basalt` tier branches ship Track B opt-in Looped Qwen4-35B (`--looped` / `--loop-adapter`, `--loop-passes`, `--loop-cd-omega` defaulting to `0.0`), the LoopCD thinking wrap guard (`--loopcd-mode wrap`, default `OFF`), and the `-Werror=dangling-else` `shared_expert_multi` fix. Default behavior is strictly `OFF` with bit-exact greedy parity (`KL = 0.0`) against the prior tier pins.

| Branch | Prior Pin | Promoted Public Commit | Short |
|---|---|---|---|
| `qwen4-nvfp4` | `5a3210f2c159cf1814d07ddfcd6aa14bf731cf70` | `6c202cb5c00e8676658b1584f62673922410bf6c` | `6c202cb5c` |
| `qwen4-nvfp4-rtx5090` | `0c1d4d027ba449efb225eff4cdb0f7bdd11a0983` | `9b6605badf642efe6375aea2ffdf31ec83ecae5d` | `9b6605bad` |
| `qwen4-nvfp4-pro6000` | `fd3d2da611b51adc68006ad2843ef64c93c68353` | `aea81cd946b49815072d89de038425ed4e150eee` | `aea81cd94` |
| `qwen4-nvfp4-gb10` | `2564611b5fa9e4c3aecd01e406f494932b97f44e` | `fe4aa1ed818998f41a5008480da34a49374e6ce2` | `fe4aa1ed8` |
| `qwen4-nvfp4-opt-candidates` | `2d37ba0277aa0c52ea6f52e8678771d45a6b1cf8` | `794160923ca0e5f7c57ede54980cdfcaaae14b7c` | `794160923` |

## Upstream & Community Credits

- **`boernerpascal`** & **`woodsonl`** ([`jesdga95/basalt#1845`](https://github.com/jesdga95/basalt/pull/1845)) — shared looped adapter engine architecture & CUDA kernels in Basalt
- **`florian862-art`** ([`jesdga95/basalt#1427`](https://github.com/jesdga95/basalt/pull/1427)) — LoopCD-Hidden latent extrapolation architecture (`--loop-cd-omega`, `--loop-cd-ref`)
- **`ronald337k`** ([`ashhart/TensorFold#6324`](https://github.com/ashhart/TensorFold/pull/6324) & [`#6582`](https://github.com/ashhart/TensorFold/pull/6582)) — TensorFold looped adapter & LoopCD-Hidden implementation
- **Jason Titus** ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT) — `alesha-v3` gated-workspace looped Qwen4-35B-A3B checkpoint
- **Alexey** (`@superalesha`) — looped adapter methodology & checkpoint architecture (`alesha-v3`)
- **Apple** ([`arXiv:2610.02185`](https://arxiv.org/abs/2610.02185)) & **EMNLP 2026** ([`arXiv:2609.24196`](https://arxiv.org/abs/2609.24196)) — underlying research foundations

## Pinned Artifacts & Binary SHA-256s

| Artifact | Arch / Scope | SHA-256 |
|---|---|---|
| Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`) | Shared | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Expert Profile (`qwen4exp-40x256.prof`) | Shared | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |
| Looped Adapter (`ckpt_best_alesha_v3.safetensors`) | Shared | `81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130` |
| Baseline `basalt` (`fd3d2da61`) | `sm_120a` (RTX PRO 6000) | `b24cdb574675b1410bbbdac9275facbb42097319a4e1757f6c651320668bb209` |
| Candidate `basalt` (`aea81cd94`) | `sm_120a` (RTX PRO 6000) | `24b082b8af4cf5b976997f78c04e68376fa7ba03c58a9e8276240a53dc70436c` |
| Candidate `basalt-bench` (`aea81cd94`) | `sm_120a` (RTX PRO 6000) | `fbe690c79c4ae3cdfae375172b61131c314847c38178e326491603a8e1730e6a` |
| `opt-candidates` `basalt` (`794160923`) | `sm_120a` (16 GB envelope) | `bd775e9a136bfa251fb2a09bb4696e7eb6b2bf5ecba39f23daa5a7588ef482cd` |
| Baseline `basalt` (`2564611b5`) | `sm_121a` (DGX Spark GB10) | `cc0d7c5e71d3727f03d406feb04c265a1b953b6c4194ce98f2b182cdcb962266` |
| Candidate `basalt` (`fe4aa1ed8`) | `sm_121a` (DGX Spark GB10) | `ec2fa161249484c3e64c526db2e3ce7c3afe6282ffa60cc76594ed8841af0b5a` |
| Candidate `basalt-bench` (`fe4aa1ed8`) | `sm_121a` (DGX Spark GB10) | `f4fba0ca530d5dd6cc0de980ec3928628e0f22ae255dfd306cc876bfee2294e3` |

---

## Part 1 — `sm_120a` (NVIDIA RTX PRO 6000 Blackwell 96 GB, Stock `600 W`)

- **Clock / Power Disclosure:** **Stock `600 W` (`stock: true`)**
- **Comparison:** `qwen4-nvfp4-pro6000` `aea81cd94` vs `fd3d2da61` (plus `qwen4-nvfp4-opt-candidates` `794160923` 16 GB reserve smoke)
- **Toolchain & Flags:** GCC `15.2.0` + CUDA `13.1.115` with `-DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CXX_FLAGS="-Werror=dangling-else" -DCMAKE_CUDA_FLAGS="-Xptxas=-v -Xcompiler=-Werror=dangling-else"`

### 1.1 Clean Build, `ptxas` Audit & Unit Tests

- **Build:** **PASS** (`fd3d2da61`, `aea81cd94` + tests, and `794160923` all built cleanly with `-Werror=dangling-else`).
- **`ptxas` Audit:** `0 B` spills and `0 B` stack in both `src/model/loop/kernels.cu` and `src/models/qwen4exp/kernels/shared_expert.cu` (`0` new spills / `0 B` new stack across `basalt`).
- **CTest (`6/6` PASS, `6.42s`):** `qwen4exp_loop_session_test` (`0.01s`), `dec_commit_parity_loop` (`5.16s`), `loop_schedule_test` (`0.00s`), `loop_checkpoint_test` (`0.02s`), `loop_kernels_parity` (`0.59s`), `prefill_cancel_sync_test` (`0.64s`).
- **`serve.tests.test_loopcd_thinking` (`2/2` PASS):** `test_long_cycle_and_reflect_fallback`, `test_short_cycle_warm_in_and_trigger`.

### 1.2 Default-OFF Exact Parity (`aea81cd94` vs `fd3d2da61`)

Verified at `temperature=0.0` with top-5 logprobs on both `--spec 0` and `--spec 8` (DFlash2):

| Workload | Tokens | `--spec 0` SHA-256 | `--spec 8` SHA-256 | KL vs `fd3d2da61` | Match |
|---|---:|---|---|---:|---|
| `prose` | 128 | `6a080f886ce2...` | `6a080f886ce2...` | `0.0` | **EXACT** |
| `code` | 128 | `c9c4a63a05c0...` | `c9c4a63a05c0...` | `0.0` | **EXACT** |
| `conv` | 128 | `5a8e74f85bb8...` | `5a8e74f85bb8...` | `0.0` | **EXACT** |
| `structured` | 69 | `0326e8f7328f...` | `0326e8f7328f...` | `0.0` | **EXACT** |

### 1.3 Paired ABBA Throughput (`8192` Context, `c=1`)

| Workload | Prefill A Mean (`fd3d2da61`) | Prefill B Mean (`aea81cd94`) | Prefill Delta | Decode A Mean (`fd3d2da61`) | Decode B Mean (`aea81cd94`) | Decode Delta |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | `20,379.8` | `20,454.2` | `+0.36%` | `508.50` | `524.63` | `+3.17%` |
| `code` | `20,373.5` | `20,649.6` | `+1.36%` | `498.73` | `530.73` | `+6.42%` |

### 1.4 Feature Coexistence, Partial-Offload & 16 GB Reserve Smokes

- **Live `T=2 (omega=0.0)` + `--loopcd-mode wrap` + DFlash2 + verified PEFT `--lora` coexistence smoke:** **PASS** — `64` completion tokens in `11.603s` (`5.52 tok/s` including cold LoRA/loop init), coherent output, zero errors.
- **Partial-offload `8192` vs `10240` (`8ead72e3d` shared-expert fix, `--vram-reserve-mib 78000`):** **PASS** at both `8192` (`19,230 MiB`) and `10240` (`19,226 MiB`), exact output `17 x 23 = 391`.
- **`qwen4-nvfp4-opt-candidates` (`794160923`) 16 GB `--vram-reserve-mib 16384` smoke (`--spec 8 --max-context 10240`):** **PASS** (`21,626 MiB` VRAM used, exact output `19 * 21 = 399`, zero errors).

### 1.5 Live `nvidia-smi` Telemetry (`sm_120a`, `stock: true`, `600 W`)

Observed across all arms: graphics clock `2,610–2,790 MHz` (max `3,090 MHz`), active ABBA power `455.60–495.85 W`, temperature `38–53 °C`, VRAM `19,226–21,820 MiB`.

---

## Part 2 — `sm_121a` (NVIDIA DGX Spark GB10 121 GiB, `2,200 MHz` Cap)

- **Clock / Power Disclosure:** **`clock_cap_mhz: 2200`, `stock: false`** (max rated SM `3,003 MHz`)
- **Comparison:** `qwen4-nvfp4-gb10` `fe4aa1ed8` vs `2564611b5`
- **Toolchain & Flags:** GCC `13.3.0` + CUDA `13.0.88` with `-DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DBASALT_CUDA_ARCH=121a -DCMAKE_CUDA_ARCHITECTURES=121a -DCMAKE_CXX_FLAGS="-Werror=dangling-else" -DCMAKE_CUDA_FLAGS="-Xptxas=-v -Xcompiler=-Werror=dangling-else"`

### 2.1 Clean Build, `ptxas` Audit & Unit Tests

- **Build:** **PASS** (`basalt`, `basalt-bench`, and all loop + `prefill_cancel` test targets built cleanly with `-Werror=dangling-else`).
- **`ptxas` Audit:** `0 B` spills and `0 B` stack in both `src/model/loop/kernels.cu` and `src/models/qwen4exp/kernels/shared_expert.cu`.
- **CTest (`6/6` PASS):** `qwen4exp_loop_session_test` (`0.00s`), `dec_commit_parity_loop` (`3.18s`), `loop_schedule_test` (`0.00s`), `loop_checkpoint_test` (`0.01s`), `loop_kernels_parity` (`0.67s`), `prefill_cancel_sync_test` (`0.51s`).
- **`serve.tests.test_loopcd_thinking` (`2/2` PASS):** `test_long_cycle_and_reflect_fallback`, `test_short_cycle_warm_in_and_trigger`.

### 2.2 Default-OFF Exact Parity (`fe4aa1ed8` vs `2564611b5`)

Verified at `temperature=0.0` with top-5 logprobs on both `--spec 0` and `--spec 8 --drafter dflash2-nvfp4`:

| Workload | Tokens | `--spec 0` SHA-256 | `--spec 8` SHA-256 | KL vs `2564611b5` | Match |
|---|---:|---|---|---:|---|
| `prose` | 128 | `47270b94a5b1...` | `47270b94a5b1...` | `0.0` | **EXACT** |
| `code` | 128 | `cb1ed13e2495...` | `cb1ed13e2495...` | `0.0` | **EXACT** |
| `conv` | 128 | `36772debc743...` | `36772debc743...` | `0.0` | **EXACT** |
| `structured` | 72 | `35a696721a2a...` | `35a696721a2a...` | `0.0` | **EXACT** |

### 2.3 Paired ABBA Throughput (`4096` & `8192` Context, `c=1` Prefill tok/s)

| Workload | `4096` A Mean (`2564611b5`) | `4096` B Mean (`fe4aa1ed8`) | `4096` Delta | `8192` A Mean (`2564611b5`) | `8192` B Mean (`fe4aa1ed8`) | `8192` Delta |
|---|---:|---:|---:|---:|---:|---:|
| `prose` | `3,830.1` | `3,814.4` | `-0.41%` | `4,241.2` | `4,222.9` | `-0.43%` |
| `code` | `3,824.1` | `3,821.9` | `-0.06%` | `4,233.1` | `4,237.5` | `+0.10%` |
| `conv` | `3,797.3` | `3,843.2` | `+1.21%` | `4,258.5` | `4,250.1` | `-0.20%` |
| `structured` | `3,815.5` | `3,839.7` | `+0.63%` | `4,235.3` | `4,224.4` | `-0.26%` |

### 2.4 Live `T=2` + `--loopcd-mode wrap` + DFlash2 Smoke

- **Flags:** `--loop-adapter ckpt_best_alesha_v3.safetensors --loop-passes 2 --loop-cd-omega 0.0 --loopcd-mode wrap --spec 8 --drafter dflash2-nvfp4`
- **Result:** **PASS** — `64` completion tokens in `1.649s` (`38.8 tok/s`), coherent output, zero runtime errors.

### 2.5 Live `nvidia-smi` Telemetry (`sm_121a`, `clock_cap_mhz: 2200`, `stock: false`)

Observed across all arms: graphics clock `2,177–2,190 MHz` (max `3,003 MHz`), power `25.97–43.89 W`, temperature `64–72 °C`.
