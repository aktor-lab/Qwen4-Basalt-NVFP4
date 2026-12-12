# Basalt `0.6.2` 16 GB Expert-Cache Loan Backport Receipt (`c941b79d2`)

**Equal Collaborators:** **Lasse ([`Maxrio9`](https://github.com/Maxrio9) / `@lasse_ai`)** & **Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`)**
**Upstream Credit:** **Jesus Gulfo ([`jesdga95/basalt`](https://github.com/jesdga95/basalt))** — upstream commit `60af88c07a0ae1ce860a521456ed4c9babba0b26`

> **Scope disclaimer:** This receipt covers **only** the `0.6.2` 16 GB tier backport (`b1221a49f` -> `c941b79d2`, upstream `60af88c07a0ae1ce860a521456ed4c9babba0b26`). It fixes an **independent real 16 GB bug** (returning a pending batched expert-cache loan before short verifier windows). It does **NOT** fix the upstream `v0.7.2` 195 s prefill stall reported on [`Qwen4-Basalt-NVFP4#4`](https://github.com/aktor-lab/Qwen4-Basalt-NVFP4/issues/4) (upstream `v0.7.2` already contains this transition). The verified 16 GB recipe targets up to `128K` context with `--mode mtp`, and the `--short-read` default (`64`) in `tools/start.sh` is unchanged.

## 1. Commit, Attribution & Build Verification

- **Repository & Branch:** [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) — branch [`qwen4-nvfp4-opt-candidates`](https://github.com/aktor-lab/basalt/tree/qwen4-nvfp4-opt-candidates)
- **Baseline Commit:** `b1221a49f1bd7c6ae4505e91e0c71174af4cdc6a` (`b1221a49f`)
- **Pinned Commit:** [`c941b79d2e4666046d76eb0245566baf13952cc4`](https://github.com/aktor-lab/basalt/commit/c941b79d2e4666046d76eb0245566baf13952cc4) (`c941b79d2`, linear `+1` atop `b1221a49f`)
- **Diff & CUDA / `ptxas` Check:**
  - `src/models/qwen4exp/serve/qfn_slots.cpp | 8 ++++++++` (1 file changed, `+8` insertions, **0 `.cu` edits**).
  - Because zero `.cu` translation units were modified, CUDA device code is unchanged: **0 new `ptxas` spills, 0 B new stack**.
- **Built `sm_120a` Release Binaries** (GCC 15.2.0, CUDA 13.1.115, `-DCMAKE_CUDA_ARCHITECTURES=120a-real -DBASALT_MODELS=qwen4exp`):
  - Baseline (`b1221a49f`): `188,992,944` bytes, SHA-256 `b2400c6cd5bcc053f85097deeda7aacc8dc3370cbc0cd8908e3dc95599205562`
  - Candidate (`c941b79d2`): `188,993,072` bytes (`+128 B`), SHA-256 `3b17cc842ebb4dbbffe0c9e095be7dda6d173451c8c346d6122f06853e84cc3e`
- **CPU Unit Tests (PASS on both):**
  - `b1221a49f`: `qwen4_slot_reset_test` PASS, `loan_moves_test` PASS (`400` random re-lends, `351` moved experts from RAM, `354` broke without the mask).
  - `c941b79d2`: `qwen4_slot_reset_test` PASS, `loan_moves_test` PASS (`400` random re-lends, `351` moved experts from RAM, `354` broke without the mask).

## 2. Pinned Assets

| Asset | Identifier | Full SHA-256 |
|---|---|---|
| **Pack B-Q6K** (`abb82cb584`) | `aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4` (`Qwen4-35B-A3B-NVFP4.basalt`) | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| **16 GB Expert Profile** (`ac2ea854`) | `configs/profiles/qwen4exp-40x256-16gb.prof` | `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b` |
| **DFlash2 Drafter** | `RadixArk/Qwen4-35B-A3B-Dflash2` (`model.safetensors`) | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |

## 3. 3-Mode Exact `KL=0.0` Parity on Pack B-Q6K (`abb82cb584`)

- **Hardware & 16 GB Reserve Envelope:** NVIDIA RTX PRO 6000 Blackwell (`sm_120`, `97,887 MiB` total, stock `600.0 W` power limit) constrained to a 16 GB VRAM budget via `--vram-reserve-mib 82284 --deterministic-parity --expert-cache 5500 --kv int8 --max-context 131072 --max-running 1 --ple-io ram --pool-workers 16`, `temperature=0.0`, `seed=42`, `enable_thinking=false`.
- **Peak VRAM used across all 3 modes:** `14,762 MiB` (strictly inside the 16 GB card 700 MiB-reserve envelope of `15,603 MiB`).

| Mode | Flags | `p1_short` (`38` tok `<=1024`) `base` vs `patched` | `p1_short` Cache Hits / Drafts | `p2_batched_to_short` (`2754` tok) `base` -> `patched` |
|---|---|---|---|---|
| **Plain** | `--spec 0` (`spec=1`) | **100% bitwise exact `KL=0.0`** (`378 == 378` chars) | `86.1%` (`17638/20480`) identical | `81.0%` (`205` chars, unreturned loan) -> **`86.5%`** (`+5.5 pp`, `145` chars, PASS) |
| **MTP** | `--drafter mtp --spec 5` | **100% bitwise exact `KL=0.0`** (`378 == 378` chars) | `85.8%` (`35980/41920`), `37/104` drafts identical | `80.9%` (`205` chars, unreturned loan) -> **`83.9%`** (`+3.0 pp`, `145` chars, PASS, matches Plain) |
| **DFlash2** | `--dflash2 ... --spec 8` | **100% bitwise exact `KL=0.0`** (`378 == 378` chars) | `86.4%` (`58078/67200`), `35/181` drafts identical | `82.6%` (`205` chars, unreturned loan) -> **`84.7%`** (`+2.1 pp`, `145` chars, PASS, matches Plain & MTP) |

Every candidate (`c941b79d2`) mode produced **identical** greedy output on both `p1_short` (`378` chars, `KL=0.0` vs baseline) and `p2_batched_to_short` (`+2.1..+5.5 pp` cache hit rate, returning `145` chars identical across all 3 modes after cleanly returning the batched loan before entering `read_windows`).

## 4. 16 GB Batched-to-Short / Cancel / Reuse Stress Test

Tested on `c941b79d2` under the auto-sized 16 GB budget (`--vram-reserve-mib 82284` -> `7058` expert slots, `82272 MiB` free):
- Batched-to-short (`2754` tok, `97.6%` hit rate) + short continuation (`2807` reused + `19` read, `96.5%` hit rate): **PASS**.
- Mid-prefill client cancel (`27229` tok, `27224 of 27229 read in 1195 ms ... (cancelled)`): **PASS** (clean settlement, zero hangs/errors).
- Post-cancel slot reuse (`2826` tok, `211 ms`, `97.3%` hit rate) and follow-up batched-to-short (`2754` tok, `181 ms`, `99.0%` hit rate): **PASS** (exact expected output).

## 5. Live GPU Clock & Power Telemetry

Captured at 1 Hz via `nvidia-smi -i 0 --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,memory.total --format=csv -l 1` across the 3-mode parity run (`97` samples on stock `600.0 W` RTX PRO 6000 under `--vram-reserve-mib 82284`):

| Metric | Min | Median | Max | Limit / Total |
|---|---|---|---|---|
| SM Clock (MHz) | 180.0 | 2610.0 | 2887.0 | — |
| Mem Clock (MHz) | 405.0 | 13365.0 | 14001.0 | — |
| Power Draw (W) | 14.33 | 80.20 | 274.48 | 600.0 W |
| Temperature (°C) | 28.0 | 33.0 | 39.0 | — |
| VRAM Used (MiB) | 2.0 | — | 14762.0 | 97887.0 MiB |
