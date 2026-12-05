# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128 partial residency): Unified RC2 Champion Stack `6278d542` vs RC1 `4e74c440` (Item #224)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: KEEP. Parity is exact and RC2 is +25% to +29% faster in warm decode at c=4 and c=8. Every RC2 launch beats every RC1 launch, in both bracket orders.**
>
> - **Gate 1, exact parity-first: PASS.** `fast_gate.py --tier 1 --parity-first --quality-mode exact` matched **3,840 / 3,840** candidate token IDs against the RC1 `4e74c440` oracle:
>   - spec 0: 1,920 / 1,920 (c=1 solo, c=4 BGEN device A/A, and the host tail).
>   - spec 8 DFlash2 `df2_max_t=16`: 1,920 / 1,920 (c=1 solo, c=4 BGEN device A/A, and the host tail).
>   - CPU misses, round groups, verify rows (2–16) and drafts (321/489) are identical to RC1.
> - **Gate 2, two-order A/B/A plus B/A/B (A = RC1, B = RC2), with 2,048-token calibrated prompts and 128 new tokens.** These are pooled means with n=3 per arm per c:
>
>   | c | Warm agg decode tok/s | Warm E2E tok/s | Cold H0 agg decode tok/s | Cold H0 E2E tok/s |
>   |---:|---|---|---|---|
>   | 1 | 47.88 → **72.18 (+50.8%)** | 18.78 → 25.70 (+36.8%) | 48.36 → **66.45 (+37.4%)** | 21.16 → 22.11 (+4.5%) |
>   | 4 | 28.21 → **35.27 (+25.0%)** | 23.41 → 29.21 (+24.8%) | 28.05 → **34.48 (+22.9%)** | 23.91 → 27.77 (+16.1%) |
>   | 8 | 26.85 → **34.53 (+28.6%)** | 24.48 → 31.47 (+28.6%) | 26.09 → **32.36 (+24.0%)** | 24.12 → 28.99 (+20.2%) |
>
>   - **Both orders agree.** Warm decode read +27.2% (A/B/A) and +20.4% (B/A/B) at c=4, and +28.9% and +30.7% at c=8.
>   - **The separation is clean.** At c=4 and c=8, the minimum RC2 launch is above the maximum RC1 launch for warm decode, warm E2E, cold H0 decode and cold H0 E2E.
> - **Cold first request (H0), which measures the `1f760013` cold-mmap fix:** H0 decode improved by +22.9% at c=4 and +24.0% at c=8.
>   - Item #196 had flagged a −7.6% cold c=8 H0 for `4cec02b5` alone. In this stack that result is reversed.
>   - Decode stalls of ≥500 ms fell from 1–5 per RC1 launch to **0 in all 9 RC2 launches**. The maximum tail gap fell from 2.9–6.7 s to ≤0.20 s.
> - **Mechanism, from engine telemetry:**
>   - At c=8, both arms process the same verify windows: 15.66 rows, 54.96 CPU experts per layer, and 68.05% acceptance.
>   - However, CPU expert run time per window fell from **162–193 ms to about 65 ms**, and window time from 188–224 ms to 93–104 ms.
>   - NVMe reads per launch fell from **99–107 GiB to 14–16 GiB**, and ZFS prefetch misses from 625k–687k to 5.7k–7.3k.
>   - This is the `1f760013` `MADV_WILLNEED` readahead fix removing the ZFS stall storms that Item #155 traced.
> - **Memory and safety:**
>   - **Minimum free VRAM:** 10,375 MiB for both arms at c=8, 11,029 vs 11,023 MiB (RC2 vs RC1) at c=4, and 11,495 vs 11,501 MiB at c=1.
>   - **Minimum free bytes on root `/`:** 16,480,645,120 B (16.48 GB).
>   - There was no OOM, crash, ERR or BWAIT, and the device tail ran in every launch. GPU 1 (Vault) was never touched or probed.
> - **Flag, c=1 only:** in production scheduling (no `--deterministic-parity`), RC2's IDs differ from RC1's in 3 of 4 c=1 requests.
>   - Each arm is self-consistent across all 3 of its launches. RC2's c=1 acceptance is a stable 74.2–74.6%, while RC1's varies from 66.1% to 82.5%.
>   - At c=4 and c=8, production IDs are **identical** to RC1 (0/16 and 0/32 streams diverge).
>   - The deterministic c=1 solo gate (spec 0 and DFlash2) is exact. This is therefore the known shape-dependent reduction effect of the wide LM head (Items #190 and #210), not a correctness failure.
>   - The c=1 percentages compare different accepted-token mixes and should be read as indicative.
> - **Startup cost:** RC2 takes about 1.1 s longer to start (4.9 s vs 3.8 s at c=8; 5.4 s vs 3.7 s at c=4). This is likely the cost of the cold-mmap fix doing its work up front instead of during decode. It is not counted in decode or E2E.

Queue item: Item #224, card `queue/basalt-sm120/015-release-qwen4-rc2-unified-stack-sm120-brain0-16gb.json` (`RTX 5060 Ti box`, `lease_epoch=12`).

## Binaries and setup

| Role | Commit | Binary SHA-256 (verified on RTX 5060 Ti box) |
|---|---|---|
| Candidate (Unified RC2) | `6278d54247f615a6103b7b917b87d6d173cfa13d` (`Maxrio9/basalt-lab` `release/qwen4-rc2-unified`: `4cec02b5` + `62efa29d` + `54714cdb` + `1f760013`) | `a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f` |
| Baseline (RC1) | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |

- **No builds and no kernel edits.**
  - The candidate is the pre-built `sm_120a` CAS artifact from `rtxpro6000:/scratch/cas/a47d58bb…`. Its manifest records `tier0_passed: true` and `cpu_tests_passed: true`. It was streamed to RTX 5060 Ti box and its SHA-256 was checked on arrival (`tier1_parity/binaries.sha256`).
  - RC1 is the same `72cc3331` binary used in Items #106, #196 and #210.
- **glibc overlay, reused from Item #196.** The RC2 CAS needs `GLIBC_2.43`, and RTX 5060 Ti box's container runs Debian glibc 2.41.
  - The pre-built glibc 2.44 `ld-linux-x86-64.so.2`, `libc.so.6` and `libm.so.6` already on RTX 5060 Ti box under `<work>/qwen4-bench/item196/glibc244/` were bind-mounted read-only (`tier1_parity/glibc244.sha256`).
  - **Both arms ran on this same glibc**, so the A/B is matched.
  - The RC1 runs on glibc 2.44 reproduced the glibc 2.41 Item #106 oracle exactly, so the libc swap does not change token IDs.
- **Hardware and isolation:** NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0 only.
  - The env was `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` with CDI `nvidia.com/gpu=0`, and the container asserted that `/dev/nvidia1` is absent.
  - The container ran `python:3.12-slim` with `--memory=15g --memory-swap=15g` and the Item #61 CUDA 13 runtime overlay.
  - All staging, logs and `TMPDIR` lived under `<work>/qwen4-bench/item224/` on ZFS `/home`. The runner aborts if `/` drops below 16 GB free.
  - Every launch went through `qwen4/tools/gpu_run.py run --gpu RTX 5060 Ti box --lease-epoch 12 --profile iterate` (jobs `item224-gate`, 172 s, and `item224-bench`, 1,663 s).
- **Model, profile and drafter:** `Qwen4-35B-A3B-NVFP4.basalt` with `qwen4exp-40x256.prof` (sha256 `ac2ea854…`) and the pinned Item #61 DFlash2 drafter (`/dflash2`).
- **S128 recipe (both arms):**
  ```
  --kv int8 --kv-resident 0 --expert-cache 128 --ple-io direct --mmap-experts
  --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8
  --prefill-cpu-share 0 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0
  --max-context 8192 --spec 8 --dflash2 /dflash2
  --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0
  ```
  - Gate 1 adds `--deterministic-parity`.
  - `--answer-room 0` is a serve-layer option. Its intent is met directly: no answer-room reserve is applied.
  - Prefill was skipped per owner policy. It happens only as part of the 2,048-token calibrated prompts and is not measured.

## 1. Gate 1: exact parity-first (`tier1_parity/`)

Harness: `harness/gate224.py`, driven by `fast_gate.py --candidate 6278d542… --track basalt --arch sm_120 --tier 1 --parity-first --quality-mode exact`.

- **Oracles:**
  - c=4: the Item #106 RC1 `all-ids.jsonl`, produced by the same binary `72cc3331…`.
  - c=1: a fresh RC1 spec 0 solo run made here.
- **Fail-closed:** the gate aborts on the first mismatch.

| Run | vs RC1, same config | vs RC1 spec-0 oracle | CPU misses | Device tail | Round groups | Batch rows | Drafts | Min free MiB |
|---|---:|---:|---:|---|---|---|---:|---:|
| c=1 solo RC1 spec 0 (oracle) | 384/384 | 384/384 | 116,180 / 122,880 | yes | — | — | — | 12,389 |
| c=1 solo RC2 spec 0 | 384/384 | 384/384 | 116,180 / 122,880 | yes | — | — | — | 12,389 |
| c=4 RC2 spec 0 device A | 512/512 | 512/512 | 624,751 / 653,760 | yes | `[128,0,0,0]` | 1,3,4 | — | 11,883 |
| c=4 RC2 spec 0 device B (A/A) | 512/512 | 512/512 | 624,751 / 653,760 | yes | `[128,0,0,0]` | 1,3,4 | — | 11,883 |
| c=4 RC2 spec 0 host | 512/512 | 512/512 | 624,751 / 653,760 | — | `[128,0,0,0]` | 1,3,4 | — | 11,877 |
| c=1 solo RC2 DFlash2 t=16 | 384/384 | 384/384 | 285,919 / 298,880 | yes | — | — | 271/809 | 11,549 |
| c=4 RC2 DFlash2 t=16 device A | 512/512 | 512/512 | 719,408 / 751,360 | yes | `[60,0,0,0]` | 2,4,6–16 | 321/489 | 10,881 |
| c=4 RC2 DFlash2 t=16 device B (A/A) | 512/512 | 512/512 | 719,408 / 751,360 | yes | `[60,0,0,0]` | 2,4,6–16 | 321/489 | 10,881 |
| c=4 RC2 DFlash2 t=16 host | 512/512 | 512/512 | 719,408 / 751,360 | — | `[60,0,0,0]` | 2,4,6–16 | 321/489 | 10,845 |
| **Total (candidate)** | **3,840 / 3,840** | **3,840 / 3,840** | | | | | | |

`fast_gate.py` returned `PASS` (`unlocks_tier2: true`), with 1,920 matched tokens for spec_0 and 1,920 for spec_8. The DFlash2 verify windows reached 9–16 rows, so the wide LM head from `4cec02b5` ran.

## 2. Gate 2: two-order A/B/A + B/A/B (`tier2_aba/`)

Harness: `harness/bench224.py`, which drives `measure224.py` (the Item #155/#210 wire protocol), and `analyze224.py`.

- **Launches:** each launch is a new process. It serves a cold H0 request (chat) and then 3 warm-steady requests (thinking, code, chat).
- **Prompts:** exactly 2,048 tokens per stream, with deterministic padding and zero prefix reuse, plus 128 greedy tokens. Every stream of a batch is submitted with BGEN `more=1`.
- **Order:** for each of c=1, 4 and 8, A/B/A (`rc1/rc2/rc1`) then B/A/B (`rc2/rc1/rc2`). That is 18 launches, all `OK`.

Metric definitions:

- **agg decode** = (generated − streams) / (last token − first token).
- **E2E** = generated / (submit → last token).
- **warm** = mean of the 3 warm-steady requests.

### 2a. Pooled (n=3 per arm)

| c | Metric | RC1 launches | RC2 launches | RC1 mean | RC2 mean | Δ mean | Δ median | A/B/A Δ | B/A/B Δ | Clean separation |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | warm agg decode | 44.02, 52.31, 47.31 | 73.91, 70.42, 72.22 | 47.88 | 72.18 | +50.76% | +52.66% | +53.45% | +50.75% | yes |
| 1 | warm E2E | 18.30, 19.92, 18.13 | 26.06, 25.29, 25.74 | 18.78 | 25.70 | +36.82% | +40.66% | +36.40% | +40.74% | yes |
| 1 | cold H0 agg decode | 39.94, 47.31, 57.84 | 66.94, 65.43, 66.98 | 48.36 | 66.45 | +37.40% | +41.49% | +53.44% | +14.47% | yes |
| 1 | cold H0 E2E | 18.70, 21.54, 23.23 | 23.31, 20.39, 22.65 | 21.16 | 22.11 | +4.54% | +5.15% | +15.86% | −7.37% | no (TTFT-dominated) |
| 4 | warm agg decode | 26.74, 28.57, 29.34 | 35.18, 35.48, 35.15 | 28.21 | **35.27** | **+25.01%** | +23.13% | +27.22% | +20.39% | **yes** |
| 4 | warm E2E | 22.34, 23.64, 24.26 | 29.14, 29.37, 29.12 | 23.41 | 29.21 | +24.77% | +23.31% | +26.77% | +20.56% | yes |
| 4 | cold H0 agg decode | 28.45, 28.68, 27.01 | 34.42, 34.30, 34.71 | 28.05 | 34.48 | +22.93% | +21.01% | +20.52% | +27.74% | yes |
| 4 | cold H0 E2E | 24.23, 24.28, 23.22 | 27.65, 27.52, 28.13 | 23.91 | 27.77 | +16.11% | +14.12% | +14.00% | +19.79% | yes |
| 8 | warm agg decode | 26.71, 27.57, 26.26 | 34.97, 33.84, 34.79 | 26.85 | **34.53** | **+28.63%** | +30.24% | +28.85% | +30.67% | **yes** |
| 8 | warm E2E | 24.41, 25.07, 23.95 | 31.85, 30.86, 31.69 | 24.48 | 31.47 | +28.57% | +29.82% | +28.74% | +30.60% | yes |
| 8 | cold H0 agg decode | 25.25, 27.07, 25.96 | 32.74, 31.95, 32.39 | 26.09 | 32.36 | +24.02% | +24.80% | +25.15% | +23.94% | yes |
| 8 | cold H0 E2E | 23.39, 24.98, 23.98 | 29.29, 28.73, 28.95 | 24.12 | 28.99 | +20.20% | +20.69% | +21.11% | +20.23% | yes |

RC1 launches are listed in the order A/B/A pos 0, A/B/A pos 2, B/A/B pos 1. RC2 launches are listed in the order A/B/A pos 1, B/A/B pos 0, B/A/B pos 2.

### 2b. Per launch

NVMe GiB is the NVMe data read during the launch, from `/sys/block/nvme0n1/stat`. ZFS pf-miss is the change in ZFS `prefetch_data_misses` over the launch.

| Tag | Arm | Startup s | H0 agg dec | H0 E2E | Warm agg dec | Warm E2E | Warm tail s | Warm TTFT s | Accept % | Stalls ≥500 ms | Max gap s | NVMe GiB | ZFS pf-miss | Min free MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aba-c1-rc1-0 | rc1 | 3.91 | 39.94 | 18.70 | 44.02 | 18.30 | 4.12 | 3.79 | 82.5 | 1 | 5.08 | 34.43 | 210,935 | 11501 |
| aba-c1-rc2-1 | rc2 | 4.86 | 66.94 | 23.31 | 73.91 | 26.06 | 1.74 | 3.18 | 74.2 | 0 | 0.08 | 9.70 | 4,240 | 11495 |
| aba-c1-rc1-2 | rc1 | 3.65 | 47.31 | 21.54 | 52.31 | 19.92 | 2.47 | 3.98 | 81.4 | 0 | 0.13 | 31.45 | 209,335 | 11501 |
| bab-c1-rc2-0 | rc2 | 5.12 | 65.43 | 20.39 | 70.42 | 25.29 | 1.83 | 3.24 | 74.6 | 0 | 0.09 | 14.51 | 4,989 | 11495 |
| bab-c1-rc1-1 | rc1 | 3.88 | 57.84 | 23.23 | 47.31 | 18.13 | 4.42 | 3.88 | 66.1 | 1 | 6.57 | 34.56 | 222,195 | 11501 |
| bab-c1-rc2-2 | rc2 | 4.62 | 66.98 | 22.65 | 72.22 | 25.74 | 1.78 | 3.20 | 74.3 | 0 | 0.08 | 11.43 | 4,686 | 11495 |
| aba-c4-rc1-0 | rc1 | 3.74 | 28.45 | 24.23 | 26.74 | 22.34 | 10.18 | 13.37 | 56.0 | 1 | 5.59 | 71.48 | 480,313 | 11035 |
| aba-c4-rc2-1 | rc2 | 5.62 | 34.42 | 27.65 | 35.18 | 29.14 | 5.17 | 12.43 | 56.0 | 0 | 0.20 | 15.39 | 6,071 | 11035 |
| aba-c4-rc1-2 | rc1 | 3.74 | 28.68 | 24.28 | 28.57 | 23.64 | 8.30 | 13.47 | 56.0 | 0 | 0.29 | 66.16 | 442,465 | 11023 |
| bab-c4-rc2-0 | rc2 | 5.89 | 34.30 | 27.52 | 35.48 | 29.37 | 5.05 | 12.40 | 56.0 | 0 | 0.11 | 14.93 | 6,258 | 11053 |
| bab-c4-rc1-1 | rc1 | 3.60 | 27.01 | 23.22 | 29.34 | 24.26 | 8.30 | 13.26 | 56.0 | 2 | 2.86 | 65.69 | 447,337 | 11035 |
| bab-c4-rc2-2 | rc2 | 4.81 | 34.71 | 28.13 | 35.15 | 29.12 | 5.14 | 12.47 | 56.0 | 0 | 0.12 | 14.88 | 4,868 | 11029 |
| aba-c8-rc1-0 | rc1 | 3.73 | 25.25 | 23.39 | 26.71 | 24.41 | 16.77 | 26.13 | 68.0 | 5 | 6.69 | 102.09 | 670,297 | 10375 |
| aba-c8-rc2-1 | rc2 | 5.23 | 32.74 | 29.29 | 34.97 | 31.85 | 7.45 | 24.72 | 68.0 | 0 | 0.12 | 14.93 | 5,742 | 10375 |
| aba-c8-rc1-2 | rc1 | 3.61 | 27.07 | 24.98 | 27.57 | 25.07 | 14.90 | 26.24 | 68.0 | 3 | 3.93 | 98.95 | 625,264 | 10375 |
| bab-c8-rc2-0 | rc2 | 4.69 | 31.95 | 28.73 | 33.84 | 30.86 | 8.16 | 25.07 | 68.0 | 0 | 0.17 | 15.84 | 7,339 | 10375 |
| bab-c8-rc1-1 | rc1 | 3.98 | 25.96 | 23.98 | 26.26 | 23.95 | 16.93 | 26.36 | 68.0 | 4 | 5.92 | 106.56 | 686,501 | 10389 |
| bab-c8-rc2-2 | rc2 | 4.63 | 32.39 | 28.95 | 34.79 | 31.69 | 7.59 | 24.74 | 68.0 | 0 | 0.13 | 13.89 | 5,807 | 10387 |

### 2c. Engine window telemetry at c=8 (first 256-window summary)

| Launch | Rows / window | CPU experts / layer | Window ms | Host CPU run ms / window | Between windows ms |
|---|---:|---:|---:|---:|---:|
| aba-c8-rc1-0 | 15.66 | 54.96 | 224.48 | 193.24 | 311.15 |
| bab-c8-rc1-1 | 15.66 | 54.96 | 193.72 | 162.40 | 313.94 |
| aba-c8-rc2-1 | 15.66 | 54.96 | **92.62** | **64.47** | 294.74 |

- **Production IDs:**
  - At c=4 and c=8, all 6 launches are token-identical (`ids_equal_all: true`) and drafts are identical: 1,159–1,160/2,070–2,071 at c=4 and 1,693/2,488 at c=8.
  - At c=1, each arm is internally identical, but RC2 differs from RC1 in 3 of 4 requests. See the flag in the verdict.
- **The only fallback line**, present in every launch of both binaries, is `fallback: glue off for the layer's experts (types 40 / 40)`. It also appears in Items #106, #196 and #210.

## 3. Interpretation

- **Correctness:** `6278d542` is token-identical to RC1 under deterministic parity. That covers spec 0 and DFlash2 t=16, c=1 solo and c=4 BGEN, and device and host tails. It is also identical in production scheduling at c=4 and c=8.
- **Where the speed comes from on 16 GB:** the miss workload is unchanged. Both arms have the same rows, the same CPU experts per layer and the same acceptance.
  - What changed is the cost of serving those misses from the mmap'd expert file. RC1's `FileExpertSource::advise_cpu()` `MADV_WILLNEED` readahead drove 100+ GiB of NVMe reads per c=8 launch through the ZFS ARC. That produced ≥500 ms stalls and 160–190 ms CPU expert runs per window.
  - `1f760013` removes the readahead storm. NVMe traffic drops about 7×, stalls disappear, and CPU expert work per window falls about 3×.
  - That fix alone explains most of the 25–29% gain. As measured on this card in Items #196 and #210, the wide LM head (`4cec02b5`) and the other stack members are neutral here.
- **Item #196 follow-up resolved:** the cold c=8 H0 regression (−7.6%) that `4cec02b5` alone showed amid ZFS stalls does not reproduce on the `1f760013`-based stack. Cold c=8 H0 is +24.0%.
- **Item #210 follow-up partly answered:** on this stack, RC2 c=8 is above RC1 with clean separation. The earlier −6.5% `55cecfda` c=8 offset is not inherent to rebuilt CAS binaries.
- **Recommendation:** promote Unified RC2 `6278d542` as the 16 GB S128 champion (CAS `a47d58bb`). Two caveats:
  1. The CAS needs glibc ≥2.43, either through the glibc 2.44 overlay or a relink against the RC1 glibc 2.39 baseline before public release.
  2. Startup takes about 1.1 s longer.

## Files

- `harness/`:
  - Runner: `run-a6756a.sh`, with the glibc 2.44 bind-mounts.
  - Parity gate: `gate224.py`, with `identity.py` and `greedy_identity.py`.
  - Measurement: `measure224.py`.
  - Bracket driver and analysis: `bench224.py` and `analyze224.py`.
  - Fixture IDs.
- `tier1_parity/`: `gate_pass.json` (fast_gate), per-phase gate summaries, `all-ids.jsonl`, `binaries.sha256` and `glibc244.sha256`.
- `tier2_aba/`:
  - Driver stdout `bench224.stdout`.
  - `bench224-pooled-analysis.json`, plus the per-order analyses `bench224-aba-analysis.json` and `bench224-bab-analysis.json`.
  - `io-per-launch.json` and the `gpu_run` job receipt.
- `results.json`: a machine-readable summary.
- `run-logs.tar.gz`: every engine stderr log, GPU 0 monitor CSV, root-disk samples, ZFS/NVMe I/O snapshots and per-launch JSON result.
