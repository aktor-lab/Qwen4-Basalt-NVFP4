# RTX 5060 Ti 16 GB (`sm_120a`) — RC1 S128 DFlash2 Device-Tail Cold Regression Root Cause & Fix (`1f760013` vs `4e74c440` / `7e145fe3`, internal run)

**Equal Collaborators:** **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

- **Date:** 2026-12-04
- **Verdict:** **KEEP** (`private lab engine` branch `fix/rc1-16gb-df2-device-tail-cold`, commit `1f76001369a8286433ddb134be93c0a9c12991f4`, parent `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`)
- **Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, GPU 0 only; second GPU never probed), 15 GiB container RAM cap (`--memory=15g --memory-swap=15g`), ZFS-backed `/home` (`recordsize=128K`, `compression=zstd`, `zfs_arc_max=10 GiB`)
- **Model & Drafter:** `Qwen4-35B-A3B-NVFP4.basalt` (S128 pinned partial residency, `qwen4exp-40x256.prof`, ~98.2–98.3% CPU-tier decode misses) + external NVFP4 DFlash2 (`--dflash2`, `df2_max_t=16,df2_solo_policy=0`) + device-planned MoE tail (`host_moe_plan=0`)
- **Pinned Binaries (SHA-256, `sm_120a`, Ubuntu 24.04 CUDA 13.0.88 / GCC 13.3.0 / glibc 2.39):**
  - Candidate (`1f760013`, RC1 + fix): `7fa04e21851494c74280feb1d2c9d3b1030fdef40c055a0c158c831cbc91fddf` (`tier0_passed: true`, 0 CUDA `.cu` changes vs `4e74c440`)
  - RC1 Parent (`4e74c440`): `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`
  - Settled S128 Baseline (`7e145fe3`): `2e96af17a7af1efdc5549f0eb91113dbdc2f22e9ae50f526ab0f91fa9d2d4b59`
  - Unit Parity Binary (`dec_moe_parity`): `45ce062d72d5b4beeff8b885a75564fd5ddcadf3e9e907e65f306c38bf8abec3`

---

## 1. Executive Summary

Internal run (`receipts/rtx5060ti-16gb-rc1-unified-4e74c440-20261204/RESULTS.md`) observed a cold first-batch H0 decode-tail slowdown on RC1 `4e74c440` vs `7e145fe3` under S128 partial residency with DFlash2 (`df2_max_t=16,df2_solo_policy=0`) and `host_moe_plan=0` (`c=4`: 13.9 s vs 10.0 s; `c=8`: 17.2 s vs 12.8 s).

### Root Cause
Code diff audit (`7e145fe3..4e74c440`), internal run power/log forensics, and 4 diagnostic traces proved this was **not** a `4e74c440` kernel or CUDA-graph regression:
1. Both `7e145fe3` and `4e74c440`, across both `host_moe_plan=0` and `host_moe_plan=1`, suffered identical 2.6–7.0 s mid-decode stalls whenever the ZFS ARC evicted working experts. The earlier run's `cmp-c4-base-D0` and `plan-df2-c4-rc-H0` avoided H0 stalls only because both ran immediately after a `c=1` bracket that warmed `chat.ids` in ARC.
2. During every 2–6 s stall, one `ExpertPool` CPU worker blocked in ZFS `zio_wait` (`D:__cv_timedwait_common`), another spun in `wait_ready`, the host spun in `wait_done`, and the GPU spun at 100% utilization (`39–42 W` under device tail / `33.6–34.2 W` under host tail) while NVMe drained **+15,000 to +42,000 queued ZFS prefetch reads**.
3. The trigger was **`FileExpertSource::advise_cpu()` (`AdviseWorker`) issuing `madvise(MADV_WILLNEED)`** in 128 KiB steps across up to 512 queued experts (~906 MiB), amplified by Linux's default `MADV_NORMAL` VM readahead on `--mmap-experts`. On ZFS (`recordsize=128K`, `compression=zstd`), this forced `force_page_cache_readahead` -> `zpl_readahead` storms (~15× read amplification, >500k ZFS `prefetch_data_misses` and 91–127 GB NVMe reads per 4-phase launch), head-of-line blocking live demand faults from the 8-thread `ExpertPool`.

### Minimal Fix (`1f760013`, 24 lines in `src/core/expert_source.cpp`)
On Linux (`#if !defined(_WIN32)`):
- Mark the file-backed expert mmap `MADV_RANDOM` (page-aligned) in `FileExpertSource::open()`.
- Make `FileExpertSource::advise_cpu()` a no-op so the multi-threaded `ExpertPool` drives parallel demand faults directly without speculative neighbor prefetching.
- Windows (`PrefetchVirtualMemory`), prefill (`pread` via `fd_`), RAM-resident modes, and all CUDA kernels are untouched.

### Headline Results (Pooled Two-Order Cold+Warm ABBA, `rc 4e74c440` -> `fix 1f760013`)

| Workload (8K = 7936+128, S128, DFlash2, `host_moe_plan=0`) | Metric | `rc` (`4e74c440`, n=4) | `fix` (`1f760013`, n=4) | Delta (Mean / Median) |
|---|---|---:|---:|---:|
| **`c=4` (pooled `cmp` + `cmprev`)** | **Cold H0 decode tail** | 14.229 s | **5.525 s** | **-61.17% / -60.95% (2.58× faster)** |
| `c=4` | Cold H0 agg decode | 10.33 tok/s | **12.60 tok/s** | **+22.07% / +22.32%** |
| `c=4` | Cold H0 E2E | 8.35 tok/s | **9.76 tok/s** | **+16.99% / +17.51%** |
| `c=4` | **Warm-steady decode tail** | 12.485 s | **5.822 s** | **-53.37% / -55.67% (2.14× faster)** |
| `c=4` | Warm-steady agg decode | 10.75 tok/s | **12.52 tok/s** | **+16.43% / +17.63%** |
| `c=4` | **Warm-steady E2E** | 8.56 tok/s | **9.81 tok/s** | **+14.53% / +15.48%** |
| `c=4` | Warm-steady prefill | 677.3 tok/s | **694.1 tok/s** | **+2.48% / +2.56%** |
| `c=4` | Decode stalls >= 500 ms (max gap) | 33 (5.213 s) | **0 (0.263 s)** | **-100%** |
| `c=4` | ZFS `prefetch_data_misses` / NVMe reads | 515.0k / 91.15 GB | **5.06k / 17.63 GB** | **101.7× / 5.17× lower** |
| **`c=8` (pooled `cmp` + `cmprev`)** | **Cold H0 decode tail** | 19.431 s | **8.482 s** | **-56.35% / -60.36% (2.29× faster)** |
| `c=8` | Cold H0 agg decode | 10.18 tok/s | **11.47 tok/s** | **+12.67% / +13.83%** |
| `c=8` | Cold H0 E2E | 9.15 tok/s | **10.18 tok/s** | **+11.33% / +12.01%** |
| `c=8` | **Warm-steady decode tail** | 17.464 s | **8.904 s** | **-49.02% / -49.15% (1.96× faster)** |
| `c=8` | Warm-steady agg decode | 10.23 tok/s | **11.33 tok/s** | **+10.68% / +10.46%** |
| `c=8` | **Warm-steady E2E** | 9.13 tok/s | **10.11 tok/s** | **+10.76% / +10.72%** |
| `c=8` | Warm-steady prefill | 674.9 tok/s | **692.1 tok/s** | **+2.54% / +2.57%** |
| `c=8` | Decode stalls >= 500 ms (max gap) | 38 (5.064 s) | **0 (0.419 s)** | **-100%** |
| `c=8` | ZFS `prefetch_data_misses` / NVMe reads | 719.2k / 126.51 GB | **4.85k / 21.49 GB** | **148.3× / 5.89× lower** |

Direct same-session comparison vs `7e145fe3` (`cmpbase-c4`, `base/fix/fix/base`):
- Cold H0 decode tail: **10.759 s -> 5.356 s (-50.22%, 2.01× faster)** (`7e145fe3` `base-D0` itself stalled to `13.49 s` with 3 stalls up to `5.525 s`, `453.8k` ZFS prefetch misses, and `79.0 GB` NVMe reads).
- Warm-steady decode tail: **9.119 s -> 5.358 s (-41.24%)**; warm-steady E2E: **9.08 -> 9.92 tok/s (+9.25%)**; NVMe reads **74.75 GB -> 13.22 GB (5.65× lower)**; **+12 MiB more free VRAM** (`10,805` vs `10,793 MiB`).
- Token IDs: **100% exact match (`ids_equal_all=True`) across all 5 brackets (20 launches × 4 phases = 80 phase runs)**.

---

## 2. Diagnostic Evidence & 3-Mode Screen Summary

Before committing `1f760013`, we screened three candidate designs on `RTX 5060 Ti box` (S128 `c=4` DFlash2 `host_moe_plan=0`, 4 phases `chat, thinking, code, chat`):

| Mode | 4-Phase Decode Tail Sum | Per-Phase Tails (s) | Stalls >= 500 ms (Max Gap) | ZFS `prefetch_data_misses` | NVMe Read Traffic |
|---|---:|---|---:|---:|---:|
| `mode1_cancel` (latest-layer-only + cancel, `MADV_WILLNEED` kept) | 50.49 s | 14.17, 10.23, 14.59, 11.50 | 11 (4.77 s) | 409,030 | 61,845 MB |
| `mode0_off` (`advise_cpu` disabled, default `MADV_NORMAL`) | 21.05 s (-58.3%) | 5.48, 4.43, 5.99, 5.15 | 0 (0.148 s) | 46 | 5,141 MB |
| **`mode3_off_rand` (`advise_cpu` disabled + `MADV_RANDOM` -> `1f760013`)** | **20.14 s (-60.1%, 2.51×)** | **5.38, 4.36, 5.19, 5.22** | **0 (0.113 s)** | **27 (15,149× lower)** | **4,250 MB (14.5× lower)** |

Even single-layer `madvise(MADV_WILLNEED)` (`mode1_cancel`) still triggered 409k ZFS prefetch misses and 11 multi-second stalls. Disabling Linux `advise_cpu()` and marking the mmap `MADV_RANDOM` eliminated every stall and cut read traffic by 14.5×.

---

## 3. Tier-1 Exact Parity Gate (`fast_gate.py --quality-mode exact --parity-first`)

Executed via `fast_gate.py --candidate 1f760013 --track basalt --arch sm_120 --tier 1 --quality-mode exact --parity-first` (artifact: `gate_pass.json`, elapsed `204.5 s`):
- **Overall Status:** `PASS` (`unlocks_tier2: true`, `failed_stage: null`)
- **Arm B (`dec_moe_parity --a3b`):** **90/90 bitwise equal** across `T = [1, 3, 8, 9, 12, 16]` (all 18 staged split/rows/tail checks bitwise equal).
- **Arm A (`batchAA`, S128 `c=4` BGEN `--spec 0 --deterministic-parity`):** **1536/1536 PASS** (`512/512` H A/A, `512/512` D A/A, `512/512` D vs H), identical round groups `[128, 0, 0, 0]`, `t4_overlap=True`, `624,751 / 653,760` CPU-tier misses (`95.56%`), `dm_tail_device=True` on all D launches, `min_free_mib = 11,863–11,885 MiB`.
- **Arm C (`batchspec`, S128 `c=4` BGEN `--spec 8 --deterministic-parity`):** **4096/4096 PASS**:
  - MTP H/D vs spec0 oracle & A/A: `2048/2048`, `rg=[76, 0, 0, 0]`, `drafts=231/290`, `662,517 / 692,800` CPU misses (`95.63%`), `dm=True` on D, `min_free_mib = 11,383–11,437 MiB`.
  - DFlash2 (`df2_max_t=16,df2_solo_policy=0`) H/D vs spec0 oracle & A/A: `2048/2048`, `rg=[60, 0, 0, 0]`, `drafts=321/488..489`, `719,090–719,408 / 751,040–751,360` CPU misses (`95.75%`), `dm=True` on D, `min_free_mib = 10,815–10,881 MiB`.
- **External Reference Parity (`fast_gate.py` vs internal run `4e74c440` `all-ids.jsonl`):**
  - `spec_0`: **2048 / 2048** exact integer token-ID match (`PASS`).
  - `spec_8`: **4096 / 4096** exact integer token-ID match (`PASS`).

---

## 4. Two-Order Cold+Warm ABBA Results (Production Scheduling, 8K = 7936+128)

Pinned flags (identical to internal run):
`--serve --gpu 0 --max-running {4,8} --max-context 8192 --spec 8 --expert-profile /work/qwen4exp-40x256.prof --expert-cache 128 --adapt-swaps 0 --peer-adapt-swaps 0 --kv int8 --kv-resident 0 --ple-io direct --suffix-draft 0 --prompt-cache 0 --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --prefill-cpu-share 0 --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0 --dflash2 /dflash2`

### 4.1 Per-Bracket Summary (`rc 4e74c440` vs `fix 1f760013` and `base 7e145fe3` vs `fix 1f760013`)

| Bracket | Order | Exact IDs (All 4×4 Phases) | Ref H0 Tail | Fix H0 Tail | H0 Tail Delta | Ref Warm Tail | Fix Warm Tail | Warm Tail Delta | Ref Warm E2E | Fix Warm E2E | Warm E2E Delta | Stalls >=500ms (Ref -> Fix) | NVMe Read MB/run (Ref -> Fix) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmp-c4` | `rc / fix / fix / rc` | **PASS** | 13.587 s | **5.572 s** | **-58.99%** | 13.662 s | **5.839 s** | **-57.26%** | 8.35 | **9.79** | **+17.17%** | 16 -> **0** | 96,658 -> **15,420** (6.27×) |
| `cmprev-c4` | `fix / rc / rc / fix` | **PASS** | 14.872 s | **5.478 s** | **-63.17%** | 11.308 s | **5.805 s** | **-48.66%** | 8.78 | **9.83** | **+12.00%** | 17 -> **0** | 85,637 -> **19,836** (4.32×) |
| `cmp-c8` | `rc / fix / fix / rc` | **PASS** | 18.524 s | **8.901 s** | **-51.95%** | 16.751 s | **9.953 s** | **-40.58%** | 9.18 | **9.94** | **+8.23%** | 17 -> **0** | 125,122 -> **28,676** (4.36×) |
| `cmprev-c8` | `fix / rc / rc / fix` | **PASS** | 20.338 s | **8.063 s** | **-60.36%** | 18.178 s | **7.855 s** | **-56.79%** | 9.08 | **10.28** | **+13.30%** | 21 -> **0** | 127,892 -> **14,301** (8.94×) |
| `cmpbase-c4` | `base / fix / fix / base` | **PASS** | 10.759 s | **5.356 s** | **-50.22%** | 9.119 s | **5.358 s** | **-41.24%** | 9.08 | **9.92** | **+9.25%** | 3 -> **0** | 74,753 -> **13,223** (5.65×) |

### 4.2 Per-Launch Breakdown (All 20 Cold Launches)

| Tag | Startup (s) | Cold H0 Tail (s) | Cold H0 Dec (tok/s) | Warm Tail (s) | Warm Dec (tok/s) | Warm E2E (tok/s) | Accept % | CPU Miss % | Stalls >=500ms | Max Gap (s) | ZFS `d_pm` | NVMe Read (MB) | Min Free VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cmp-c4-rc-D0` | 4.29 | 14.36 | 10.13 | 13.73 | 10.35 | 8.31 | 55.54% | 98.27% | 7 | 5.213 | 525,039 | 97,528.9 | 10,805 |
| `cmp-c4-fix-D1` | 5.05 | **5.71** | **12.46** | **5.80** | **12.52** | **9.81** | 55.54% | 98.27% | **0** | **0.206** | **6,025** | **16,517.9** | 10,805 |
| `cmp-c4-fix-D2` | 4.02 | **5.44** | **12.65** | **5.88** | **12.47** | **9.76** | 55.54% | 98.27% | **0** | **0.263** | **2,234** | **14,321.5** | 10,805 |
| `cmp-c4-rc-D3` | 4.74 | 12.81 | 10.67 | 13.59 | 10.51 | 8.39 | 55.54% | 98.27% | 9 | 5.178 | 549,435 | 95,787.4 | 10,805 |
| `cmprev-c4-fix-D0` | 5.73 | **5.54** | **12.53** | **5.51** | **12.66** | **9.91** | 55.54% | 98.27% | **0** | **0.181** | **5,550** | **17,480.3** | 10,805 |
| `cmprev-c4-rc-D1` | 4.40 | 16.01 | 10.04 | 12.75 | 10.73 | 8.55 | 55.54% | 98.27% | 11 | 4.747 | 509,223 | 89,668.9 | 10,805 |
| `cmprev-c4-rc-D2` | 7.16 | 13.74 | 10.46 | 9.86 | 11.41 | 9.00 | 55.54% | 98.27% | 6 | 4.945 | 476,293 | 81,604.5 | 10,805 |
| `cmprev-c4-fix-D3` | 4.69 | **5.42** | **12.77** | **6.10** | **12.43** | **9.75** | 55.54% | 98.27% | **0** | **0.197** | **6,438** | **22,192.6** | 10,805 |
| `cmp-c8-rc-D0` | 4.98 | 13.07 | 10.87 | 16.84 | 10.25 | 9.13 | 71.75% | 98.19% | 9 | 4.202 | 698,328 | 122,645.0 | 10,035 |
| `cmp-c8-fix-D1` | 5.70 | **9.85** | **11.29** | **9.19** | **11.18** | **9.98** | 71.80% | 98.19% | **0** | **0.267** | **7,352** | **29,761.2** | 10,035 |
| `cmp-c8-fix-D2` | 4.71 | **7.95** | **11.58** | **10.72** | **11.07** | **9.90** | 71.78% | 98.19% | **0** | **0.419** | **5,275** | **27,590.5** | 10,035 |
| `cmp-c8-rc-D3` | 4.92 | 23.98 | 9.64 | 16.67 | 10.36 | 9.24 | 71.80% | 98.19% | 8 | 5.064 | 730,134 | 127,598.3 | 10,035 |
| `cmprev-c8-fix-D0` | 3.78 | **8.13** | **11.57** | **7.68** | **11.58** | **10.33** | 71.80% | 98.19% | **0** | **0.133** | **451** | **11,643.1** | 10,035 |
| `cmprev-c8-rc-D1` | 3.78 | 19.64 | 10.23 | 17.02 | 10.25 | 9.13 | 71.74% | 98.19% | 6 | 4.835 | 703,804 | 124,726.8 | 10,035 |
| `cmprev-c8-rc-D2` | 4.89 | 21.04 | 9.98 | 19.34 | 10.07 | 9.02 | 71.77% | 98.19% | 15 | 4.065 | 744,356 | 131,056.3 | 10,035 |
| `cmprev-c8-fix-D3` | 4.99 | **8.00** | **11.44** | **8.03** | **11.47** | **10.24** | 71.80% | 98.19% | **0** | **0.155** | **6,314** | **16,958.5** | 10,035 |
| `cmpbase-c4-base-D0` | 3.94 | 13.49 | 10.57 | 10.32 | 11.24 | 8.91 | 55.54% | 98.27% | 3 | 5.525 | 453,779 | 78,996.3 | 10,793 |
| `cmpbase-c4-fix-D1` | 4.97 | **5.42** | **12.62** | **5.34** | **12.70** | **9.94** | 55.54% | 98.27% | **0** | **0.184** | **6,101** | **15,167.4** | 10,805 |
| `cmpbase-c4-fix-D2` | 3.58 | **5.29** | **12.82** | **5.38** | **12.66** | **9.91** | 55.54% | 98.27% | **0** | **0.153** | **1,686** | **11,277.8** | 10,805 |
| `cmpbase-c4-base-D3` | 3.77 | 8.03 | 11.84 | 7.91 | 11.85 | 9.25 | 55.54% | 98.27% | 0 | 0.283 | 426,117 | 70,510.2 | 10,793 |

---

## 5. Safety & Operational Guardrails

- **Zero crashes, zero fallbacks, zero OOMs** across all 33 launches (13 Tier-1 parity + 20 ABBA).
- **`dm_device=True`** confirmed on 100% of `host_moe_plan=0` launches.
- **VRAM headroom:** `min_free_mib = 10,805 MiB` at `c=4` (identical to `4e74c440`, `+12 MiB` over `7e145fe3`), `10,035 MiB` at `c=8`.
- **Root filesystem floor:** `>= 16.49 GB` (`16,489,033,728 B`) free on `/` across every 0.6 s sample throughout all 33 launches (strictly above the `16.00 GB` floor).
- **Second GPU isolation:** Container strictly mapped `--device nvidia.com/gpu=0` with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` and asserted `test -c /dev/nvidia0 && test ! -e /dev/nvidia1` on every launch (`all_vault_unchanged=True`).

## 6. Artifact Index

- `gate_pass.json` — `fast_gate.py --tier 1 --quality-mode exact --parity-first` receipt (`PASS`, 6144/6144 external reference match).
- `tier1_parity/` — `armB-dec_moe_parity-a3b.json`, `gate-batchAA-S128-summary.json`, `gate-batchspec-S128-summary.json`, `all-ids.jsonl`.
- `tier23_abba/abba155-analysis.json` — Complete structured bracket, pooled two-order, ZFS/NVMe I/O, and safety analysis.
- `harness/` — Reproducible scripts (`run-b9436f.sh`, `armB155.py`, `gate155.py`, `measure155.py`, `abba155.py`, `analyze155.py`).
- `run-logs.tar.gz` (not published) — Raw structured JSON, engine stderr, 0.6 s GPU CSVs, ZFS/NVMe I/O snapshots, and disk/isolation checks for all 33 launches.
