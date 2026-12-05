# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128 partial residency): Optbot #189 RC1 slot-0 / M-RoPE / CMA-THP / fp4_fused fixes `20031013` vs `54714cdb` (Item #233)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: REJECT.**
>
> - **Parity is exact.** Tier 1 parity-first passes: every candidate token matches the baseline and the spec-0 oracle.
> - **Tier 2 fails the 1% decode bar.** Cold first-request (H0) decode at c=8 is **−5.73%** in the clean pool, and all three clean bracket orders are negative.
> - **The host-RAM fixes show no measurable benefit on this host.**
>
> - **Gate 1, exact parity-first: PASS.** `fast_gate.py --tier 1 --parity-first --quality-mode exact` matched **5,248 / 5,248** candidate token IDs against the baseline of the same config:
>   - spec 0: 1,920.
>   - spec 8: 3,328, split between MTP (1,408) and external NVFP4 DFlash2 `df2_max_t=16,df2_solo_policy=0` (1,920).
>   - All 19 runs, base and candidate, match the baseline spec-0 oracle: **5,632 / 5,632**.
>   - CPU misses, round groups, verify rows (2–16), drafts (MTP 231/290, DF2 321/488) and min free VRAM are identical between arms.
>   - The `22d2323f` verify-window M-RoPE fix is therefore token-neutral on these fixtures.
> - **Gate 2: `fast_gate.py --tier 2` FAIL at `stage1_perf`** (champion = baseline pooled means, `--max-regression-pct 1`):
>   - c=1 cold H0 decode: 56.58 → 59.28 (+4.79%, pass).
>   - c=8 cold H0 decode: 24.99 → 23.56 (**−5.73%**, fail).
> - **Cold c=1/4/8 decode ABBA (2,048-token calibrated prompt + 128 tokens, DFlash2 t=16, device tail, production scheduling, prefill not measured).** These are pooled means, A = `54714cdb` and B = `20031013`:
>
>   | c | n/arm | Cold H0 agg decode tok/s | Warm agg decode tok/s | Cold H0 E2E | Warm E2E |
>   |---:|---:|---|---|---|---|
>   | 1 | 4 | 56.58 → 59.28 (+4.78%, med +5.24%) | 61.28 → 67.02 (+9.36%, med +0.60%) | +10.89% | +6.60% |
>   | 4 | 8 | 24.47 → 25.20 (+2.99%, med +1.02%) | 24.50 → 24.53 (+0.12%, **med −3.77%**) | +3.49% | −0.15% |
>   | 8 | 6 | 24.99 → **23.56 (−5.73%, med −6.54%)** | 25.51 → 26.16 (+2.56%, med +1.88%) | **−5.06%** | +2.67% |
>
>   - **Noise:** per-launch spread is ±10–20%. Both arms are in the pre-`1f760013` ZFS `MADV_WILLNEED` readahead stall regime: 1–15 stalls of ≥500 ms per launch and 80–175 GiB of NVMe reads per c≥4 launch.
>   - At c=4 the bracket order flips the sign: A/B/B/A gives +5% / +10%, B/A/A/B gives −9% / −5%.
>   - c=8 cold H0 is the only metric that is consistent across orders: −7.1%, −6.0% and −3.7%.
>   - The c=1 warm mean is lifted by one cold-cache baseline outlier (37.2). The median is +0.60%.
> - **Host RAM (the point of `ba634d8c` / `19633e8d` / `bea212fd`): no measurable change on RTX 5060 Ti box.**
>   - RTX 5060 Ti box's kernel has **no CMA** (`CmaTotal` absent), so the CMA-pageblock sizing and the `MADV_NOHUGEPAGE` paths have nothing to act on.
>   - THP is `enabled=[always]`, `defrag=[madvise]`.
>   - With `--mmap-experts --kv-resident 0` S128, the RAM expert tier is 0 GiB. The engine's page-locked share is only the 515 MiB Q8_0 token-embedding/head, and the engine reports `VmLck`/`VmPin` = 0 throughout.
>   - Engine stderr is line-for-line identical apart from numbers. The candidate prints no new pin/THP/CMA line.
>   - **Minimum MemAvailable**, clean launches: c=1 14.0 vs 14.2 GiB, c=4 14.2 vs 13.8 GiB, c=8 13.1 vs 13.0 GiB (base vs candidate). Minimum MemFree was 0.28–0.44 GiB for both arms.
>   - **Engine VmHWM:** 17.7 vs 17.6 GiB, mostly mmap file pages. RssAnon was 1.61–1.82 GiB for both arms.
>   - **System THP and reclaim counters**, summed over clean c=4 + c=8 launches (base → candidate):
>     - `thp_fault_alloc`: 4,417 → 3,074.
>     - `thp_fault_fallback`: 36,889 → 27,760.
>     - `compact_stall`: 162 → 172.
>     - direct `allocstall`: 17,615 → 12,403. This drop is in the direction the THP fix intends, but it is not reflected in decode.
>   - Decode stalls of ≥500 ms: c=4 38 → 32, c=8 46 → 49.
>   - There were **0 OOM kills, 0 crashes, 0 ERR/BWAIT**, and the device tail ran in every launch.
>   - **Startup:** c=4 is +0.74 s slower for the candidate (5.13 → 5.87 s), c=8 +0.13 s and c=1 −0.15 s.
> - **External host-RAM pressure event, which is excluded from the c=8 pool:**
>   - During the first bracket's last c=8 B/A/A/B pair, another tenant's `git` process (user `<user>`, 15.5 GB RSS) exhausted swap. MemAvailable fell to **3.6 GiB** in `baab-c8-cand-3`, with 72 stalls, 498k `pswpout`, 54k allocstalls and 352 GiB of NVMe reads.
>   - The engine's anonymous RSS stayed flat at 1.82 GiB, so the pressure was not caused by the engine.
>   - c=4 and c=8 were re-run as A/B/B/A2 + B/A/A/B2 behind an in-job RAM guard requiring MemAvailable ≥12 GiB, which every launch passed at 17.3–20.4 GiB.
>   - The contaminated c=8 B/A/A/B set is excluded. Including it gives c=8 cold H0 −2.82% and warm −0.31% (`bench233-c8-all-analysis.json`).

Queue item: Item #233 (P1 Optbot Item #189), card `queue/basalt-sm120/001-optbot189-rc1-slot0-cma-fixes-sm120.json` (`RTX 5060 Ti box`, `lease_epoch=13`). This settles only the `RTX 5060 Ti box` target. The PRO 4500 Item #206 KEEP stands, and RTX 5090 box and RTX PRO 6000 box remain queued.

## Binaries and setup

| Role | Commit | Binary SHA-256 (verified on RTX 5060 Ti box) |
|---|---|---|
| Candidate | `20031013d03097fde405d85559640d06bfeb8912` (`Maxrio9/basalt-lab` `rebase/qwen4-rc1-slot0-cma-fixes`: `22d2323f` verify-window M-RoPE, `ba634d8c` THP defrag guard, `19633e8d` CMA pageblock sizing, `bea212fd` NOHUGEPAGE pinned tiers, `3536659f` fp4_fused scratch) | `0b47770d370fd64ca0b50e5d97fddecaaa4daa974c14925e2d3f1b1b5bbe51a7` |
| Baseline | `54714cdb4437eb21bda3a18f9800921ac6688f35` | `4d9d937e4cb6c3a9adb2ae13a01dea3f5eb2bb1dea0dade54d752829efabe8eb` |

- **No builds and no kernel edits.**
  - Both binaries are the pre-built `sm_120a` CAS artifacts from `rtxpro4500:~/.cache/qwen4-cas/`, built in Item #206 (Tier-0: 3,893/3,893 cuobjdump-identical kernels).
  - They were streamed to RTX 5060 Ti box via the `RTX PRO 4500 box` jump host, and their SHA-256 was checked on arrival (`tier1_parity/binaries.sha256`).
  - Both need only `GLIBC_2.38`, so they ran on the stock container libc with **no glibc overlay**. The A/B is matched.
- **Hardware and isolation:** NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0 only.
  - The env was `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` with CDI `nvidia.com/gpu=0`. The container asserts that `/dev/nvidia1` is absent, and GPU 1 (Vault) was never touched or probed.
  - The container ran `python:3.12-slim` with `--memory=15g --memory-swap=15g` and the Item #61 CUDA 13 runtime overlay.
  - All staging, logs and `TMPDIR` lived under `<work>/qwen4-bench/item233/` on ZFS `/home`. The runner aborts if `/` drops below 16 GB free. The minimum seen was 16,463,826,944 B.
- **Model, profile and drafters:** `Qwen4-35B-A3B-NVFP4.basalt` with `qwen4exp-40x256.prof`, the built-in MTP head, and the pinned Item #61 external NVFP4 DFlash2 (`/dflash2`).
- **S128 recipe (both arms):**
  ```
  --kv int8 --kv-resident 0 --expert-cache 128 --ple-io direct --mmap-experts
  --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8
  --prefill-cpu-share 0 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0
  --max-context 8192 --exp a3b_down_stream_min=65,host_moe_plan={0|1}[,df2_max_t=16,df2_solo_policy=0]
  ```
  - Gate 1 adds `--deterministic-parity`.
  - The bench uses `--spec 8 --dflash2 /dflash2` with `host_moe_plan=0` (device tail).
- **Host-RAM telemetry (new in `run-fb7cab.sh`):**
  - Sampled every 0.6 s: `/proc/meminfo` (MemAvailable, MemFree, AnonHugePages, Mlocked, Unevictable, SwapFree) and the engine's `/proc/<pid>/status` (VmRSS, VmHWM, VmLck, VmPin, RssAnon, RssFile).
  - Captured before and after each launch: `/proc/vmstat` `thp_*`, `compact_*`, `allocstall*`, `pgmajfault`, `pswp*` and `oom_kill`.
- **Orchestration:** every launch went through `qwen4/tools/gpu_run.py run --gpu RTX 5060 Ti box --lease-epoch 13 --profile iterate`:

  | Job | Duration |
  |---|---:|
  | `item233-gate1` | 584 s |
  | `item233-bench` | 2,708 s |
  | `item233-bench2` | 2,507 s |
  | `item233-gate2` | — |

## 1. Gate 1: exact parity-first (`tier1_parity/`)

Harness: `harness/gate233.py`. The oracle is the baseline spec 0 run here, per mode. Each candidate run must equal both the baseline run of the same config and the spec-0 oracle. The gate fails closed on the first mismatch.

| Run (c=1 solo = 3 prompts × 128, c=4 BGEN = 4 × 128) | Candidate vs base, same config | vs spec-0 oracle | CPU misses / lookups | Round groups | Batch rows | Drafts |
|---|---:|---:|---:|---|---|---:|
| c=1 spec 0 (base = oracle, then candidate) | 384/384 | 384/384 | 116,180 / 122,880 | — | — | — |
| c=4 spec 0 device A, A/A B | 512/512 ×2 | 512/512 | 624,751 / 653,760 | `[128,0,0,0]` | 1,3,4 | — |
| c=4 spec 0 host | 512/512 | 512/512 | 624,751 / 653,760 | `[128,0,0,0]` | 1,3,4 | — |
| c=1 MTP | 384/384 | 384/384 | 402,014 / 418,240 | — | — | 220/1,141 |
| c=4 MTP device A, A/A B | 512/512 ×2 | 512/512 | 662,517 / 692,800 | `[76,0,0,0]` | 2,4–8 | 231/290 |
| c=1 DFlash2 t=16 | 384/384 | 384/384 | 285,919 / 298,880 | — | — | 271/809 |
| c=4 DFlash2 t=16 device A, A/A B | 512/512 ×2 | 512/512 | 719,090 / 751,040 | `[60,0,0,0]` | 2,4,6–16 | 321/488 |
| c=4 DFlash2 t=16 host | 512/512 | 512/512 | 719,090 / 751,040 | `[60,0,0,0]` | 2,4,6–16 | 321/488 |
| **Candidate total** | **5,248 / 5,248** | **5,248 / 5,248** | | | | |
| **All 19 runs (base and candidate) vs spec-0 oracle** | | **5,632 / 5,632** | | | | |

- **Min free VRAM** was identical per config: 12,389, 11,885, 11,863, 12,005, 11,435, 11,557 and 10,875–10,879 MiB.
- **Not run:** `dec_moe_parity --a3b`. It is a kernel unit test, the CAS has no test binary, and both arms have 0 `.cu` changes with cuobjdump-identical kernels (Item #206).

## 2. Gate 2: cold c=1/4/8 decode ABBA (`tier2_abba/`)

Harness: `harness/bench233.py` drives `measure233.py`. Analysis is done by `analyze233.py`, and `perf233.py` is the `fast_gate` perf adapter.

- **Launches:** each launch is a fresh process. It serves a cold H0 request (chat), then 3 warm-steady requests (thinking, code, chat). Prompts are 2,048 tokens with zero prefix reuse, plus 128 greedy tokens, using BGEN `more=1`.
- **Brackets:**
  - Bracket 1 (`item233-bench`): A/B/B/A + B/A/A/B at c=1, 4 and 8. That is 24 launches, all `OK`.
  - Bracket 2 (`item233-bench2`), RAM-guarded: A/B/B/A2 + B/A/A/B2 at c=4 and 8. That is 16 launches, all `OK`.
- **Production IDs:** identical across all launches of both arms at every c (`ids_equal_all: true`, 0/4, 0/16 and 0/32 streams diverge). Acceptance is identical: c=4 56.0%, c=8 68.05%.

### Per-launch decode (tok/s; order within each list follows the bracket positions)

| c | Metric | Base `54714cdb` | Candidate `20031013` | Per-order Δ |
|---:|---|---|---|---|
| 1 | cold H0 agg decode | 49.58, 58.34, 57.16, 61.22 | 54.39, 60.46, 61.09, 61.19 | ABBA +6.4%, BAAB +3.3% |
| 1 | warm agg decode | 37.22, 67.97, 69.21, 70.73 | 58.36, 69.11, 68.89, 71.72 | +21.2%, +0.5% |
| 4 | cold H0 agg decode | 29.57, 21.80, 28.41, 25.58, 12.05, 28.43, 22.25, 27.68 | 27.52, 30.88, 22.98, 26.60, 19.90, 27.52, 27.21, 19.02 | +13.7%, −8.2%, +17.2%, −7.4% |
| 4 | warm agg decode | 27.12, 25.34, 26.25, 25.26, 18.60, 25.97, 23.67, 23.79 | 27.18, 27.90, 22.54, 24.53, 24.11, 24.81, 24.16, 21.00 | +5.0%, −8.6%, +9.7%, −4.8% |
| 8 | cold H0 agg decode | 26.20, 27.56, 26.79, 24.26, 21.81, 23.33 | 26.43, 23.49, 23.67, 24.31, 21.81, 21.65 | −7.1%, −6.0%, −3.7% |
| 8 | warm agg decode | 26.21, 25.00, 26.88, 25.68, 25.35, 23.92 | 27.07, 25.76, 27.74, 25.74, 26.24, 24.41 | +3.2%, +1.8%, +2.8% |

`fast_gate.py --tier 2 --parity-first --quality-mode exact --max-regression-pct 1`, with the champion set to the baseline cold-H0 means: **FAIL** at `stage1_perf`.

- c=1: 56.575 → 59.282, pass.
- c=8: 24.993 → 23.561, −5.73%, fail.
- Parity stage: PASS (`tier2_abba/gate2_result.json`).

## 3. Interpretation and cherry-pick advice for RC2 `6278d542`

- **Correctness:** `20031013` is token-identical to `54714cdb` on 16 GB S128. That covers spec 0, MTP and DFlash2 t=16, c=1 solo and c=4 BGEN, and device and host tails, in both deterministic and production scheduling.
- **Speed on 16 GB:** this card has 0 `.cu` changes and identical kernels, rows, CPU-expert counts and acceptance. The decode differences are therefore well inside this host's stall-storm noise (σ ≈ 8–10% per launch). The one order-consistent signal is c=8 cold H0 at −4% to −7%, and the strict 1% gate cannot pass it. That gives REJECT on this card.
  - A plausible mechanism is `ba634d8c` withholding `MADV_HUGEPAGE` under `defrag=madvise`. Fewer THP faults (−30%) means more 4 KiB TLB pressure on the first cold pass, but this is not proven.
- **Host-RAM fixes on 16 GB:** neutral. No CMA, an empty pinned-RAM expert tier, and VmLck = 0 leave nothing for `19633e8d` / `bea212fd` to act on. `ba634d8c` lowers THP faults and direct-reclaim allocstalls by about 30%, but without a decode or stall benefit.
- **Cherry-pick onto RC2 for 16 GB?**
  - **`22d2323f` (verify-window M-RoPE):** carry it into RC2 as a latent correctness fix. It was token-neutral here and on the PRO 4500.
  - **Host-RAM commits (`ba634d8c`, `19633e8d`, `bea212fd`) and `3536659f`:** they are not worth carrying *for 16 GB*, because there is no benefit on RTX 5060 Ti box.
  - If they go into RC2 for the larger cards (PRO 4500: load/pin −43%, −0.19 GiB pinned), re-measure RC2+fixes on RTX 5060 Ti box against RC2. RC2's `1f760013` removes the ZFS stall storms (0 stalls, about ±1% per launch in Item #224), so only that baseline can resolve the c=8 cold-H0 THP question at the 1% level.

## Files

- **`harness/`:**
  - Runner with host-RAM telemetry: `run-fb7cab.sh`.
  - Parity gate: `gate233.py`, with `identity.py` and `greedy_identity.py`.
  - Measurement: `measure233.py`.
  - Bracket driver with the RAM guard: `bench233.py`.
  - Analysis: `analyze233.py`.
  - Tier-2 perf adapter: `perf233.py`.
  - Fixture IDs.
- **`tier1_parity/`:** `gate1_pass.json`, `gate-spec0-S128-summary.json`, `gate-spec8-S128-summary.json`, `all-ids.jsonl` and `binaries.sha256`.
- **`tier2_abba/`:**
  - `gate2_result.json`.
  - `bench233-final-analysis.json`: the clean pools used for the verdict.
  - Per-bracket analyses: `bench233-pooled-analysis.json`, `bench233-rerun-analysis.json`, `bench233-c4-pooled8-analysis.json`, `bench233-c8-clean-analysis.json` and `bench233-c8-all-analysis.json`.
  - Driver stdouts.
  - `gpu_run` job receipts.
- **`run-logs.tar.gz`:** every engine stderr log, the GPU 0 monitor CSV, host-RAM samples (`*.ram`), meminfo/vmstat/ZFS/NVMe snapshots, root-disk samples and per-launch JSON.
