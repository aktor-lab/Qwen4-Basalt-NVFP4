# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128/S256 low-cache): upstream `0b319831` QSA + session-cache fixes `87f04e88` vs toolchain-matched parent `20031013` and 16 GB RC2 champion `6278d542` (internal run)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: KEEP against the parent (complete + promote). This is the third card to give an archive KEEP, after sm_121 (internal run) and the PRO 4500 (internal run). It is not a 16 GB champion.**
>
> - **Parity is exact.** Gate 1 is `fast_gate.py --tier 1 --parity-first --quality-mode exact`, run at both S128 and S256. It matched **10,496 / 10,496** candidate token IDs against the parent in the same config:
>   - spec 0: 3,840.
>   - spec 8: 6,656, made up of MTP and external NVFP4 DFlash2 t=16.
>   - Across all 35 gating runs, **17,920 / 17,920** tokens match the spec-0 oracle.
> - **Against the parent `20031013` (CAS `44a9f3cb`, same toolchain), the candidate is throughput-neutral.** No cell has a *separated* regression above 2% (every candidate launch below every parent launch). The c=8 warm agg decode is **+4.51%** at S128 and **−1.99%** at S256.
> - **The weakest cell is S256 c=8 cold H0 decode at −3.33% on the mean.** This makes the 2%-bar `fast_gate --tier 2` S256 H0 variant FAIL, so it is flagged here. It is not order-consistent: o1 gives +0.23% and o2 gives −6.99%, and the median is −2.03%. The arms overlap, and both arms are in the pre-`1f760013` ZFS stall regime, with 4–10 stalls of ≥500 ms and 90–110 GiB of NVMe reads per c=8 launch.
>   - The other three Tier-2 variants PASS: S128 warm, S128 H0 and S256 warm.
> - **Against the 16 GB RC2 champion `6278d542` (internal run KEEP), the candidate is clearly slower:**
>   - c=8 decode is **−17.5% to −21.8%**, with clean separation in every c=8 cell at both slot counts.
>   - c=1 warm decode is −21.6% to −32.7%.
>   - The candidate line does not contain `1f760013`, the cold-mmap `MADV_WILLNEED` readahead fix. The champion's NVMe reads are 16–18 GiB per c=8 launch with 0 stalls, against 97–110 GiB for the candidate and parent.
>   - **For 16 GB:** carry the `0b319831` QSA and session-cache fixes onto RC2 `6278d542` rather than shipping `87f04e88` itself.
> - **Production IDs match across all three arms** at every slot count and every c. Candidate vs parent diverges in 0 / 4 and 0 / 32 streams, and candidate vs champion also in 0 / 4 and 0 / 32.

Queue item: Internal run. The card is `queue/basalt-sm120/015-upstream-0b319831-qsa-fixes-sm121-sm120-cross-brain0-16gb.json` (`tier_class: exact`, `RTX 5060 Ti box`, `lease_epoch=14`).

## Binaries and setup

| Role | Commit | CAS / binary SHA-256 (verified on RTX 5060 Ti box) |
|---|---|---|
| Candidate (B) | `87f04e88fb8f2d97805534b532bc513b105317c0` (`private lab engine` `opt/qwen4-upstream-0b319831-qsa-fixes`) | `33f5f8bf50d6412b3fa4cb7667e1db90fc3dabd5c628f6f82b21a1754704332d` |
| Parent (A) | `20031013d03097fde405d85559640d06bfeb8912`, toolchain-matched rebuild (CUDA 13.4.92 + g++-15, internal run) | `44a9f3cb7aa12b181c00238e05274247c93f5b2f3a9a7bca72373a9ebc9cc293` |
| Champion (R) | `6278d54247f615a6103b7b917b87d6d173cfa13d` (Unified RC2, 16 GB champion, internal run) | `a47d58bbc9809a7a7ae15f059e13b695d5f1ec0420c3652a3b64054925b97b0f` |

- **No builds and no kernel edits.**
  - A and B are the pre-built `sm_120a` CAS artifacts from `rtxpro4500:~/.cache/qwen4-cas/`. They were streamed to RTX 5060 Ti box through the jump host and their SHA-256 was checked on arrival (`tier1_parity/binaries.sha256`). Their manifests are in `tier1_parity/cas-manifest-*.json`.
  - R is the same `a47d58bb` binary used in internal run.
- **Toolchain check:** the CAS manifests predate the internal run `toolchain` block, so `fast_gate` and `gpu_run` report the check as `status: unknown` (not refused). The match is established by internal run, which built `44a9f3cb` with the candidate's exact toolchain.
  - The champion `a47d58bb` was built in a different (RTX PRO 6000 box) toolchain. The candidate-vs-champion comparison is therefore the champion as shipped, not a kernel-level A/B.
- **glibc:** all three CAS need `GLIBC_2.43`. Every arm ran on the same pre-built glibc 2.44 overlay from internal run (`tier1_parity/glibc244.sha256`), so the comparison is matched.
- **Hardware and isolation:** NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0 only.
  - The env was `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` with CDI `nvidia.com/gpu=0`. The container asserts that `/dev/nvidia1` is absent, and GPU 1 (Vault) was never touched or probed.
  - The container ran `python:3.12-slim` with `--memory=15g --memory-swap=15g`.
  - All staging, logs and `TMPDIR` lived under `<work>/qwen4-bench/run/` on ZFS `/home`. The runner aborts if `/` drops below 16 GB free. The minimum seen was 16,455,385,088 B.
- **Low-cache 16 GB recipe (all arms), as in internal runs:**
  ```
  --kv int8 --kv-resident 0 --expert-cache {128|256} --ple-io direct --mmap-experts
  --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8
  --prefill-cpu-share 0 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0
  --max-context 8192 --exp a3b_down_stream_min=65,host_moe_plan={0|1}[,df2_max_t=16,df2_solo_policy=0]
  ```
  - Gate 1 adds `--deterministic-parity`.
  - The bench uses `--spec 8 --dflash2 /dflash2` with `host_moe_plan=0` (device tail).
- **Orchestration:** every launch went through `qwen4/tools/gpu_run.py run --gpu RTX 5060 Ti box --lease-epoch 14 --profile iterate`:

  | Job | Duration |
  |---|---:|
  | `gate1` | 1,303 s |
  | `bench` | 3,947 s (40 launches, all `OK`) |
  | `gate2` | 42 s (cached parity plus perf adapter) |

  No manual polling was used.

## 1. Gate 1: exact parity-first (`tier1_parity/`)

Harness: `harness/gate249.py`, adapted from `gate233.py`. It loops over slots 128 and 256.

- **Oracle:** the parent's spec-0 run in the same mode and at the same slot count.
- **Each candidate run must equal both** the parent run of the same config and that oracle.
- **Fail-closed:** the gate aborts on the first mismatch.

| Slots | Config (c=1 solo 3×128, c=4 BGEN 4×128) | Candidate vs parent | CPU misses / lookups (both arms) | Round groups | Drafts |
|---:|---|---:|---:|---|---:|
| 128 | spec 0 solo / c=4 device A, A/A / host | 384 + 512×3 + 512 | 116,180 / 122,880; 624,751 / 653,760 | `[128,0,0,0]` | — |
| 128 | MTP solo / c=4 device A, A/A | 384 + 512×2 | 402,014 / 418,240; 662,517 / 692,800 | `[76,0,0,0]` | 220/1,141; 231/290 |
| 128 | DFlash2 t=16 solo / c=4 device A, A/A / host | 384 + 512×3 | 285,919 / 298,880; 719,090 / 751,040 | `[60,0,0,0]` | 271/809; 321/488 |
| 256 | spec 0 solo / c=4 device A, A/A / host | 384 + 512×3 | 109,364 / 122,880; 600,332 / 653,760 | `[128,0,0,0]` | — |
| 256 | MTP solo / c=4 device A, A/A | 384 + 512×2 | 370,866 / 405,440; 634,744 / 690,560 | `[79,0,0,0]` | 224/1,106; 229/289 |
| 256 | DFlash2 t=16 solo / c=4 device A, A/A / host | 384 + 512×3 | 276,416 / 306,560; 691,551 / 751,680 | `[61,0,0,0]` | 265/830; 322/492 |
| | **Candidate total** | **10,496 / 10,496** | | | |

- All 35 gating runs, parent and candidate, match the spec-0 oracle: **17,920 / 17,920**.
- CPU misses, round groups, verify rows (2–16) and drafts are identical between arms. Minimum free VRAM is identical to within 4 MiB.
- **Champion, informational (S128, c=4 device):** spec 0 is 512/512 and DFlash2 t=16 is 512/512 against the parent oracle. It has 719,408 misses and 321/489 drafts, the same as internal run.
- `fast_gate` returned `PASS` (`gate1_pass.json`).

## 2. Gate 2: three-arm two-order bracket (`tier2_aba/`)

Harness: `harness/bench249.py` drives `measure249.py`, which uses the internal runs wire protocol. Analysis is done by `analyze249.py`, and `perf249.py` is the `fast_gate` adapter.

- **Launches:** each launch is a fresh process. It serves a cold H0 request, then 3 warm-steady requests.
- **Prompts:** 2,048-token calibrated prompts with zero prefix reuse, plus 128 greedy tokens, at `--max-context 8192` (the "8K" profile). Prefill was not profiled.
- **Orders, per slot count and c=1/8:**
  - o1 = A B R B A.
  - o2 = R B A B R.
  - The candidate is sandwiched in every pair, which gives n = 3 (A), 4 (B) and 3 (R).
- **RAM guard:** MemAvailable must be ≥12 GiB before each launch. Every launch passed, at 17–19 GiB.

### Pooled means (tok/s)

C/P and C/R give the mean delta. "sep" means every candidate launch is below every champion launch.

| Slots | c | Metric | Parent A | Cand B | Champ R | B vs A (median; o1, o2) | B vs R |
|---:|---:|---|---:|---:|---:|---|---:|
| 128 | 1 | warm agg decode | 45.62 | 47.69 | 70.86 | +4.53% (med +4.53%; +9.50%, −6.89%) | −32.70% sep |
| 128 | 1 | cold H0 agg decode | 42.32 | 43.31 | 55.01 | +2.33% (med −6.43%; +42.70%, −35.98%) | −21.26% |
| 128 | 1 | warm E2E | 18.36 | 18.81 | 25.32 | +2.45% (med +4.78%; +5.81%, −5.07%) | −25.73% sep |
| 128 | 8 | warm agg decode | 26.51 | 27.71 | 34.32 | **+4.51%** (med +4.30%; +3.09%, +5.65%) | **−19.26% sep** |
| 128 | 8 | cold H0 agg decode | 26.05 | 25.89 | 31.88 | −0.64% (med −0.74%; +2.39%, −6.12%) | −18.81% sep |
| 128 | 8 | warm E2E | 24.24 | 25.16 | 31.28 | +3.82% (med +3.89%; +2.56%, +4.90%) | −19.56% sep |
| 256 | 1 | warm agg decode | 61.95 | 65.29 | 83.29 | +5.40% (med +0.35%; −0.86%, +0.11%) | −21.61% sep |
| 256 | 1 | cold H0 agg decode | 54.00 | 67.50 | 71.42 | +25.01% (med −2.09%; +42.99%, −1.60%) | −5.48% |
| 256 | 1 | warm E2E | 22.29 | 22.39 | 27.35 | +0.41% (med −0.69%; −3.83%, −0.15%) | −18.16% sep |
| 256 | 8 | warm agg decode | 27.12 | 26.58 | 33.99 | **−1.99%** (med +0.09%; −3.59%, +0.99%) | **−21.79% sep** |
| 256 | 8 | cold H0 agg decode | 29.20 | 28.23 | 34.22 | **−3.33%** (med −2.03%; +0.23%, −6.99%) | −17.50% sep |
| 256 | 8 | warm E2E | 24.80 | 24.36 | 31.03 | −1.75% (med +0.51%; −3.06%, +0.76%) | −21.48% sep |

- **c=1 cold H0 is not usable here.** One parent launch at each slot count (19.3 and 21.4 tok/s) is a ZFS cold-cache outlier, which explains the ±40% order swings. Use the medians for these cells.
- **Stalls of ≥500 ms per launch at c=8:**
  - S128: A 4/6/4, B 2/7/3/2, R 0/0/0.
  - S256: A 4/8/5, B 5/5/5/10, R 0/0/0.
- **NVMe reads per c=8 launch:** 89–110 GiB for A and B, against 16–18 GiB for R.
- **Acceptance** is identical across arms: 68.05% at S128 c=8 and 67.95% at S256 c=8.
- **Minimum free VRAM** is identical across arms: 10,375 MiB at S128 c=8 and 10,159 MiB at S256 c=8.
- There was no OOM, crash, ERR or BWAIT, and the device tail ran in every launch.

### `fast_gate.py --tier 2 --parity-first --quality-mode exact --max-regression-pct 2` (champion = parent pooled means)

| Variant | c=1 | c=8 | Status |
|---|---|---|---|
| S128 warm agg decode | 45.62 → 47.69 (+4.53%) | 26.51 → 27.71 (+4.52%) | PASS |
| S128 cold H0 agg decode | 42.32 → 43.31 (+2.33%) | 26.05 → 25.89 (−0.64%) | PASS |
| S256 warm agg decode | 61.95 → 65.29 (+5.40%) | 27.12 → 26.58 (−1.99%) | PASS |
| S256 cold H0 agg decode | 54.00 → 67.50 (+25.01%) | 29.21 → 28.23 (**−3.34%**) | **FAIL** (mean bar; not separated, orders +0.23% / −6.99%) |

## 3. Interpretation

- **Correctness:** `87f04e88` is token-identical to its toolchain-matched parent on the 16 GB low-cache recipe at S128 and S256. That covers spec 0, MTP and DFlash2 t=16, c=1 solo and c=4 BGEN, device and host tails, deterministic scheduling, and production scheduling at c=1 and c=8. It matches the sm_121 (internal run) and PRO 4500 (internal run) results.
- **Speed vs parent:** throughput-neutral within this host's stall-regime noise, with per-launch σ of about 5–10%.
  - The QSA-indexer kernel changes from internal run Tier 0 are not on the 16 GB decode critical path. Decode here is dominated by mmap'd CPU-expert misses, and the CPU-miss counts are identical between arms (Gate 1).
  - internal run's −5.73% c=8 cold-H0 REJECT was against `54714cdb`, so it does not carry over to this A/B.
- **Speed vs 16 GB champion:** the candidate line sits on `20031013` and lacks RC2's `1f760013` cold-mmap fix. It therefore trails RC2 by about 20% at c=8, for the same reason RC1 did in internal run.
- **Recommendation:**
  1. Settle internal run as complete and promote, by the settle rule: exact parity and no separated >2% regression vs the parent.
  2. For the 16 GB release, cherry-pick `0b319831` onto RC2 `6278d542` and re-gate on RTX 5060 Ti box. The stall-free base makes 1% resolvable there.
  3. Re-check the S256 c=8 cold-H0 cell on that base.

## Files

- `harness/`:
  - Runner: `run-3311bb.sh`, with the glibc 2.44 bind-mounts.
  - Parity gate: `gate249.py`, with `identity.py` and `greedy_identity.py`.
  - Measurement: `measure249.py`.
  - Bracket driver: `bench249.py`.
  - Analysis: `analyze249.py`.
  - Perf adapter: `perf249.py`.
  - Fixture IDs.
- `tier1_parity/`:
  - `gate1_pass.json` (fast_gate).
  - Gate summaries: `gate-spec0-S128-256-summary.json` and `gate-spec8-S128-256-summary.json`.
  - `all-ids.jsonl`.
  - `binaries.sha256`, `glibc244.sha256` and the CAS manifests.
- `tier2_aba/`:
  - `bench249-analysis.json`.
  - The four `gate2-*.json` fast_gate results.
  - The `gpu_run` job receipts.
- `results.json`: a machine-readable summary.
- **Raw run logs** stay on RTX 5060 Ti box under `qwen4-bench/run/logs/` and are not committed (`*.tar.gz` is gitignored). They hold every engine log, GPU 0 monitor CSV, root-disk samples, RAM samples, ZFS/NVMe I/O snapshots and per-launch JSON result.
