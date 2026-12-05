# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128 partial residency): wide M=16/32/64 Q8_0 MMA LM head `4cec02b5` vs RC1 `4e74c440` (internal run)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: CONDITIONAL. Parity is exact, warm-steady speed is neutral, and there is no gain on this card.**
>
> - **Gate 1, exact parity-first: PASS.** `fast_gate.py --tier 1 --parity-first --quality-mode exact` matched **3,072 / 3,072** token IDs against the RC1 `4e74c440` oracle:
>   - spec 0: 1,536 / 1,536.
>   - spec 8 DFlash2 (`df2_max_t=16`): 1,536 / 1,536, with 321 of 488–489 drafts accepted, the same as RC1.
>   - Device-tail A/A and host-tail runs are included. The DFlash2 verify windows reached 9–16 rows, so the new wide kernel ran.
> - **Gate 2, matched A/B/A plus a reverse B/A/B check (S128, DFlash2 t=16, device tail, 2K prompt + 128 new tokens).** Warm-steady decode, pooled over 3 base and 3 candidate launches:
>   - **c=4: 24.86 → 24.93 tok/s (+0.3%).**
>   - **c=8: 27.47 → 27.26 tok/s (−0.8%).**
>   - E2E: +0.7% at c=4 and −1.1% at c=8.
>   - **c=1 (A/B/A only): 39.97 → 40.54 tok/s (+1.4%)**, E2E +1.2%.
>   - The token IDs of every timed request are identical across all 15 launches.
> - **Flag: the cold first batch (H0) at c=8 reads −7.6%** (25.83 → 23.87 tok/s). All 3 candidate launches fall below all 3 base launches. Those candidate launches also had more ZFS readahead stalls of ≥500 ms (12/6/10 vs 3/7/3). At c=4 the cold H0 reads +1.1%.
> - **The A/B/A bracket alone was misleading.** At c=4 it read −5.4%; the reverse order read +16.4%. The slow launch is the one in the middle of the bracket, whichever binary it is. This is the known ZFS `MADV_WILLNEED` stall noise from internal run, which both binaries still have because neither includes the `1f760013` fix.
> - **Minimum free VRAM: 10,375 MiB** for the candidate vs 10,397 MiB for the base at c=8. At c=4 it was 11,031 vs 11,023 MiB, and at c=1 it was 11,501 MiB for both. There was no OOM, no crash and no ERR/BWAIT. The device tail ran in every launch. Root `/` kept ≥16.48 GB free. GPU 1 (Vault) was never touched.
> - **Interpretation:** the wide LM head saves about one 540 MB weight pass per verify window with ≥9 rows. On this card that is about 1.2 ms out of a 300–600 ms window, which is dominated by CPU-tier expert misses (~98%). A gain of 0.2–0.4% is expected and is below the noise floor. The breakthrough measured on the RTX PRO 4500, RTX PRO 6000 and GB10 needs M>8 on a bandwidth-bound card. That does not apply to the 16 GB S128 recipe at c≤8.
> - **Follow-up:** re-check cold c=8 H0 once the candidate is rebased onto the `1f760013` MADV fix, where the stalls disappear. If the −7.6% survives without stalls, treat it as a regression on this card.

Queue item: Internal run, card `queue/basalt-sm120/015-lm-head-q80-mma-wide-m64-sm120-brain0-16gb.json` (`RTX 5060 Ti box`, `lease_epoch=10`).

## Binaries and setup

| Role | Commit | Binary SHA-256 (verified on RTX 5060 Ti box) |
|---|---|---|
| Candidate | `4cec02b51f78600f31088c925dfa4a4ed8fbbda9` (lm-head-q80-mma-wide-m64-sm120) | `73538289a77b04ed2a8d1257eac6fcf8137bae9cfb413b2ff6ce65f32390f84e` |
| Baseline (RC1) | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |

- **No builds and no kernel edits.** Both binaries are the pre-built `sm_120` CAS artifacts from the RTX PRO 4500 box `qwen4-cas` cache. They were streamed to RTX 5060 Ti box and checked against their SHA-256 on arrival (`tier1_parity/binaries.sha256`).
- **CAS packaging defect, worked around without a build.** The candidate CAS binary needs `sqrtf@GLIBC_2.43`. It was relinked on RTX PRO 4500 box (Arch, glibc 2.44), even though its manifest claims the RC1 Ubuntu 24.04 toolchain. The first launch in the `python:3.12-slim` container (Debian glibc 2.41) therefore failed with `GLIBC_2.43 not found`. That failed run is kept in `run-logs.tar.gz` under `failed-glibc/`.
  - **Workaround:** the pre-built glibc 2.44 `ld-linux-x86-64.so.2`, `libc.so.6` and `libm.so.6` from RTX PRO 4500 box are bind-mounted read-only into the container (`tier1_parity/glibc244.sha256`). **Both arms ran on this same glibc**, so the A/B is matched.
  - The candidate matching the internal run oracle (recorded under glibc 2.41) also shows that the libc swap does not change token IDs.
  - **Follow-up for the build host:** CAS relinks should target the RC1 glibc ≤2.39 baseline.
- **Hardware and isolation:** NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0 only. The env was `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` with CDI `nvidia.com/gpu=0`, and the container asserted that `/dev/nvidia1` is absent. The container used `--memory=15g --memory-swap=15g` and the internal run CUDA 13 runtime overlay. All staging, logs and `TMPDIR` lived under `<work>/qwen4-bench/run/` on ZFS `/home`. Every launch went through `qwen4/tools/gpu_run.py run --gpu RTX 5060 Ti box --lease-epoch 10 --profile iterate`.
- **Model, profile and drafter:** `Qwen4-35B-A3B-NVFP4.basalt` with `qwen4exp-40x256.prof` (sha256 `ac2ea854…`), unchanged. The external DFlash2 drafter is the pinned internal run directory.
- **S128 recipe (all arms):**
  ```
  --kv int8 --kv-resident 0 --expert-cache 128 --ple-io direct --mmap-experts
  --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8
  --prefill-cpu-share 0 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0
  --max-context 8192 --dflash2 /dflash2
  --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0
  ```
  Gate 1 adds `--deterministic-parity`.
- **Flags outside the engine:** `--answer-room 0` and `--calibrate-prompts` are serve-layer / `speed_receipt.py` options that the raw engine wire protocol does not take. Their intent is met directly: no answer-room reserve is applied, and the prompts are calibrated to exactly 2,048 tokens per stream.

## 1. Gate 1: exact parity-first (`tier1_parity/`)

Harness: `harness/gate196.py`, driven by `fast_gate.py --candidate 4cec02b5… --track basalt --arch sm_120 --tier 1 --parity-first --quality-mode exact`.

- **Workload:** S128, c=4 real BGEN (`more=1`). Fixtures are conv/struct/prose/code with 128 greedy tokens per slot. Every arm started as a cold process.
- **Oracle:** Internal run `all-ids.jsonl`. It was produced by the same RC1 binary `72cc3331…`, so it is the baseline's own output.
- **Fail-closed:** the gate aborts on the first mismatch.

| Run | vs base, same tag | vs spec-0 oracle | CPU misses | Device tail | Round groups | Batch rows | Drafts | Min free MiB |
|---|---:|---:|---:|---|---|---|---:|---:|
| spec 0 device A | 512/512 | 512/512 | 624,751 / 653,760 | yes | `[128,0,0,0]` | 1,3,4 | — | 11,883 |
| spec 0 device B (A/A) | 512/512 | 512/512 | 624,751 / 653,760 | yes | `[128,0,0,0]` | 1,3,4 | — | 11,883 |
| spec 0 host | 512/512 | 512/512 | 624,751 / 653,760 | — | `[128,0,0,0]` | 1,3,4 | — | 11,863 |
| DFlash2 t=16 device A | 512/512 | 512/512 | 719,090 / 751,040 | yes | `[60,0,0,0]` | 2,4,6–16 | 321/488 | 10,881 |
| DFlash2 t=16 device B (A/A) | 512/512 | 512/512 | 719,090 / 751,040 | yes | `[60,0,0,0]` | 2,4,6–16 | 321/488 | 10,881 |
| DFlash2 t=16 host | 512/512 | 512/512 | 719,408 / 751,360 | — | `[60,0,0,0]` | 2,4,6–16 | 321/489 | 10,815 |
| **Total** | **3,072 / 3,072** | **3,072 / 3,072** | | | | | | |

The `fast_gate.py` result was `PASS` (`unlocks_tier2: true`): spec_0 1,536 and spec_8 1,536 matched tokens. Each figure in the table is identical to the internal run RC1 values.

## 2. Gate 2: matched A/B/A plus reverse B/A/B (`tier2_aba/`)

Harness: `harness/measure196.py`, which is the internal run wire protocol with a shorter context per the owner directive to skip long prefill, plus `aba196.py`, `analyze196.py` and `pool196.py`.

- **Launches:** each launch is a new process and serves 4 requests: a cold H0 (chat) and 3 warm-steady requests (thinking, code, chat).
- **Prompts:** 2,048 tokens per stream, with deterministic padding and zero prefix reuse, plus 128 greedy tokens. Every stream of a batch is submitted with BGEN `more=1`.
- **Order:** A/B/A (`base/cand/base`) at c=1, 4 and 8, then a reverse B/A/B (`cand/base/cand`) at c=4 and 8.

Metric definitions:

- **agg decode** = (generated − streams) / (last token − first token).
- **stream decode** = sum of per-stream decode rates.
- **E2E** = generated / (submit → last token).
- **warm** = mean of the 3 warm-steady requests.

### 2a. Pooled two-order result (base n=3, candidate n=3 at c=4/8; base n=2, candidate n=1 at c=1)

| c | Warm agg decode tok/s | Warm E2E tok/s | Warm stream decode | Cold H0 agg decode | Cold H0 E2E | Stalls ≥500 ms (base / cand) | Min free VRAM MiB (base / cand) |
|---:|---|---|---|---|---|---|---|
| 1 | 39.97 → **40.54 (+1.43%)** | 17.01 → 17.22 (+1.20%) | 39.97 → 40.54 | 37.60 → 53.91 (+43%, noise) | 16.80 → 20.48 | 3,1 / 1 | 11,501 / 11,501 |
| 4 | 24.86 → **24.93 (+0.29%)** | 21.00 → 21.15 (+0.72%) | 45.38 → 44.84 (−1.19%) | 23.29 → 23.55 (+1.11%) | 20.06 → 20.17 (+0.56%) | 0,4,9 / 8,4,7 | 11,023 / 11,031 |
| 8 | 27.47 → **27.26 (−0.78%)** | 25.05 → 24.78 (−1.09%) | 69.06 → 67.24 (−2.64%) | **25.83 → 23.87 (−7.60%)** | 23.72 → 22.03 (−7.11%) | 3,7,3 / 12,6,10 | 10,397 / **10,375** |

DFlash2 acceptance per window was identical for base and candidate: 56.0% at c=4 and 68.0% at c=8. The token IDs of all 4 requests are identical across every launch in both brackets at c=1, 4 and 8.

### 2b. Per launch

| Tag | Arm | Startup s | H0 agg dec | H0 E2E | Warm agg dec | Warm stream dec | Warm E2E | Warm tail s | Warm TTFT s | Accept % | Stalls ≥500 ms | Max gap s | Min free MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| aba-c1-base-0 | base | 4.82 | 19.56 | 11.92 | 30.06 | 30.06 | 15.23 | 5.41 | 3.76 | 60.5 | 3 | 5.00 | 11501 |
| aba-c1-cand-1 | cand | 3.89 | 53.91 | 20.48 | 40.54 | 40.54 | 17.22 | 4.53 | 3.93 | 81.9 | 1 | 6.26 | 11501 |
| aba-c1-base-2 | base | 5.00 | 55.65 | 21.68 | 49.88 | 49.88 | 18.79 | 3.98 | 3.80 | 76.8 | 1 | 5.66 | 11501 |
| aba-c4-base-0 | base | 4.87 | 28.10 | 23.65 | 27.56 | 53.68 | 22.77 | 9.07 | 13.68 | 56.0 | 0 | 0.36 | 11023 |
| aba-c4-cand-1 | cand | 5.56 | 22.96 | 19.80 | 25.19 | 45.34 | 21.50 | 11.51 | 13.01 | 56.0 | 8 | 4.87 | 11045 |
| aba-c4-base-2 | base | 4.18 | 21.17 | 18.46 | 25.71 | 49.43 | 21.66 | 10.93 | 13.48 | 56.0 | 4 | 5.56 | 11035 |
| bab-c4-cand-0 | cand | 4.86 | 27.79 | 23.28 | 24.94 | 45.29 | 21.05 | 11.88 | 13.35 | 56.0 | 4 | 5.00 | 11031 |
| bab-c4-base-1 | base | 4.31 | 20.61 | 18.06 | 21.31 | 33.03 | 18.57 | 14.71 | 13.26 | 56.0 | 9 | 6.10 | 11035 |
| bab-c4-cand-2 | cand | 5.06 | 19.90 | 17.43 | 24.66 | 43.88 | 20.91 | 11.93 | 13.46 | 56.0 | 7 | 6.38 | 11053 |
| aba-c8-base-0 | base | 4.79 | 25.76 | 23.68 | 27.24 | 68.05 | 24.79 | 15.61 | 26.28 | 68.0 | 3 | 5.42 | 10433 |
| aba-c8-cand-1 | cand | 5.97 | 22.79 | 21.09 | 27.10 | 65.60 | 24.68 | 15.71 | 26.33 | 68.0 | 12 | 4.25 | 10375 |
| aba-c8-base-2 | base | 4.93 | 26.02 | 23.86 | 27.62 | 70.40 | 25.30 | 15.50 | 25.70 | 68.0 | 7 | 4.45 | 10433 |
| bab-c8-cand-0 | cand | 5.19 | 25.04 | 23.02 | 28.09 | 72.55 | 25.48 | 14.57 | 26.15 | 68.0 | 6 | 4.78 | 10375 |
| bab-c8-base-1 | base | 4.92 | 25.72 | 23.61 | 27.55 | 68.72 | 25.07 | 15.19 | 26.10 | 68.0 | 3 | 4.55 | 10397 |
| bab-c8-cand-2 | cand | 5.05 | 23.78 | 21.98 | 26.59 | 63.57 | 24.18 | 16.34 | 26.80 | 68.0 | 10 | 4.76 | 10375 |

Notes:

- **Single-order A/B/A was not trustworthy here.** At c=4 it read −5.41% (outside the A bracket), and the reverse B/A/B read +16.36%. In both orders the slowest launch was the middle one, and it had the most stalls. Pooling both orders gives +0.29%.
- **c=1 is not a clean signal.** It has n=1 for the candidate, the first launch of the session ran against a cold ZFS ARC, and DFlash2 acceptance in the c=1 production path varies from launch to launch (60–82%) even though the IDs are identical. The parity verdict rests on Gate 1.
- **Stalls ≥500 ms** are gaps in the batched decode tail. Internal run traced these to `FileExpertSource::advise_cpu()` `MADV_WILLNEED` readahead storms on ZFS. Both binaries carry that code; the fix is `1f760013`, which is not in either binary.
- **The only fallback line**, present in every launch of both binaries, is `fallback: glue off for the layer's experts (types 40 / 40)`. It also appears in internal runs.

## 3. Interpretation

- `4cec02b5` is **correct** on this 16 GB partial-residency card. It is token-identical to RC1 under deterministic parity (spec 0 and DFlash2, device and host tails) and in every production-scheduling request.
- **There is no throughput gain on 16 GB S128 at c≤8.** The wide kernel does run (DFlash2 verify windows of 9–16 rows), but it saves about one ~540 MB LM-head pass, roughly 1.2 ms at 448 GB/s, per window of 300–600 ms. Decode on this card is dominated by CPU-tier expert misses (~98%). This matches the other cards, where the protected c≤8 cells were neutral and the gains appeared only at c≥16 on fully resident setups.
- **Cold c=8 H0 at −7.6%** is the one measurement that leans against the candidate. It coincides with 2–4× more ZFS stalls in the same launches, and there is no mechanism by which a faster LM head adds file-backed I/O stalls. It is recorded as unresolved, not dismissed.
- **Recommendation:** do not promote this as a 16 GB-specific improvement. It is safe to carry as part of the RC stack, since parity is exact and warm-steady speed is neutral. Re-measure cold c=8 on a `1f760013`-based stack before the 16 GB recipe ships with it.

## Files

- `harness/`: runner (`run-c5f5b9.sh`, with the glibc 2.44 bind-mounts), parity gate (`gate196.py`), measurement (`measure196.py`, `identity.py`, `greedy_identity.py`), bracket driver and analysis (`aba196.py`, `analyze196.py`, `pool196.py`) and fixture IDs.
- `tier1_parity/`: `gate_pass.json` (fast_gate), per-phase gate summaries, `all-ids.jsonl`, `binaries.sha256`, `glibc244.sha256`.
- `tier2_aba/`: driver stdout for both orders, per-order analysis JSONs and `pooled196.json`.
- `run-logs.tar.gz`: every engine stderr log, GPU 0 monitor CSV, root-disk samples, ZFS/NVMe I/O snapshots and JSON result, including the first launch that failed on glibc (`failed-glibc/`).
