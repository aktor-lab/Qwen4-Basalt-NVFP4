# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128 partial residency): D-cut uniform adaptive DFlash2 verify `55cecfda` (`df2_dcut=1` vs `df2_dcut=0` vs RC1 `4e74c440`), internal run

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: REJECT for promotion on the 16 GB S128 recipe. Parity is exact, but the PRO 4500 and GB10 gains do not carry over to this card, and there is no robust +5% gain.**
>
> - **Gate 1, exact parity-first: PASS.** `fast_gate.py --tier 1 --parity-first --quality-mode exact` matched **4,224 / 4,224** candidate token IDs against RC1 `4e74c440`:
>   - spec 0: 1,408 / 1,408.
>   - spec 8 DFlash2 t=16 with `df2_dcut=0` and `df2_dcut=1`: 2,816 / 2,816.
>   - Coverage was c=1 solo GEN plus c=4 BGEN, device and host tails, and a `df2_dcut=1` A/A repeat.
>   - D-cut was active at c=4: 73 rounds instead of 60, and 242/325 drafts accepted instead of 321/488.
> - **Gate 2, matched iterate decode bracket.** The primary order was R‑A‑B‑B‑A‑R at c=1, 4 and 8, where R = RC1, A = `df2_dcut=0` and B = `df2_dcut=1`. A reverse B‑A‑R‑R‑A‑B confirmation followed at c=4 and 8. Pooled warm-steady aggregate decode was n=4 per arm at c=4/8 and n=2 at c=1:
>   - **c=1: 62.13 → 52.70 tok/s (−15.2%), which is noise.** D-cut is inert at c=1 (`min_bs=2`), the token IDs are identical, and one `dcut1` launch is an outlier at 46.4 tok/s. The other is 59.0 tok/s, which lies inside the A range of 58.0–66.3.
>   - **c=4: 25.69 → 27.32 tok/s (+6.37%; +5.50% vs RC1), not robust.** The primary order read +11.58%, but the reverse order read only **+1.05%**. The pooled mean is carried by one launch at 32.0 tok/s, the per-arm brackets overlap, and the median delta is about +2.4%.
>   - **c=8: 25.53 → 25.51 tok/s (−0.09%), neutral vs `df2_dcut=0`.** Both `55cecfda` arms are **−6.5% vs RC1** (27.27 tok/s). All 4 RC1 launches (26.5–28.8) are above all 4 `dcut0` launches (24.7–26.1), so the separation is clean.
> - **Cold H0 (first request of each fresh process), pooled:**
>   - c=4: 26.32 → 27.93 tok/s (+6.1%), but noisy: the primary order read −6.8% and the reverse order +21.4%.
>   - c=8: 25.79 → 24.78 tok/s (−3.9%; −4.2% vs RC1).
>   - c=1: 56.88 → 54.30 tok/s (−4.5%).
> - **Flag: production-scheduling token IDs diverge with `df2_dcut=1`.** This is without `--deterministic-parity`. 3 of 16 streams diverge at c=4 and 3 of 32 at c=8, and the divergence is repeatable launch to launch: identical in all 4 `dcut1` launches of both orders.
>   - In one c=8 stream the divergence starts at token 0, and that stream stops early at 45 tokens.
>   - RC1 and `dcut0` are identical across all launches.
>   - The cause is that D-cut changes the verify-window shapes (M rows), and batched-GEMM reductions are shape-dependent outside deterministic-parity mode. The same effect is the slot-reuse token-0 flip seen in internal run.
>   - It is not a correctness failure, since the deterministic gate is exact, but it means D-cut is **not production-ID-stable vs RC1**.
> - **Memory and safety:** minimum free VRAM was **10,373 MiB** for `dcut1` at c=8, vs 10,375 MiB for RC1 and `dcut0`. Root `/` kept at least **16.48 GB** free (16,480,649,216 B minimum). There was no OOM, crash, ERR or BWAIT, and the device tail ran in every launch. GPU 1 (Vault) was never touched or probed.
> - **≥+5% breakthrough on this card: NO.**

Queue item: Internal run, card `queue/basalt-sm120/015-optbot174-df2-dcut-adaptive-verify-sm120-brain0-16gb.json` (`RTX 5060 Ti box`, `lease_epoch=11`).

## Binaries and setup

| Role | Commit | Binary SHA-256 (verified on RTX 5060 Ti box) |
|---|---|---|
| Candidate | `55cecfda43f8a0f0d974c9a42e3cac5db20a7827` (`private lab engine` `opt/qwen4-rc1-dcut-adaptive-verify`) | `2d8560c6657c8e750cb2899cfc27fa08767a7bdba001b26588bd912cc8fceefc` |
| Baseline (RC1) | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |

- **No builds and no kernel edits.** The candidate is the pre-built `sm_120a` CAS artifact from RTX PRO 4500 box, built with Ubuntu 24.04, GCC 13.3.0 and CUDA 13.0.2, and Tier-0 passed with 0 `.cu` files touched. It was streamed to RTX 5060 Ti box and its SHA-256 was checked on arrival (`tier1_parity/binaries.sha256`).
- **No glibc workaround was needed.** The highest symbol version this CAS needs is `GLIBC_2.38`, so it runs directly on the container's Debian glibc 2.41, as RC1 does. This is unlike internal run.
- **Hardware and isolation:** NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0 only.
  - The env was `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0` with CDI `nvidia.com/gpu=0`, and the container asserted that `/dev/nvidia1` is absent.
  - The container ran `python:3.12-slim` with `--memory=15g --memory-swap=15g` and the internal run CUDA 13 runtime overlay.
  - All staging, logs and `TMPDIR` lived under `<work>/qwen4-bench/run/` on ZFS `/home`.
  - Every launch went through `qwen4/tools/gpu_run.py run --gpu RTX 5060 Ti box --lease-epoch 11 --profile iterate` (jobs `gate`, `bench` and `bench-baraab`).
- **Model, profile and drafter:** `Qwen4-35B-A3B-NVFP4.basalt` with `qwen4exp-40x256.prof` and the pinned internal run DFlash2 drafter (`/dflash2`).
- **S128 recipe (all arms):**
  ```
  --kv int8 --kv-resident 0 --expert-cache 128 --ple-io direct --mmap-experts
  --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8
  --prefill-cpu-share 0 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0
  --max-context 8192 --spec 8 --dflash2 /dflash2
  --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0[,df2_dcut=0|1]
  ```
  - Gate 1 adds `--deterministic-parity`.
  - The engine logged `df2_dcut enabled: min_bs=2 max_k=8 knee=8 hyst=0.020 cost=(fixed=3.50 req=0.05 mem=0.15 comp=0.35) ms`, using the built-in default cost model.
  - `--answer-room 0` is a serve-layer option. Its intent is met directly: no answer-room reserve is applied.
  - Prefill was skipped per owner policy. It happens only as part of the 2,048-token calibrated prompts and is not measured.

## 1. Gate 1: exact parity-first (`tier1_parity/`)

Harness: `harness/gate210.py`, driven by `fast_gate.py --candidate 55cecfda… --track basalt --arch sm_120 --tier 1 --parity-first --quality-mode exact`.

- **Oracles:**
  - c=4: the internal run RC1 `all-ids.jsonl`, produced by the same binary `72cc3331…`.
  - c=1: a fresh RC1 spec 0 solo run made here.
- **Fail-closed:** the gate aborts on the first mismatch.

| Run | vs RC1, same config | vs RC1 spec-0 oracle | CPU misses | Device tail | Round groups | Drafts | Min free MiB |
|---|---:|---:|---:|---|---|---:|---:|
| c=1 solo RC1 spec 0 (oracle) | 384/384 | 384/384 | 116,180 / 122,880 | yes | — | — | 12,389 |
| c=1 solo cand spec 0 | 384/384 | 384/384 | 116,180 / 122,880 | yes | — | — | 12,389 |
| c=4 cand spec 0 device | 512/512 | 512/512 | 624,751 / 653,760 | yes | `[128,0,0,0]` | — | 11,883 |
| c=4 cand spec 0 host | 512/512 | 512/512 | 624,751 / 653,760 | — | `[128,0,0,0]` | — | 11,859 |
| c=1 solo cand DFlash2 `dcut=0` | 384/384 | 384/384 | 285,919 / 298,880 | yes | — | 271/809 | 11,555 |
| c=1 solo cand DFlash2 `dcut=1` | 384/384 | 384/384 | 285,919 / 298,880 | yes | — | 271/809 | 11,557 |
| c=4 cand DFlash2 `dcut=0` device | 512/512 | 512/512 | 719,090 / 751,040 | yes | `[60,0,0,0]` | 321/488 | 10,879 |
| c=4 cand DFlash2 `dcut=1` device A | 512/512 | 512/512 | 693,779 / 725,120 | yes | `[73,0,0,0]` | 242/325 | 10,901 |
| c=4 cand DFlash2 `dcut=1` device B (A/A) | 512/512 | 512/512 | 693,779 / 725,120 | yes | `[73,0,0,0]` | 242/325 | 10,901 |
| c=4 cand DFlash2 `dcut=1` host | 512/512 | 512/512 | 693,779 / 725,120 | — | `[73,0,0,0]` | 242/325 | 10,849 |
| **Total (candidate)** | **4,224 / 4,224** | **4,224 / 4,224** | | | | | |

- `fast_gate.py` returned `PASS` (`unlocks_tier2: true`), with 1,408 matched tokens for spec_0 and 2,816 for spec_8.
- The `df2_dcut=0` row is identical to the internal run RC1 values, which confirms the default-off path.
- At c=1, D-cut is inert by design (`min_bs=2`), so the solo drafts are identical.

## 2. Gate 2: matched iterate bracket (`tier2_bench/`)

Harness: `harness/measure210.py` (the internal runs wire protocol), `bench210.py` (bracket driver) and `analyze210.py` (per-order and pooled analysis).

- **Launches:** each launch is a new process. It serves a cold H0 request (chat) and then 3 warm-steady requests (thinking, code, chat).
- **Prompts:** 2,048 tokens per stream with deterministic padding and zero prefix reuse, plus 128 greedy tokens. All streams are submitted with BGEN `more=1`.
- **Orders:** R‑A‑B‑B‑A‑R at c=1, 4 and 8, then the reverse B‑A‑R‑R‑A‑B at c=4 and 8.

Metric definitions:

- **agg decode** = (generated − streams) / (last token − first token).
- **E2E** = generated / (submit → last token).
- **warm** = mean of the 3 warm-steady requests.

### 2a. Warm-steady aggregate decode (tok/s)

| c | Order | RC1 | `dcut0` | `dcut1` | `dcut1` vs `dcut0` | `dcut1` vs RC1 |
|---:|---|---|---|---|---:|---:|
| 1 | RABBAR | 62.87, 65.17 (64.02) | 57.99, 66.27 (62.13) | 59.01, 46.40 (52.70) | −15.18% (noise, D-cut inert) | −17.68% |
| 4 | RABBAR | 27.30, 25.63 (26.46) | 24.42, 27.47 (25.94) | 25.90, 32.00 (28.95) | +11.58% | +9.38% |
| 4 | BARAAB | 23.47, 27.19 (25.33) | 23.34, 27.52 (25.43) | 24.15, 27.24 (25.70) | **+1.05%** | +1.45% |
| **4** | **pooled n=4** | **25.90** | **25.69** | **27.32** | **+6.37% (brackets overlap)** | **+5.50%** |
| 8 | RABBAR | 26.50, 26.52 (26.51) | 25.83, 25.43 (25.63) | 24.66, 24.92 (24.79) | −3.28% | −6.49% |
| 8 | BARAAB | 27.29, 28.77 (28.03) | 26.11, 24.75 (25.43) | 25.45, 26.99 (26.22) | +3.12% | −6.46% |
| **8** | **pooled n=4** | **27.27** | **25.53** | **25.51** | **−0.09%** | **−6.47%** |

### 2b. Warm E2E, cold H0, acceptance, stalls and memory (pooled)

| c | Warm E2E RC1 / `dcut0` / `dcut1` | Δ vs `dcut0` | Cold H0 agg decode RC1 / `dcut0` / `dcut1` | Δ vs `dcut0` | Cold H0 E2E Δ vs `dcut0` | Accept % (`dcut0` → `dcut1`) | Stalls ≥500 ms RC1 / `dcut0` / `dcut1` | Min free VRAM MiB (`dcut0` / `dcut1`) |
|---:|---|---:|---|---:|---:|---|---|---|
| 1 | 23.05 / 22.51 / 20.17 | −10.41% | 54.58 / 56.88 / 54.30 | −4.53% | −3.53% | 76.0–79.9 → 68.9–78.5 | 0,0 / 1,0 / 0,1 | 11,501 / 11,501 |
| 4 | 21.75 / 21.56 / 22.81 | +5.79% | 26.09 / 26.32 / 27.93 | +6.11% | +4.24% | 56.0 → **67.4** | 0,2,6,2 / 6,1,7,0 / 5,0,5,2 | 11,029 / 11,009 |
| 8 | 24.88 / 23.36 / 23.42 | +0.27% | 25.86 / 25.79 / 24.78 | −3.91% | −3.78% | 68.05 → **77.95** | 6,4,4,3 / 9,4,4,5 / 10,11,3,7 | 10,375 / **10,373** |

- **Drafts per launch:** c=4 went from 1,158–1,161/2,068–2,072 to 853–854/1,266–1,267. c=8 went from 1,693/2,488 to 654/839.
- **Verify windows at c=8** (from the first 256-window engine summary):
  - Rows per window fell from 15.66 to 9.57, and drafts offered per window from 8.00 to 1.83.
  - Tokens kept per window fell from 13.09 to 9.20 (−30%).
  - CPU experts per layer fell from 54.96 to 41.38 (−25%).
  - Window time fell from about 214 to about 150 ms, and the time between windows from about 311 to about 175 ms.
- **Production-ID divergence:** see the verdict. It is in 3 streams at c=4 and 3 at c=8, identical in every `dcut1` launch, while RC1 and `dcut0` are identical everywhere. Because the tokens differ, the `dcut1` arm generated a slightly different token mix: one c=8 stream hit EOS at 45 tokens. Aggregate decode is computed per generated token, so the rates stay comparable.

## 3. Interpretation

- **Correctness:** `55cecfda` is exact under `--deterministic-parity` for both `df2_dcut=0` and `df2_dcut=1`. `df2_dcut=0` is bit-identical to RC1 in production scheduling too.
- **Why the PRO 4500 and GB10 win does not carry over:** D-cut's cost model (`fixed=3.50 ms`, with tiny per-row and per-byte terms) is calibrated for fully resident cards, where a verify window costs about 10–40 ms. On the 16 GB S128 recipe a window costs 150–600 ms and is dominated by CPU-tier expert misses.
  - Narrowing K reduces the union of missed experts sublinearly: −39% rows bought only −25% CPU experts at c=8.
  - Each narrower window still pays almost the full miss cost, so the extra acceptance (68% → 78%) is spent on more, smaller windows.
  - At c=4 the trade is roughly break-even to slightly positive (pooled +6.4%, which is not robust). At c=8 it is neutral.
- **Separate finding, c=8 vs RC1:** both `55cecfda` arms read −6.5% vs RC1 in warm decode, with clean 4-vs-4 separation in both orders, even though `dcut0` produces the same IDs, acceptance and windows as RC1. The diff is host-only (`batch_plan` and `session_engine`), so the likely cause is either code-layout or host-path overhead in the rebuilt CAS, or residual ZFS-stall order effects. **This needs a check before any 55cecfda-based stack ships on 16 GB.** A good test is an A/A of RC1 vs `55cecfda dcut0` at c=8 with the `1f760013` MADV fix.
- **Recommendation:** do not enable `df2_dcut=1` in the 16 GB S128 recipe. Keep it as a resident-card lever: PRO 4500 internal run showed +16.2% at c=4 and +14.0% at c=8, and GB10 internal run showed +8.9% at c=4. If D-cut is to help on partial-residency cards, its cost model needs a CPU-miss term (`fixed` of about 150–300 ms per window), or it should be gated off when `--expert-cache` is below the resident set.

## Files

- `harness/`:
  - Runner: `run-66712c.sh`.
  - Parity gate: `gate210.py`, with `identity.py` and `greedy_identity.py`.
  - Measurement: `measure210.py`.
  - Bracket driver and analysis: `bench210.py` and `analyze210.py`.
  - Fixture IDs.
- `tier1_parity/`: `gate_pass.json` (fast_gate), per-phase gate summaries, `all-ids.jsonl` and `binaries.sha256`.
- `tier2_bench/`: driver stdout for both orders, the per-order analysis JSONs and `bench210-pooled-analysis.json`.
- `run-logs.tar.gz`: every engine stderr log, GPU 0 monitor CSV, root-disk samples, ZFS/NVMe I/O snapshots and per-launch JSON result.
