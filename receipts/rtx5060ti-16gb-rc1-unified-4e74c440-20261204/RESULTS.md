# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128 partial residency): Qwen4 RC1 unified (`4e74c440`) vs `7e145fe3`

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: CONDITIONAL.** Tier-1 parity passes exactly. Warm-steady decode is neutral against the settled `7e145fe3`. With the external DFlash2 drafter and the device-planned MoE tail (`host_moe_plan=0`), however, the RC reproducibly slows the first batched decode after a cold start. Under the card's rule ("a reproducible decode regression is a qualification failure"), the **DFlash2 + device-tail configuration does not qualify on this card**. RC with MTP and the device tail, or RC with DFlash2 and `host_moe_plan=1`, shows no regression. There is no `>=+5%` breakthrough and no new card champion.
>
> - **Tier-1 (S128, `--deterministic-parity`, real c=4 BGEN): PASS.**
>   - Spec 0: **1536/1536** IDs match. This covers host A/A, device A/A and host vs device. The identical nonzero first-fit histograms read `1 groups x128`. CPU misses were observed: 624,751 of 653,760 decode lookups.
>   - `dec_moe_parity --a3b`: **90/90** bitwise equal at T=1,3,8,9,12,16.
>   - Spec 8 (MTP, and external DFlash2 at `df2_max_t=16,df2_solo_policy=0`): **4096/4096** IDs match the spec-0 oracle, plus A/A for host and device planners. Drafts were observed: 231/290 accepted for MTP and 321/489 for DFlash2. The histograms read x76 for MTP and x60 for DFlash2.
>   - All 12 Tier-1 runs reproduce the internal run `7e145fe3` IDs exactly.
> - **Tier-2/3 RC vs `7e145fe3`** (8K prompt, DFlash2 t=16, device tail). The warm figures pool the 4+4 launches from two cold ABBA brackets in opposite order: `base/RC/RC/base` and `RC/base/base/RC`.
>   - Warm-steady aggregate E2E: **c=4 +1.4%**, **c=8 −1.3%**.
>   - Warm-steady ms/window: c=4 +1.7%, c=8 +2.7%.
>   - Acceptance and kept tokens per window are identical. The token IDs are identical across all 8 launches at c=4 and c=8.
>   - **Cold first batch:** the decode tail after the last admission takes **10.2 → 13.7 s (+34%) at c=4** and **14.6 → 16.9 s (+16%) at c=8**. Cold-request E2E rises about +7% at c=4 and +4% at c=8.
>   - At c=4 the cold penalty shows on **6/6** RC DFlash2 device-tail launches, in both ABBA orders. The RC host-planner arms do not show it.
> - **RC host vs device planner (`host/device/device/host`):**
>   - **MTP:** the device tail is better at c=4: warm E2E +6.9%, ms/window −25%, cold tail −33%. It is neutral at c=8.
>   - **DFlash2:** neutral warm at c=4 (+0.2%) and c=8 (+2.1%), but the device tail adds the cold penalty at c=4 (9.5 → 14.5 s) and c=8 (15.2 → 18.3 s).
>   - `dm=device` was confirmed in every device arm. Host arms log `device-planned MoE tail is off: host planning requested`.
> - **Resources:** minimum free VRAM was **9,985 MiB** overall; RC device arms stayed at ≥10,035 MiB. There was no OOM, no preemption, and no BWAIT/ERR. Root `/` kept ≥16.489 GB free. GPU 1 (Vault) was never probed.

Queue item: Internal run (`RTX 5060 Ti box`, worker `brain0-16gb-rc1-unified-4e74c440`, `lease_epoch=8`, card `queue/basalt-sm120/000-release-qwen4-rc1-unified-sm120.json`).

## Binaries and fixed setup

| Role | Commit | Binary SHA-256 (verified on RTX 5060 Ti box) |
|---|---|---|
| RC | `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc` | `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| S128 baseline | `7e145fe3aa5707d58eb8101a3e5d321945d6995c` | `2e96af17a7af1efdc5549f0eb91113dbdc2f22e9ae50f526ab0f91fa9d2d4b59` |
| `dec_moe_parity` | RC test binary | `45ce062d72d5b4beeff8b885a75564fd5ddcadf3e9e907e65f306c38bf8abec3` |

- No builds on RTX 5060 Ti box or CPU host. All three binaries are the pre-built `sm_120` CAS artifacts from RTX PRO 6000 box `/scratch/cas/…`, streamed over the jump host and SHA-256 verified on arrival (`tier1_parity/binaries.sha256`). The 2e96af baseline was byte-identical to the internal run staged copy.
- Hardware: NVIDIA GeForce RTX 5060 Ti 16 GB, GPU 0 only (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`, CDI `nvidia.com/gpu=0`; the container asserts `/dev/nvidia1` is absent). The power limit was 180 W on every arm. Runs used a read-only `python:3.12-slim` container with `--memory=15g` and the internal run runtime overlay (`basalt5090/lib` CUDA 13 runtime as `/data/lib`). All staging and logs went under `<work>/runs/rc1-unified-4e74c440` on ZFS.
- Model `Qwen4-35B-A3B-NVFP4.basalt` and expert profile `qwen4exp-40x256.prof` are unchanged. The external DFlash2 drafter is the pinned internal run directory: `model.safetensors` `50dd263e…dc9d`, `config.json` `62812584…801f`.
- Pinned flags (all arms): `--kv int8 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65 --max-running {1,4,8} --expert-cache 128 --expert-profile qwen4exp-40x256.prof --kv-resident 0 --ple-io direct --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --prefill-cpu-share 0 --max-context 8192`. Tier 1 adds `--deterministic-parity`; Tier 2/3 uses production scheduling. `--answer-room 0` is a serve-layer reserve. Neither engine binary accepts it, and the raw wire protocol used here applies none.
- Expert placement: 128 VRAM slots (0.21 GiB). Of the experts' 16.9 GiB, about 99% stay file-backed through `--mmap-experts`. CPU-tier expert misses dominate decode (~95–98% of lookups miss), so these runs exercise the RC's A3B CPU-miss and device-tail paths.

## 1. Tier-1 exact greedy parity (S128, c=4 real BGEN)

Harness: `harness/gate106.py` (internal run `gate67.py` with the RC engine) and `harness/identity.py`. The fixtures are internal run conv/struct/prose/code with 128 greedy tokens per slot. Slots 0–3 were submitted in order, with `more=1` on the first three. Every arm was a cold process.

| Check | Result |
|---|---|
| spec 0 host A/A (`host_moe_plan=1`) | 512/512, histograms `[128,0,0,0]` = `[128,0,0,0]`, 4-row overlap |
| spec 0 device A/A (`host_moe_plan=0`, `dm=device`) | 512/512, `[128,0,0,0]` both |
| spec 0 device vs host | 512/512 |
| **spec 0 total** | **1536/1536**, CPU misses 624,751/653,760 in every run |
| `dec_moe_parity --a3b` | **90/90** bitwise equal, widths `[1,3,8,9,12,16]`, staged split/rows/tail all equal |
| MTP spec 8 host/device × (vs spec-0 oracle, A/A) | 4 × 512 = 2048/2048, drafts 231/290, histograms `[76,0,0,0]` |
| DFlash2 t=16 spec 8 host/device × (vs oracle, A/A) | 4 × 512 = 2048/2048, drafts 321/488–489, histograms `[60,0,0,0]` |
| **spec 8 total** | **4096/4096** |
| RC vs internal run (`7e145fe3`) IDs, all 12 tags | 12/12 identical |

Summaries are in `tier1_parity/gate-*-S128-summary.json`, with IDs in `all-ids.jsonl`.

## 2. Tier-2/3 production-scheduling ABBA (8K)

Harness: `harness/measure106.py`, `abba106.py` and `analyze106.py`. Each launch is a new process. The prompt is 7,936 tokens (chat-template wrapped, deterministic padding) plus 128 generated tokens, with zero prefix reuse. Request H0 (cold, chat) is followed by 3 warm-steady batches (thinking, code, chat), and every stream of a batch is submitted with BGEN `more=1`.

Metric definitions:

- **agg decode tok/s** = (generated − streams) / (last token − first token) over the batch.
- **E2E tok/s** = generated / (submit → last token).
- **tail s** = decode time after the last stream's first token, i.e. the all-slots-batched decode phase.
- **ms/window** = per-stream generation time / verify passes, where passes = generated − accepted.
- **kept/window** = generated / passes.

The 8K prefill (~650–690 tok/s per stream on this card) dominates E2E at c≥4. For decode, read **tail** and **ms/window**.

### 2a. RC vs `7e145fe3` (DFlash2 `df2_max_t=16,df2_solo_policy=0`, device tail), A → B = base → RC

| Cell | Order | Cold tail s | Cold agg decode | Warm agg decode | Warm E2E | Warm ms/window | Accept % | Kept/window | Warm TTFT s | Startup s | Min free VRAM MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| c=1 | B/R/R/B | 2.74 → 4.82 | 47.63 → 36.94 | 26.33 → 46.77 | 6.85 → 8.17 | 82.2 → 57.2 | 57.1 → 69.3 | 1.91 → 1.91 | 12.57 → 12.44 | 4.56 → 4.92 | 11455 / 11455 |
| c=4 | B/R/R/B | 10.00 → 14.22 | 11.32 → 10.41 | 10.65 → 11.00 | 8.40 → 8.71 | 513.4 → 512.9 | 55.54 → 55.54 | 2.25 → 2.25 | 47.91 → 47.22 | 4.36 → 4.64 | 10793 / 10805 |
| c=4 | R/B/B/R | 10.44 → 13.18 | 11.19 → 10.50 | 10.85 → 10.71 | 8.63 → 8.55 | 509.3 → 527.0 | 55.54 → 55.54 | 2.25 → 2.25 | 47.12 → 46.77 | 5.04 → 4.73 | 10793 / 10805 |
| c=8 | B/R/R/B | 12.69 → 17.10 | 10.84 → 10.36 | 10.17 → 10.21 | 9.10 → 9.13 | 778.9 → 793.0 | 71.78 → 71.77 | 1.74 → 1.74 | 93.70 → 93.47 | 5.11 → 5.39 | 10023 / 10035 |
| c=8 | R/B/B/R | 16.41 → 16.75 | 10.39 → 10.40 | 10.33 → 10.02 | 9.23 → 8.96 | 773.9 → 801.7 | 71.79 → 71.77 | 1.74 → 1.74 | 93.63 → 94.17 | 4.78 → 4.66 | 10023 / 10035 |

Pooled 4+4 launches:

| Cell | Warm E2E | Warm agg decode | Warm ms/window | Cold first-batch tail |
|---|---:|---:|---:|---:|
| c=4 | +1.4% | +1.0% | +1.7% | +34% |
| c=8 | −1.3% | −1.3% | +2.7% | +16% |

Per-launch cold H0 tail in seconds, which is the reproducibility evidence:

| Cell | base device | RC device (DFlash2) | RC host (DFlash2) |
|---|---|---|---|
| c=4 | 8.97, 11.04, 13.14, 7.73 (median 10.0) | 13.45, 14.98, 12.65, 13.71, 14.85, 14.04 (median 13.9) | 8.22, 10.78 |
| c=8 | 13.22, 12.17, 20.36, 12.46 (median 12.8) | 17.78, 16.42, 18.60, 14.91, 20.05, 16.63 (median 17.2) | 17.18, 13.19 |

The cold request's submit-to-last-token time was 54.9–61.1 s for base (median 57.0) and 60.2–61.7 s for RC device (median 61.0) at c=4. At c=8 it was 105.6–114.6 s (median 106.5) for base and 108.9–113.0 s (median 111.0) for RC device.

**c=1 is not a clean signal.** The production path at c=1 on partial residency is not bitwise deterministic; this is a known property of the GPU vs CPU expert rounding that depends on cache contents. The H0 IDs matched in all 4 launches, but warm IDs diverged from token 0–43 in both arms, and acceptance and decode moved with the text. The large c=1 deltas therefore reflect different generated text, not engine speed. The deterministic Tier-1 gate is the quality evidence. At c=4 and c=8 every timed batch had identical IDs across base and RC.

### 2b. RC host vs device planner (`host/device/device/host`, only `host_moe_plan` changes), A → B = host → device

| Drafter | c | Cold tail s | Warm agg decode | Warm E2E | Warm tail s | ms/window | Accept % | Kept/window | Min free VRAM MiB | Batch row widths | Token windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| MTP | 1 | 3.36 → 2.13 | 57.29 → 62.77 | 8.93 → 9.07 | 6.84 → 6.10 | 35.1 → 28.4 | 71.2 → 71.2 | 1.74 → 1.74 | 11905 / 11943 | — | 1–8 |
| MTP | 4 | 8.85 → 5.97 | 11.55 → 12.53 | 9.13 → 9.75 | 28.23 → 17.79 | 244.3 → 182.4 | 70.2 → 65.2 | 1.19 → 1.01 | 11325 / 11385 | 1–8 | 1–8 |
| MTP | 8 | 15.98 → 15.54 | 10.27 → 10.17 | 9.20 → 9.10 | 54.88 → 56.96 | 455.5 → 461.5 | 74.8 → 70.6 | 1.00 → 1.01 | 10609 / 10669 | 1,2,3,4,6,7,8 | 1–8 |
| DFlash2 | 1 | 2.39 → 2.18 | 54.61 → 52.83 | 8.63 → 8.71 | 8.37 → 7.74 | 39.9 → 39.7 | 73.9 → 70.0 | 1.90 → 2.02 | 11421 / 11455 | — | 1–8 |
| DFlash2 | 4 | 9.50 → 14.45 | 10.43 → 10.47 | 8.37 → 8.39 | 41.83 → 40.05 | 518.2 → 542.7 | 55.54 → 55.54 | 2.25 → 2.25 | 10743 / 10805 | 1,4,6–16 | 1–8 |
| DFlash2 | 8 | 15.18 → 18.34 | 10.13 → 10.38 | 9.08 → 9.27 | 58.07 → 49.55 | 793.2 → 778.5 | 71.80 → 71.78 | 1.74 → 1.74 | 9985 / 10035 | 1,8–10,12–16 | 1–8 |

`dm=device` was confirmed in every device arm (`the MoE tail planned on the device`). CPU expert misses per launch were identical across planners for DFlash2: 3,544,610 at c=4 and 11,703,517 at c=8. The only fallback line, present in every arm of both binaries, was `fallback: glue off for the layer's experts (types 40 / 40)`. There were no other fallbacks, no OOM, no preemption and no ERR/BWAIT.

## 3. Interpretation

- RC1 is correct on this 16 GB partial-residency card. Every deterministic check passes and matches the settled `7e145fe3` token for token.
- Warm-steady decode is within noise of `7e145fe3`. RC1 is neither a ≥5% breakthrough nor a new champion here.
- With DFlash2 and the device-planned MoE tail, the first fully batched decode after process start is slower: +3.5 s at c=4 and +2.4 s at c=8. This is reproducible across ABBA orders and absent with `host_moe_plan=1` on the same binary. The likely mechanism is first-use work in the RC's ported A3B device-planned tail on the DFlash2 verify path, such as lazy per-width setup or capture. The capture lines and row-width sets are identical between arms, so a timestamped trace would be needed to confirm this. MTP with the device tail is faster from the first batch onward.
- Recommendation for `RTX 5060 Ti box` deployment with RC1: use MTP with `host_moe_plan=0`, or DFlash2 with `host_moe_plan=1`. Open a follow-up on the RC DFlash2 device-tail cold first batch before treating DFlash2 + device tail as qualified on 16 GB.

## Files

- `harness/`: all runner scripts and pinned fixture IDs/profile.
- `tier1_parity/`: gate summaries, all IDs, `dec_moe_parity` output, binary SHA-256s.
- `tier23_abba/`: driver logs for both ABBA orders, `abba-summary.json` (per launch and per cell), `analyze.txt`.
- `run-logs.tar.gz`: every engine stderr log, GPU 0 monitor CSV and JSON result.
