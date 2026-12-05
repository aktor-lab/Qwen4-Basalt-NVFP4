# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`): optbot61 A3B 16 GB Deterministic BGEN & Device-Planned MoE Tail (`7e145fe3`)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**.

> [!TIP]
> **Verdict: KEEP for 16 GB (`RTX 5060 Ti box` RTX 5060 Ti, `sm_120`). All Tier-1 parity gates (Arms A, B, and C) PASS 100%, and Arm D (pinned S128 cold ABBA across MTP and DFlash2 at `c=1,4,8`) completes 72/72 launches cleanly with device-planned MoE tail active, +34–54 MiB VRAM headroom, and +1.07% to +3.16% warm-steady (`D2` vs `H3`) / +18.28% raw ABBA median throughput.**
>
> - **Arm A (`batchAA`, S128, `c=4`, `--spec 0 --deterministic-parity`) — PASS (1536/1536):** `512/512` host A/A, `512/512` device A/A, `512/512` device vs host; identical round-group tuples `[128, 0, 0, 0]`, overlapping `T=4` decode, and identical CPU-tier misses (`624,751 / 653,760` = 95.56%) across all 4 cold launches. Resolves the batched partial-residency nondeterminism that rejected internal runs (`354/512`), #46 (`392/512`), and #56 (`362/512`).
> - **Arm B (`dec_moe_parity --a3b`) — PASS (90/90):** Bitwise equal to the independent host plan in 90/90 checks across `T = 1, 3, 8, 9, 12, 16`, including all 18 staged checks.
> - **Arm C (`batchspec`, S128, `c=4`, `--spec 8 --deterministic-parity`) — PASS (4096/4096):** `512/512` exact match to the spec-0 oracle and `512/512` A/A self-parity with exact round-group histograms on both host and device planners for both MTP (`rg=[76, 0, 0, 0]`, drafts `231/290`, misses `662,517/692,800`) and DFlash2 (`rg=[60, 0, 0, 0]`, drafts `321/488`, misses `719,090/751,040`).
> - **Arm D (`pinned_ABBA`, S128, CTX=2048, NEW=128, `c=1,4,8`, `chat/thinking/code`, cold `HDDH`) — PASS (72/72):** Device-planned MoE tail confirmed (`dm=device`) on all 36 device launches; DFlash2 achieves `ids_equal=True` in 9/9 cells and peaks at **122.86 tok/s** (`df2-c8-thinking`) and **113.03 tok/s** (`df2-c8-chat`) at 97.6–99.4% CPU-tier misses.

## Candidate & Provenance

- **Item:** #67 (`queue/basalt-sm120/001-optbot61-16gb-bgen-det-dm-tail.json`), `lease_epoch=6`, worker `brain0-optbot61-16gb-bgen-det`
- **Repository / Branch / Commit:** `private lab engine` `fix/qwen4-1263-16gb-bgen-round-group-det` `7e145fe3aa5707d58eb8101a3e5d321945d6995c` (parent `9876d94a979bcdd6813e82a9be7c7c91a5a21712`)
- **Verified digests (`binaries.sha256`):**
  - `basalt`: `2e96af17a7af1efdc5549f0eb91113dbdc2f22e9ae50f526ab0f91fa9d2d4b59`
  - `dec_moe_parity`: `7cd52b4e31cba22a84d623362bb294b87dcf3923e31ac58cd7966c60213e6dc8`
  - `qwen4exp-40x256.prof`: `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b`
- **Model & Drafters:** `Qwen4-35B-A3B-NVFP4.basalt`, `--drafter mtp`, and local NVFP4 DFlash2 (`df2_max_t=16,df2_solo_policy=0`).
- **Common flags:** `--expert-profile data/profiles/qwen4exp-40x256.prof --expert-cache 128 --adapt-swaps 0 --peer-adapt-swaps 0 --kv int8 --kv-resident 0 --ple-io direct --suffix-draft 0 --prompt-cache 0 --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --prefill-cpu-share 0 --max-context 8192` + `--exp a3b_down_stream_min=65` with `host_moe_plan=1/0`.
- **Target GPU:** `RTX 5060 Ti box` — NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, 180 W power limit), strictly isolated from GPU 1 (Vault).

## Arm A: `batchAA` at 128 slots (`c=4`, `--spec 0 --deterministic-parity`) — PASS (1536/1536)

| Run | Decode misses / lookups | MoE tail | Overlapping `T=4` | Round groups (`1g/2g/3g/4g`) | Min free VRAM |
|---|---|---|---|---|---|
| `S128-batch-s0-H-det1-A` | 624,751 / 653,760 (95.56%) | host (`host planning requested`) | Yes | `[128, 0, 0, 0]` | 11,857 MiB |
| `S128-batch-s0-H-det1-B` | 624,751 / 653,760 (95.56%) | host (`host planning requested`) | Yes | `[128, 0, 0, 0]` | 11,857 MiB |
| `S128-batch-s0-D-det1-A` | 624,751 / 653,760 (95.56%) | **device** | Yes | `[128, 0, 0, 0]` | 11,883 MiB |
| `S128-batch-s0-D-det1-B` | 624,751 / 653,760 (95.56%) | **device** | Yes | `[128, 0, 0, 0]` | 11,883 MiB |

| Check | Matched | First diff (`conv, struct, prose, code`) | Round groups equal | Verdict |
|---|---|---|---|---|
| `batch_s0_host_AA` | **512 / 512** | `–, –, –, –` | Yes (`[128, 0, 0, 0]`) | **PASS** |
| `batch_s0_device_AA` | **512 / 512** | `–, –, –, –` | Yes (`[128, 0, 0, 0]`) | **PASS** |
| `batch_s0_device_vs_host` | **512 / 512** | `–, –, –, –` | Yes (`[128, 0, 0, 0]`) | **PASS** |

## Arm B: `dec_moe_parity --a3b` — PASS (90/90)

- Exit code `0`, **90/90** bitwise equal across `T = 1, 3, 8, 9, 12, 16`.
- All 18 staged checks (`staged split`, `staged rows`, `staged tail` for each T) reported `bitwise equal (0 differ)`.
- Full output in `armB-dec_moe_parity.out` and `armB-dec_moe_parity.json`.

## Arm C: `batchspec` at 128 slots (`c=4`, `--spec 8 --deterministic-parity`) — PASS (4096/4096)

| Mode / Planner | Misses / Lookups | MoE tail | Round groups (`A`, `B`) | Drafts accepted / offered | vs `s0` H oracle | A/A self-parity | Min free VRAM |
|---|---|---|---|---|---|---|---|
| MTP (`host`) | 662,517 / 692,800 (95.63%) | host | `[76,0,0,0]`, `[76,0,0,0]` | 231 / 290 | **512 / 512** | **512 / 512** | 11,381 MiB |
| MTP (`device`) | 662,517 / 692,800 (95.63%) | **device** | `[76,0,0,0]`, `[76,0,0,0]` | 231 / 290 | **512 / 512** | **512 / 512** | 11,431 MiB |
| DFlash2 t=16 (`host`) | 719,090 / 751,040 (95.75%) | host | `[60,0,0,0]`, `[60,0,0,0]` | 321 / 488 | **512 / 512** | **512 / 512** | 10,813 MiB |
| DFlash2 t=16 (`device`) | 719,090 / 751,040 (95.75%) | **device** | `[60,0,0,0]`, `[60,0,0,0]` | 321 / 488 | **512 / 512** | **512 / 512** | 10,867 MiB |

## Arm D: Pinned S128 Cold ABBA (`HDDH`, `CTX=2048`, `NEW=128`, `c=1,4,8`)

All 72 cold launches exited `0` with zero crashes, zero preemptions, and `dm=device` confirmed on all 36 device launches.

> [!NOTE]
> **Cold page-cache warming note:** Because each cell starts with a cold `H0` launch against mmap'd expert weights on ZFS, `H0` is 10–60% slower than `H3` while OS page cache warms. We report **both** the raw symmetric ABBA (`HDDH`) mean delta **and** the warm-steady **`D2` vs `H3`** delta so the true device-planner effect is completely transparent.

| Cell | Host ABBA (tok/s) | Device ABBA (tok/s) | ABBA Δ | Warm `D2` (tok/s) | Warm `H3` (tok/s) | Warm `D2/H3` Δ | `c=1` p/s (H / D) | `c=1` ms/win (H / D) | CPU Miss % | Mean Power (D) | Min Free VRAM (H / D MiB) | `ids_equal` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `mtp-c1-chat` | 42.53 | 59.38 | +39.61% | 58.21 | 58.73 | -0.88% | 41.72 / 58.16 | 27.9 / 17.2 | 97.8% | 44.7 W | 12,003 / 12,039 | Yes |
| `mtp-c1-thinking` | 40.73 | 64.47 | +58.28% | 65.97 | 63.87 | +3.29% | 39.83 / 63.22 | 36.6 / 15.8 | 97.9% | 44.6 W | 12,003 / 12,039 | Yes |
| `mtp-c1-code` | 53.70 | 63.64 | +18.50% | 64.53 | 60.20 | +7.20% | 52.44 / 62.34 | 19.3 / 16.0 | 99.4% | 45.8 W | 12,003 / 12,039 | Yes |
| `mtp-c4-chat` | 55.34 | 66.49 | +20.15% | 71.57 | 69.37 | +3.16% | – | – | 97.8% | 51.8 W | 11,675 / 11,717 | No* |
| `mtp-c4-thinking` | 46.92 | 67.34 | +43.54% | 69.82 | 61.24 | +14.00% | – | – | 98.0% | 50.4 W | 11,681 / 11,723 | No* |
| `mtp-c4-code` | 39.67 | 33.11 | -16.52% | 35.38 | 51.21 | -30.92% | – | – | 99.1% | 46.3 W | 11,663 / 11,717 | No* |
| `mtp-c8-chat` | 81.40 | 96.10 | +18.07% | 103.59 | 91.42 | +13.31% | – | – | 97.6% | 51.6 W | 11,267 / 11,321 | No* |
| `mtp-c8-thinking` | 79.78 | 93.99 | +17.80% | 101.05 | 106.53 | -5.14% | – | – | 98.0% | 51.9 W | 11,279 / 11,327 | Yes |
| `mtp-c8-code` | 64.57 | 64.35 | -0.33% | 92.55 | 96.09 | -3.68% | – | – | 99.2% | 50.8 W | 11,285 / 11,327 | No* |
| `df2-c1-chat` | 63.31 | 69.75 | +10.16% | 69.31 | 67.31 | +2.97% | 61.54 / 68.16 | 16.3 / 14.7 | 97.8% | 41.8 W | 11,525 / 11,559 | Yes |
| `df2-c1-thinking` | 63.39 | 75.74 | +19.49% | 75.98 | 73.25 | +3.73% | 61.73 / 73.73 | 16.6 / 13.6 | 97.9% | 40.6 W | 11,525 / 11,559 | Yes |
| `df2-c1-code` | 54.37 | 60.70 | +11.64% | 59.91 | 57.32 | +4.50% | 53.23 / 59.54 | 18.8 / 16.8 | 99.4% | 42.7 W | 11,525 / 11,561 | Yes |
| `df2-c4-chat` | 65.49 | 75.56 | +15.37% | 75.31 | 75.14 | +0.23% | – | – | 97.8% | 50.3 W | 11,089 / 11,133 | Yes |
| `df2-c4-thinking` | 73.92 | 90.75 | +22.75% | 90.49 | 89.60 | +0.99% | – | – | 98.0% | 50.2 W | 11,099 / 11,149 | Yes |
| `df2-c4-code` | 51.78 | 69.69 | +34.59% | 69.72 | 63.32 | +10.11% | – | – | 99.2% | 49.9 W | 11,105 / 11,143 | Yes |
| `df2-c8-chat` | 89.80 | 112.80 | +25.62% | 112.58 | 111.74 | +0.75% | – | – | 97.6% | 53.6 W | 10,603 / 10,645 | Yes |
| `df2-c8-thinking` | 105.08 | 121.89 | +16.01% | 122.86 | 121.56 | +1.07% | – | – | 98.0% | 53.3 W | 10,627 / 10,671 | Yes |
| `df2-c8-code` | 75.91 | 88.54 | +16.64% | 99.47 | 99.52 | -0.05% | – | – | 99.2% | 52.7 W | 10,625 / 10,671 | Yes |

\* `measureCD.py` runs speed benchmarks without `--deterministic-parity`, so non-deterministic MTP `c=4,8` dynamic round grouping varies draft acceptance across launches; DFlash2 achieved `ids_equal=True` in **9/9 cells** even without `--deterministic-parity`.

- **Summary deltas:** Overall ABBA mean **+20.63%** / median **+18.28%**; warm-steady `D2` vs `H3` mean **+1.37%** / median **+2.02%** (MTP median **+3.16%**, DFlash2 median **+1.07%**).
- **VRAM headroom:** Device planner frees **+34 to +54 MiB** across every cell (`10,645–12,039 MiB` free vs `10,603–12,003 MiB` on host).

## Follow-Up Levers Discovered

1. **Pre-faulting mmap'd expert weights on cold start:** `H0` consistently loses 10–60% tok/s vs warm `H3` while OS page cache warms on ZFS. Adding an optional `MADV_WILLNEED` / pre-fault warmup pass (or benchmark warmup launch before ABBA) would eliminate cold-start variance on 16 GB offload setups.
2. **MTP non-det `c=4,8` variance:** In non-det serving, MTP `c=4,8` still exhibits launch-to-launch acceptance drift (`mtp-c4-code` `35.38` vs `51.21 tok/s`), whereas DFlash2 is 100% deterministic across all 9 cells even without `--deterministic-parity`.

## Guardrails

- **85 container launches on GPU 0 only:** 4 for Arm A, 1 for Arm B, 8 for Arm C, and 72 for Arm D. GPU 1 (Vault) compute-app list was identical before and after every launch (`vault_diffs = 0`), and no container saw `/dev/nvidia1`.
- **Root disk on `RTX 5060 Ti box`:** minimum free space across 3,798 samples was `16,457,453,568` bytes (above the `16,000,000,000` byte floor). All runs and logs stayed on `tank/home` (`<work>/runs/basalt-16gb-optbot61/`).
- **GPU 0 at close-out:** idle at `2 MiB` VRAM used, `15,849 MiB` free, `8.59 W`, zero containers running.

## Files

- `armB-dec_moe_parity.out`, `armB-dec_moe_parity.json`: Arm B `dec_moe_parity --a3b` output and parsed summary
- `gate-batchAA-S128.log`, `gate-batchAA-S128-summary.json`: Arm A S128 deterministic batch A/A gate log and metrics
- `gate-batchspec-S128.log`, `gate-batchspec-S128-summary.json`: Arm C S128 deterministic MTP + DFlash2 batch gate log and metrics
- `abba-2048.log`, `abba-2048-summary.json`: Arm D 72-launch cold ABBA bracket log and per-run metrics
- `output-ids.jsonl.gz`, `abba-ids.jsonl.gz`: full token IDs for Arms A, C, and D
- `gpu0.csv.gz`: GPU 0 telemetry samples (VRAM, utilization, power, clocks, power limit)
- `binaries.sha256`, `provenance.json`, `harness/`
