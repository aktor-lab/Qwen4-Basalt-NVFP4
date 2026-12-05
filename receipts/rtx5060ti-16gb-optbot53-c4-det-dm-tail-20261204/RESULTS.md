# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`): optbot53 A3B c=4 determinism & device-planned MoE tail (`9876d94a`)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**.

> [!WARNING]
> **Verdict: REJECT for 16 GB (batch `c=4` A/A parity fail at 128 slots). Stopped immediately after parity failure; S256, Arm C (solo/spec), and Arm D (ABBA) were not run.**
>
> - **Arm A passes.** `dec_moe_parity --a3b` is bitwise equal to the independent host plan in **90 of 90** checks at T = 1, 3, 8, 9, 12, and 16 rows (including staged split, rows, and tail).
> - **Arm B (`batchAA` at 128 slots, `c=4` real BGEN `--spec 0`) fails.** Two identical cold launches with `host_moe_plan=1,a3b_down_stream_min=65` agree on only **362 of 512** token IDs (`first_diff=[46, null, 90, 96]` across conv, struct, prose, code).
> - Pinning nonresident A3B decode experts to the CPU in both planners (`9876d94a`) did **not** eliminate the batched partial-residency nondeterminism seen on parent `e5a59abf` (internal run, 392/512) and `19f107de` (internal run, 354/512).

## Candidate & Provenance

- **Item:** #56 (`queue/basalt-sm120/001-optbot53-16gb-c4-det-dm-tail.json`), `lease_epoch=4`
- **Repository / Branch / Commit:** `private lab engine` `fix/qwen4-1263-16gb-batch-c4-determinism` `9876d94a979bcdd6813e82a9be7c7c91a5a21712` (parent `e5a59abf41122a5f2e0b39e573872def449dec1e`)
- **Verified digests (`binaries.sha256`):**
  - `basalt`: `9faee67219811a376684c8c1377f00f1d93dd5bab74aed274601930fd3651eea`
  - `dec_moe_parity`: `7cd52b4e31cba22a84d623362bb294b87dcf3923e31ac58cd7966c60213e6dc8`
  - `qwen4exp-40x256.prof`: `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b`
- **Target GPU:** `RTX 5060 Ti box` — NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`, 180 W power limit), strictly isolated from GPU 1 (Vault).

## Arm A: `dec_moe_parity --a3b` — PASS (90/90)

- Exit code `0`, 90/90 bitwise equal across widths `T = 1, 3, 8, 9, 12, 16`.
- All 18 staged checks (`staged split`, `staged rows`, `staged tail` for each T) reported `bitwise equal (0 differ)`.
- Full output in `armA-dec_moe_parity.txt` and `armA.json`.

## Arm B: `batchAA` at 128 slots (`c=4` real BGEN, `--spec 0`) — FAIL (362/512)

Common flags: `--expert-profile data/profiles/qwen4exp-40x256.prof --expert-cache 128 --adapt-swaps 0 --peer-adapt-swaps 0 --kv int8 --kv-resident 0 --ple-io direct --suffix-draft 0 --prompt-cache 0 --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --prefill-cpu-share 0 --max-context 8192 --max-running 4 --spec 0`, `--exp host_moe_plan=1,a3b_down_stream_min=65`, `temperature=0`, 128 tokens × 4 internal run fixtures (conv, struct, prose, code).

| Run | Decode misses / lookups | MoE tail | Batch windows captured | Row-width seq | Round groups (`1g/2g/3g/4g`) | PCIe probe (`pcie_frac`) | Min free VRAM | Max power |
|---|---|---|---|---|---|---|---|---|
| `S128-batch-s0-H-det0-A` | 381,587 / 400,320 (95.3%) | host (`host planning requested`) | T1–T4, batch 1–4 rows | `[1, 4, 2, 3]` | `115 / 7 / 2 / 0` | 13.6 GB/s (`0.38`) | 12,065 MiB | 58.90 W |
| `S128-batch-s0-H-det0-B` | 326,350 / 341,440 (95.6%) | host (`host planning requested`) | T1–T4, batch 1–4 rows | `[1, 4, 2, 3]` | `55 / 7 / 10 / 0` | 13.0 GB/s (`0.36`) | 12,065 MiB | 59.78 W |

### Comparison

| Check | Matched | First diff per stream (`conv, struct, prose, code`) | Verdict |
|---|---|---|---|
| `batch_s0_host_AA` | **362 / 512** | `46, –, 90, 96` | **FAIL** |
| `batch_s0_device_AA` | not run | stopped after failure | **FAIL (fail-closed)** |
| `batch_s0_device_vs_host` | not run | stopped after failure | **FAIL (fail-closed)** |

### Diagnostic Observations

1. **Real CPU-tier misses confirmed:** 95.3%–95.6% of decode expert lookups missed the 128-slot VRAM cache to the CPU tier, and all four streams overlapped (batch windows captured for 1, 2, 3, and 4 rows).
2. **Dynamic batch-round grouping & lookup counts differ between identical cold launches:** Run A executed `1 groups x115, 2 groups x7, 3 groups x2` (400,320 total decode lookups), whereas Run B executed `1 groups x55, 2 groups x7, 3 groups x10` (341,440 total decode lookups), and the startup PCIe probe differed slightly (`13.6 GB/s -> pcie_frac 0.38` vs `13.0 GB/s -> pcie_frac 0.36`).
3. **Failure persists despite CPU-pinning nonresident experts:** Even with `9876d94a` pinning nonresident A3B decode experts to the CPU in both planners, host-planned `c=4` `--spec 0` still diverges mid-stream in 3 of 4 streams (conv@46, prose@90, code@96; struct@128/128), consistent with batch-width-dependent nondeterminism outside the nonresident CPU-vs-PCIe routing decision (e.g., BGEN multi-stream scheduling / batch row-width GEMM or reduction / shared scratch).

## Remaining Arms (Not Run)

Per the fail-closed rule ("Stop immediately on any parity failure"), `batch_s0_device_AA`, S256 (`batchAA` at 256 slots), Arm C (solo 128 slots + solo/c=4 MTP & DFlash2 parity), and Arm D (pinned ABBA) were not run.

## Guardrails

- **3 container launches on GPU 0 only:** 1 for Arm A and 2 for Arm B S128. GPU 1 (Vault) compute-app list was identical before and after every launch (`vault_changed_launches = 0`), and no container saw `/dev/nvidia1`.
- **Root disk on `RTX 5060 Ti box`:** minimum free space across 131 samples was `16,465,846,272` bytes (above the `16,000,000,000` byte floor). All runs and logs stayed on `tank/home` (`<work>/runs/basalt-16gb-optbot53/`).
- **GPU 0 at close-out:** idle at `2 MiB` VRAM used, `15,849 MiB` free, `7.52 W`, zero containers running.

## Files

- `armA-dec_moe_parity.txt`, `armA.json`: Arm A `dec_moe_parity --a3b` output and parsed summary
- `gate-batchAA-S128.log`, `gate-batchAA-S128-summary.json`: Arm B S128 gate log and per-run metrics/comparisons
- `output-ids.jsonl.gz`: full token IDs from both Arm B launches
- `gpu0.csv.gz`: GPU 0 telemetry samples (VRAM, utilization, power, clocks, power limit)
- `binaries.sha256`, `provenance.json`, `harness/`
