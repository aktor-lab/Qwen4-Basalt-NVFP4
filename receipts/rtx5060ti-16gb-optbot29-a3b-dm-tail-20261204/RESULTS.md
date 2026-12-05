# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`): optbot29 A3B CPU-tier parity and device-planned MoE tail (`e5a59abf`)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**.

> [!WARNING]
> **Verdict: REJECT for 16 GB (batch parity). Arms C and D (speed ABBA) were not run.**
>
> - **Arm A passes.** `dec_moe_parity --a3b` is bitwise equal to the independent host plan in 90 of 90 checks at T = 1, 3, 8, 9, 12 and 16 rows.
> - **Solo passes.** At 128 expert slots with `--deterministic-parity` and real CPU-tier misses, 2304 of 2304 IDs match (6 comparisons × 384). The device planner (`host_moe_plan=0`) and the host planner (`host_moe_plan=1`) give the same IDs at `--spec 0`, with MTP `--spec 8`, and with DFlash2 `df2_max_t=16`.
> - **Batch (`c=4`) fails.** Two launches of host-planned `--spec 0` agree on only 392 of 512 IDs. The six batch gates total 2167 of 3072.
>
> This is the same batched partial-residency nondeterminism that rejected `19f107de` (internal run, 354/512 at 128 slots). The device-planned tail did not cause it: DFlash2 gives the same 512 of 512 IDs under the host and the device planner.

Queue card: `queue/basalt-sm120/001-optbot29-a3b-dm-tail.json` (internal run, `lease_epoch=3`). Follows internal run, `receipts/rtx5060ti-16gb-rebase1263-16gb-fix-20261204/` (archive `basalt-5060ti-16gb-rebase-1263-16gb-fix-19f107de-reject`), whose rule made the batch test mandatory.

## Binaries and settings

| Role | Revision | sha256 |
|---|---|---|
| Candidate `basalt` | `private lab engine` `rebase/qwen4-1263-a3b-1284-1290-1293-dm-tail` `e5a59abf41122a5f2e0b39e573872def449dec1e` (= `40b560297b` + `8897c629` port of #1284/#1290 + #1293 device-planned tail + #1288, `22c4c1d2`, `e5a59abf`) | `0f716fe2…0a87` |
| Test `dec_moe_parity` | same commit | `7cd52b4e…e6dc8` |
| Expert profile | `data/profiles/qwen4exp-40x256.prof` at `e5a59abf` (81,940 B) | `ac2ea854…a40b` |

The binaries were pre-staged in RTX 5060 Ti box's CAS cache and bind-mounted read-only. Nothing was built on `CPU host` or `RTX 5060 Ti box`.

- **Pack:** `Qwen4-35B-A3B-NVFP4.basalt`, the same as internal runs.
- **Drafters:** MTP (`--drafter mtp`) and the local NVFP4 DFlash2 (`--dflash2 …/basalt-16gb-dflash2/dflash2`).
- **Common flags:** `--expert-cache 128 --adapt-swaps 0 --peer-adapt-swaps 0 --kv int8 --kv-resident 0 --ple-io direct --suffix-draft 0 --prompt-cache 0 --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --prefill-cpu-share 0`.
- **Planner arms:** the host arm uses `--exp host_moe_plan=1,a3b_down_stream_min=65` and the device arm `host_moe_plan=0,a3b_down_stream_min=65`. The DFlash2 arms add `df2_max_t=16,df2_solo_policy=0`.
- **Isolation:** each container gets only `nvidia.com/gpu=0` with `CUDA_VISIBLE_DEVICES=0`, and asserts that `/dev/nvidia1` is absent.
- **Power limit:** 180 W.

**The profile differs from internal runs.** Those runs used `profile.bin` (`2a49b086…`, 40,980 B, the recipe repo's `configs/qwen4exp-40x256.prof`). This run used the card's `data/profiles/qwen4exp-40x256.prof` from the engine tree, the 16 GB-learned profile added in `c1f0fa1d`.

**`--deterministic-parity` forces `o.batch = 0`** (`cli/options.cpp`), which serves one GEN at a time. So the solo arms use it, but the `c=4` arms run the real batched path (`--max-running 4`) without it. That batched path is the one the archive rule requires us to gate.

## Arm A: `dec_moe_parity --a3b` passes (90 of 90 bitwise equal)

- **Layer 0** is 2048 wide with 512-wide experts, format 40, covered on CUDA0.
- **Every check is bitwise equal at every width.** At T = 1, 3, 8, 9, 12 and 16 rows, the route, split route, tail, all six combine variants, staged split, staged rows, staged tail and the peer variants match the host plan. This includes the routed rows at 9, 12 and 16: for example `tail T=16` differs in 0 of 32768 and `combine, peers T=16` in 0 of 65536.
- **Not covered:** `glue` is skipped (`DEC_GU2=2` is not set). The two-card window is also skipped, because its kernels are built for 640-wide experts.
- Full output is in `armA-dec_moe_parity.txt`.

## Arm B: greedy identity at 128 slots (128 tokens, conv/struct/prose solo, plus code in batch)

### Solo (`c=1`, `--deterministic-parity`): PASS, 2304/2304

| Check (384 IDs) | Result |
|---|---|
| host `--spec 0` A/A | **384/384** |
| device `--spec 0` vs host `--spec 0` | **384/384** |
| host MTP `--spec 8` vs host `--spec 0` | **384/384** |
| device MTP `--spec 8` vs host `--spec 0` | **384/384** |
| host DFlash2 t=16 vs host `--spec 0` | **384/384** |
| device DFlash2 t=16 vs host `--spec 0` | **384/384** |

### Batch (`c=4`, real batched path): FAIL, 2167/3072

| Check (512 IDs) | Matched | First diff per stream (conv, struct, prose, code) |
|---|---|---|
| host `--spec 0` A/A | **392/512** | 38, –, –, 96 |
| device `--spec 0` vs host `--spec 0` A | **391/512** | 38, –, –, 96 |
| host MTP vs host `--spec 0` A | **286/512** | 14, –, 61, 80 |
| device MTP vs host `--spec 0` A | **366/512** | 14, –, –, 96 |
| host DFlash2 t=16 vs host `--spec 0` A | **366/512** | 14, –, –, 96 |
| device DFlash2 t=16 vs host `--spec 0` A | **366/512** | 14, –, –, 96 |

Pairwise among the batch launches (from `output-ids.jsonl.gz`):

- **DFlash2, host vs device:** 512/512 identical.
- **Device `--spec 0` vs host `--spec 0` launch B:** they differ only from token 46 of conv.
- **Device MTP vs device `--spec 0` and both DFlash2 runs:** they differ only in conv, from token 14 or 31.
- **Host MTP is the outlier.** It also diverges in prose (token 61) and code (token 80).
- **Struct never diverges.**

The divergence is mid-stream drift that changes from launch to launch, mostly in the conv stream. It is not tied to the planner. In internal run the champion (`6b8c080c`) scored 512/512 on the same kind of checks, so the batched CPU-miss path on the #1263 base is still a regression against it.

### CPU-tier misses (required: they really happen)

| Run | Decode misses / lookups | MoE tail | Captured windows |
|---|---|---|---|
| solo `--spec 0` (H, H, D) | 116,447 / 122,880 (94.8%) | host, host, **device** | T1–T2 |
| solo MTP (H, D) | 412,322 / 428,480 (96.2%) | host, **device** | T1–T8 |
| solo DFlash2 t=16 (H, D) | 288,659 / 301,440 (95.8%) | host, **device** | T1–T8 (`--deterministic-parity` fixes the solo window at 8 even with `df2_max_t=16`) |
| batch `--spec 0` (H A, H B, D) | 386,226 / 403,520; 333,220 / 348,480; 480,268 / 502,720 | host, host, **device** | batch rows 1–4 |
| batch MTP (H, D) | 325,862 / 339,840; 456,218 / 477,120 | host, **device** | batch rows 1–8 |
| batch DFlash2 t=16 (H, D) | 719,090 / 751,040 (both) | host, **device** | batch rows 2, 4, 6–16 (all ≤ 16) |

The device arms log `the MoE tail planned on the device`. The host arms log `the device-planned MoE tail is off: host planning requested`. Every DFlash2 batch window fits in 16 rows.

## Arms C and D: not run

Arm B failed, so the cold ABBA speed arms were not run, as the fail-closed rule requires. Their harness (`harness/measureCD.py`, `harness/abbaCD.py`) is staged on RTX 5060 Ti box and kept here for the follow-up. The prompts would be chat (`conv.ids`), thinking (the same turn with an open `<think>`) and code. Each cell runs host, device, device, host at 128 slots, `c` = 1, 4 and 8, holding `a3b_down_stream_min=65`. Indicative single-launch Arm B decode rates are not a speed result: solo DFlash2 reached 12.8–95.3 tok/s per prompt at 128 slots with 94–96% of lookups missing the cache.

## Next step

- **The batch drift is in the batched CPU-miss/verify path of the #1263 base.** It reproduces at `--spec 0` with the host planner, so it is not #1293.
- **Next, diff the BGEN multi-stream path against the `6b8c080c` champion tree.** Start with `expert_pool_dispatch_multi` callers under BGEN, the batch-window row strides, and whether batch windows share CPU-pool scratch across streams. Then rerun this exact Arm B (batch only, about 15 minutes on RTX 5060 Ti box).

## Guardrails

- **15 container launches on GPU 0 only:** 1 for Arm A and 14 for Arm B. The GPU 1 (Vault) compute-app list was identical before and after every launch, and no container saw `/dev/nvidia1`.
- **Root disk on `RTX 5060 Ti box`:** 16,465,854,464 bytes free at every sample, above the 16,000,000,000 floor. Runs and logs live in `<work>/runs/basalt-16gb-optbot29/` on `tank/home`. Binaries were mounted read-only from the CAS cache, not copied.
- **GPU 0 at close-out:** idle at 2 MiB with no containers running. Minimum free VRAM during the runs was 11,059 MiB.

## Files

- `armA-dec_moe_parity.txt`: Arm A output
- `gateB-solo-summary.json`, `gateB-batch-summary.json`: per-run misses, MoE-tail state, windows, VRAM and comparisons
- `output-ids.jsonl.gz`: token IDs from every Arm B launch
- `gpu0.csv.gz`: GPU 0 samples, with the power limit
- `raw-logs.tar.gz`: engine stderr plus root-disk and Vault before/after records
- `binaries.sha256`, `provenance.json`, `harness/`
