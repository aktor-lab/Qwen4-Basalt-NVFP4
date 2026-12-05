# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`) — #1263 rebase champions (`40b560297b`) low-cache gate and 8K speed A/B

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**.

> [!WARNING]
> **Verdict: REJECT for 16 GB as built.** `40b560297b` does not carry the 16 GB partial-residency fix `6b8c080c` (`fix/16gb-partial-residency-dflash2`). On this card its speculative decode (MTP and DFlash2) is not lossless against `--spec 0`, is not repeatable from launch to launch, and it crashes (`SIGSEGV in verify batch: the CPU experts of layer`) at `c=4 df2_max_t=16` and `c=8 df2_max_t=40`. The same-toolchain upstream baseline `af7153c7` shows the same parity failures, so the defect comes with #1263's base, not with our rebase commits. The plain `--spec 0` path is clean (384/384 vs `af7153c7`, repeatable) and 8.7% faster than the RTX 5060 Ti box champion. Forward-port `6b8c080c` onto the rebase and re-run this gate before any 16 GB use.

Queue card: `queue/basalt-sm120/015-rebase-1263-dflash2-champions-brain0-16gb.json` (internal run, `lease_epoch=1`).

## What was run

| Role | Revision | Binary sha256 |
|---|---|---|
| Candidate | `private lab engine` `rebase/qwen4-1263-dflash2-champions` `40b560297b5a9730c86497d266a8801aacdb2d17` | `71268e7c1699703c7a219037306ca3ef7fd82397d43a3535e3583e77e5f92a85` |
| Parity baseline | upstream #1263 head `af7153c7a74427d1bcf4e1987166cdaafa551a76`, same deb13 toolchain | `af251082c4149c894c0deb313d417af01a8e1b8eeb06db2045e3654f396cc93a` |
| RTX 5060 Ti box champion | `fix/16gb-partial-residency-dflash2` (`6b8c080c` on Wave-5 `388803c7`) | `8d66157a1e70cce87abaec6dc3b07269eb6622892d4d39a0155d5b7b0d74c3e1` |

No build ran on `CPU host` or `RTX 5060 Ti box`: the candidate and baseline are the deb13 sm_120 binaries built earlier on `RTX PRO 4500 box` (`rtx5090-wave67-screen-20261204/out/`), copied to `rtx5060ti:<work>/runs/basalt-16gb-rebase1263/bins/` (ZFS `tank/home`) and checked by sha256. The champion is the existing `basalt-16gb-wave6/bins/fix-16gb-df2`. Note that this binary's git stamp is `388803c702`; the queue text calls it `4849207c8c`, which is the Wave-6-full revision and does not contain the fix.

Common engine settings: `--kv int8 --kv-resident 0 --prompt-cache 0 --mmap-experts --ple-io direct --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 --expert-profile`, pre-#1263 pack `Qwen4-35B-A3B-NVFP4.basalt`, harness from `basalt-16gb-wave6` (native `--serve` protocol, so `--answer-room` and `--calibrate-prompts`, which are Python-server options, do not apply). Containers: rootless docker, `--device nvidia.com/gpu=0`, `CUDA_VISIBLE_DEVICES=0`, `--read-only --network=none --memory=15g`, asserting `/dev/nvidia0` present and `/dev/nvidia1` absent.

## 1. Low-cache parity gate (128-token greedy IDs; solo = 3 prompts, batch = 4 streams)

`--deterministic-parity` exists only in the candidate. `af7153c7` and the champion reject it as an unknown argument, so cross-build comparisons use the default mode, and the flag is reported separately. It is solo-only (`BGEN` is refused), and by design it computes cache misses on the CPU, so its `--spec 0` output differs from the default mode's (133/384 at e128).

### Candidate vs `af7153c7`

| Mode | Slots | Arm | Candidate vs baseline | Baseline A/A | Candidate A/A |
|---|---|---|---|---|---|
| solo | 128 | `--spec 0` | **384/384** | 384/384 | 384/384 (`--deterministic-parity`) |
| solo | 256 | `--spec 0` | **384/384** | — | 384/384 (`--deterministic-parity`) |
| solo | 6300 | `--spec 0` | **384/384** | — | — |
| solo | 128 | MTP `--spec 8` | 27/384 | **57/384** | 142/384 |
| solo | 256 | MTP `--spec 8` | 138/384 | — | — |
| solo | 6300 | MTP `--spec 8` | 15/384 | — | 153/384 |
| batch | 128 | MTP `--spec 8` | 76/512 | 512/512 | 76/512 |
| batch | 256 | MTP `--spec 8` | 129/512 | — | — |
| batch | 5600 | MTP `--spec 8` | **512/512** | — | — |
| batch | 128 | `--spec 0` | both crash: `ERR verify: batch commit: an illegal memory access was encountered` | crash 2/2 | crash 2/2 |
| batch | 5600 | `--spec 0` | not compared (harness aborted: one stream stopped at 86 tokens on both builds) | — | — |
| solo/batch | any | DFlash2 | no baseline: `af7153c7` has no `--dflash2` | — | see below |

The speculative rows cannot gate anything: the baseline itself does not repeat (57/384 between two launches of the same binary), so a candidate-vs-baseline mismatch there is not evidence about the rebase commits.

### Speculation vs `--spec 0` on the same binary (must be identical for exact speculative decoding)

| Binary | Mode / slots | MTP vs `--spec 0` | DFlash2 `df2_max_t=8` vs `--spec 0` | DFlash2 A/A |
|---|---|---|---|---|
| champion | solo e6300 | 384/384 (Wave-6 receipts) | **384/384** (this session) | 384/384 (Wave-6 receipts) |
| `af7153c7` | solo e128 / e6300 | 12/384, 11/384 | — | — |
| candidate | solo e128 | 5/384 | 40/384 | 35/384 default; 384/384 with `--deterministic-parity` |
| candidate | solo e256 | 9/384 | 57/384 | 384/384 with `--deterministic-parity` |
| candidate | solo e6300 | 9/384 | 11/384 | 22/384 |
| candidate, `--deterministic-parity` | solo e6300 | 10/384 | 9/384 | — |
| candidate | batch e128 / e5600 | — | — | 512/512, 512/512 |

Every speculative solo run on `af7153c7` and on the candidate differs from `--spec 0` at token 0 or within the first few tokens. `--deterministic-parity` makes the candidate's speculative output repeatable but still different from its own `--spec 0`.

### Does `40b560297b` have the 16 GB DFlash2 fix?

No. `6b8c080c` is not an ancestor of `40b560297b`, and `src/models/qwen4exp/decode/expert_dispatch.cpp` in both `40b560297b` and `af7153c7` still strides the partial-residency verify buffers by `geometry::H` (2560) at lines 272–285 where `6b8c080c` uses the runtime `n_embd` (2048 on A3B). The three symptoms that commit fixed all reappear on the candidate: speculative output differs from plain, solo launches do not repeat, and the batched verify crashes:

| Arm (8K, cold, 400 tokens, code) | Champion | Candidate |
|---|---|---|
| `c=4 df2_max_t=16`, 5600 slots | 127.46 tok/s, 2/2 OK | crash 2/2 (backtrace, no output) |
| `c=4 df2_max_t=16`, 4200 slots | 113.95 tok/s, 2/2 OK | crash 2/2 (backtrace, no output) |
| `c=8 df2_max_t=40`, 5600 slots | 148.44 tok/s, 2/2 OK | crash 2/2: `SIGSEGV ... in verify batch: the CPU experts of layer (21)` |

There is no VRAM regression: at equal slot counts the candidate's minimum free VRAM is within 12 MiB of the champion's in every cell, and no run was preempted or ran out of memory.

### Comparison with the `9e738488`-lineage output

Candidate `--spec 0` vs champion `--spec 0`: 3/384 (e128), 7/384 (e256), 6/384 (e6300); `af7153c7` vs champion: 8/384 and 7/384. This is the known #1263 caveat (output on the pre-#1263 pack differs from the old oracle from token 0), seen here on the plain path as well.

## 2. 8K speed A/B vs the RTX 5060 Ti box champion

Cold `single-user-turn-v1`, 8192 input tokens, 400 new tokens, order champion / candidate / candidate / champion per fixture, wall decode tok/s (aggregate for `c>1`), mean of the launches shown.

| Cell | Slots | Fixture | Champion | Candidate | Delta | Candidate output |
|---|---|---|---|---|---|---|
| `c=1 --spec 0` | 7000 | code | 70.61 | 77.34 | +9.5% | repeatable |
| `c=1 --spec 0` | 7000 | technical-prose | 69.81 | 75.34 | +7.9% | repeatable |
| `c=1` MTP `--spec 8` | 6400 | code | 91.65 | 106.77 | +16.5% | launches differ |
| `c=1` MTP `--spec 8` | 6400 | technical-prose | 83.51 | 94.61 (102.80 / 86.42) | +13.3% | launches differ; r2 stopped at 209 tokens |
| `c=1` DFlash2 `t=8` | 6300 | code | 100.88 | 109.49 (99.85 / 119.12) | +8.5% | launches differ |
| `c=1` DFlash2 `t=8` | 6300 | technical-prose | 87.64 | 82.93 | −5.4% | stopped at 122 tokens |
| `c=4` DFlash2 `t=8` | 6200 | code | 128.46 | 158.40 | +23.3% | repeatable |
| `c=4` DFlash2 `t=8` | 6200 | technical-prose | 124.09 | 205.06 | not comparable | one stream stopped at 65 tokens, 94% acceptance |
| `c=4` DFlash2 `t=40` | 6200 | code | 125.18 | 190.12 | +51.9% | repeatable |
| `c=8` DFlash2 `t=8` | 5600 | code | 145.15 | 173.27 | +19.4% | repeatable; 0 drafts offered on both builds |
| `c=8` DFlash2 `t=40` | 5600 | code | 148.44 | crash | — | SIGSEGV 2/2 |

Cell means over all launches: `c=1 --spec 0` 70.21 → 76.33 (+8.7%), `c=1` MTP 87.57 → 100.69 (+15.0%), `c=1` DFlash2 `t=8` 94.26 → 96.21 (+2.1%), `c=4` DFlash2 `t=8` 126.27 → 181.73 (+43.9%, inflated by the short prose stream). TTFT is unchanged (2.4–2.6 s at `c=1`, 8.5 s at `c=4`, 16.8–17.0 s at `c=8`). Minimum free VRAM: candidate 1,091–1,947 MiB, champion 1,091–1,957 MiB.

Only the `--spec 0` row is a like-for-like speed result. Every speculative number for the candidate comes from an engine whose speculative output is known to be wrong on this card, so those deltas show what the rebase may be worth once fixed and nothing more. The champion's output never changed between launches in any cell. 32K and 128K were not run: the plan made them conditional on a clean `c=1` win, and `c=1` DFlash2 is neither clean nor a clear win.

## 3. Guardrails

- Root disk on `RTX 5060 Ti box`: 16,465,858,560 bytes minimum free across all launches (floor 16,000,000,000); 16,465,866,752 at the end. All binaries, logs, tmp and caches are under `<work>/runs/basalt-16gb-rebase1263/` on `tank/home`.
- GPU 1 (Vault): compute-app list identical before and after all 130 launches; no container saw `/dev/nvidia1`. The inherited run scripts read that list with `nvidia-smi -i 1 --query-compute-apps`, which is a read-only query.
- GPU 0 idle (2 MiB used) and no containers left running at close-out.

## 4. Next step

Forward-port `6b8c080c` (runtime `n_embd` strides in `expert_pool_dispatch_multi`, PCIe staging cap) onto `rebase/qwen4-1263-dflash2-champions`, build deb13 sm_120 on the hub, and re-run `harness/parity_gate.py`, `harness/parity2.py` and `harness/speed.py` unchanged. The pass condition is the champion's: speculation equals `--spec 0` and repeats at 128, 256 and production slot counts, and the three crash arms complete. The batch `--spec 0` crash at 128 slots is also present in `af7153c7` and should be checked again after the port.

## Files

- `parity-gate-summary.json`, `parity2-summary.json`, `parity_gate.log.txt`, `parity2.log.txt` — gate runs and comparisons
- `speed-summary.json`, `speed.log.txt` — speed A/B
- `output-ids.jsonl.gz` — generated token IDs for every launch
- `gpu0.csv.gz` — GPU 0 memory, utilisation, power and clock samples per launch
- `raw-logs.tar.gz` — engine stderr, root-disk and Vault before/after records
- `binaries.sha256`, `provenance.json`, `harness/`
