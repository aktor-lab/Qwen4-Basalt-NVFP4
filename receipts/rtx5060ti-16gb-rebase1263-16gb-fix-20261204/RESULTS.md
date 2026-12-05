# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`): #1263 rebase with the 16 GB fix (`19f107de`), low-cache parity gate

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)**.

> [!WARNING]
> **Verdict: REJECT for 16 GB (batch parity). Speed A/B not run.** Porting `6b8c080c` fixes the solo path at partial residency. MTP and DFlash2 (`df2_max_t` 8, 16 and 40) now equal `--spec 0` on 384/384 IDs and repeat 384/384 from launch to launch at 128, 256 and 6300 expert slots. The three batched-verify crashes from internal run are gone. The batched path (`c=4`) is still not lossless, though. Batch MTP and DFlash2 differ from batch `--spec 0` at 128, 256 and 5600 slots, and at 128 and 256 slots batch `--spec 0` and batch MTP do not repeat between launches. The RTX 5060 Ti box champion passes all of these batch checks (512/512 on every one), so the candidate is a regression against it. Because the parity gate failed, the 8K speed A/B was not run.

Queue card: `queue/basalt-sm120/002-rebase-1263-dflash2-16gb-fix.json` (internal run, `lease_epoch=2`). Follows internal run, `receipts/rtx5060ti-16gb-rebase1263-gate-20261204/`.

## Binaries

| Role | Revision | Binary sha256 |
|---|---|---|
| Candidate | `private lab engine` `rebase/qwen4-1263-dflash2-16gb-fix` `19f107de15be41527ee2d235626d659bc42659ec` (= `40b560297b` + `e79eee781` partial-residency port of `6b8c080c` + `19f107de` port of upstream #1290) | `4ccd6691dd9db1e5ad59f6d1a883419e408c79a205576d83776397e7fc7e9760` |
| Attribution: port only | `e79eee78115395dbb7b5f19942d50f267ca993df` | `fb57ed8a568fbdda73223645d69834a78d9e50b9984cf268fa0c2b8df043b909` |
| Attribution: upstream + #1290 | `af7153c7` + the `19f107de` diff applied locally (uncommitted, `out/base-af7153c7-pr1290.diff` on the build host) | `04066aab2e8a995fa71196fb6afe0809aa7b88cb7aa901a041e2af22131ecaa1` |
| Upstream baseline | `af7153c7a74427d1bcf4e1987166cdaafa551a76` (internal run binary) | `af251082c4149c894c0deb313d417af01a8e1b8eeb06db2045e3654f396cc93a` |
| RTX 5060 Ti box champion | `fix/16gb-partial-residency-dflash2` (`6b8c080c` on `388803c7`) | `8d66157a1e70cce87abaec6dc3b07269eb6622892d4d39a0155d5b7b0d74c3e1` |

**Build.** The RTX PRO 6000 box CAS entry `1d3204a3…` that the queue card points to contains only `manifest.json` and no binary. It was also built on Ubuntu 26.04 (glibc 2.43), while the run containers are Debian 13 (glibc 2.41). For those two reasons the candidate was rebuilt with internal run's `qwen4-deb13-builder` container on `RTX PRO 4500 box`, CPU-only and pinned to CCD1 (`--cpuset-cpus 6-11,18-23`, `nice 15`). It was an incremental build in internal run's `build-rebase1263` tree, with the same CUDA 13.3 and flags. The binary needs GLIBC_2.38 at most and runs in `python:3.12-slim`. The CAS manifest itself records `ptxas_gate.passed=false` and `tier0_passed=false`, which disagrees with the queue note. No build ran on `CPU host` or `RTX 5060 Ti box`, and the RTX PRO 6000 box GPU benchmark was not touched.

**Settings** are internal run's, unchanged: `--kv int8 --kv-resident 0 --prompt-cache 0 --mmap-experts --ple-io direct --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --adapt-swaps 0 --prefill-cpu-share 0 --expert-profile`, with the pre-#1263 pack `Qwen4-35B-A3B-NVFP4.basalt`. Containers run rootless docker with `--device nvidia.com/gpu=0`, `CUDA_VISIBLE_DEVICES=0` and `--read-only --network=none --memory=15g`, and each asserts that `/dev/nvidia0` is present and `/dev/nvidia1` is absent. Identity runs are 128-token greedy: solo is 3 prompts (384 IDs), batch is 4 concurrent streams (512 IDs). Upstream `af7153c7` runs were reused from internal run's logs (same binary, settings and card) where they had completed.

**Harness changes from internal run.** `identity.py` and `parity_gate.py` now accept a stream that reaches EOS before 128 tokens, and the comparison counts a length mismatch as a divergence. In internal run this case aborted the harness: `af7153c7` batch `--spec 0` at 5600 slots stopped at 86 tokens. No candidate stream ended early.

## 1. Solo gate: PASS on the candidate's own `--spec 0`

| Slots | MTP `--spec 8` vs `--spec 0` | DFlash2 t=8 / t=16 / t=40 vs `--spec 0` | A/A (2 launches): s0 / MTP / t=8 / t=16 / t=40 | `--deterministic-parity` s0 A/A | Min free VRAM |
|---|---|---|---|---|---|
| 128 | **384/384** | **384/384 / 384/384 / 384/384** | 384/384 on all five | 384/384 | 11,483 MiB |
| 256 | **384/384** | **384/384 / 384/384 / 384/384** | 384/384 on all five | 384/384 | 11,161 MiB |
| 6300 | **384/384** | **384/384 / 384/384 / 384/384** | 384/384 on all five | 384/384 | 1,589 MiB |

For comparison, internal run's `40b560297b` scored 5–57/384 on speculation vs `--spec 0` and 22–153/384 on A/A in the same cells. With `--deterministic-parity`, MTP and DFlash2 t=8 equal the det-1 `--spec 0` 384/384 at 128 slots and DFlash2 t=8 also at 256. At 256 (MTP) and at 6300 they reach 258–289/384, diverging from token 29 in one prompt. That flag computes misses on the CPU and is informational here.

### Candidate `--spec 0` vs upstream `af7153c7`: 9/384, 7/384 and 4/384. The port causes this, on purpose.

| Comparison (solo `--spec 0`) | e128 | e256 | e6300 |
|---|---|---|---|
| candidate vs `af7153c7` | 9/384 | 7/384 | 4/384 |
| port-only `e79eee78` vs candidate | **384/384** | **384/384** | **384/384** |
| `af7153c7`+#1290 vs candidate | 9/384 | 7/384 | 4/384 |
| `af7153c7` vs itself at other slot counts (128↔256, 128↔6300, 256↔6300) | 10, 18, 8/384 (diverges at token 0–2) | | |
| candidate vs itself at other slot counts | 145, 130, 129/384 (one prompt identical at every slot count) | | |

The whole `--spec 0` change comes from the `6b8c080c` port. #1290 has no effect on these outputs. Upstream strides the partial-residency CPU-expert rows by `geometry::H` (2560) where A3B rows are `n_embd` = 2048 wide. Every multi-row dispatch therefore reads misplaced rows, so upstream output depends on which experts miss the cache and changes with slot count from the first token. Upstream's `--spec 0` is not a valid oracle at partial residency. The port also makes the candidate's output much more consistent across slot counts. `af7153c7`+#1290 still fails MTP: 17/384 vs its `--spec 0` and 28/384 A/A.

## 2. Batch gate (`c=4`): FAIL. The champion passes the same checks.

| Check (512 IDs) | Candidate e128 | Candidate e256 | Candidate e5600 | Champion e128 | Champion e5600 |
|---|---|---|---|---|---|
| `--spec 0` A/A | **354/512** | **430/512** | 512/512 | 512/512 | 512/512 |
| MTP A/A | **422/512** | **397/512** | 512/512 | 512/512 | 512/512 |
| DFlash2 t=8 A/A | 512/512 | 512/512 | 512/512 | 512/512 | 512/512 |
| MTP vs `--spec 0` | **353/512** | **398/512** | **406/512** | 512/512 | 512/512 |
| DFlash2 t=8 vs `--spec 0` | **387/512** | **471/512** | **413/512** | 512/512 | 512/512 |
| DFlash2 t=16 / t=40 vs `--spec 0` | 387 / 387 | 471 / 471 | 413 / 413 | — | — |
| min free VRAM (s0 / t=40) | 12,065 / 10,945 MiB | 11,849 / 10,729 MiB | 3,459 / 2,339 MiB | 12,073 MiB (s0) | 3,467 MiB (s0) |

Divergence starts mid-stream (token 17–124) in streams 0 and 2, the conversational and prose prompts. Streams 1 and 3 match. The port-only `e79eee78` build gives the same batch output as the candidate at e5600 (512/512). At e128 it matches the candidate on 354/512 IDs, the same drift the candidate shows against its own second launch. #1290 is therefore not the cause. Batch `--spec 0` no longer crashes at 128 or 256 slots. `af7153c7` and `af7153c7`+#1290 still fail there with `ERR verify: batch commit: an illegal memory access was encountered`. Batched partial residency is still nondeterministic, though, and speculation is not lossless at any slot count.

Not yet tested: the cause of the remaining batch drift. The commit message says #1284's verify-window width fix (`91d52a2e`) is "already covered by the partial-residency port". The batch-only drift suggests some multi-stream path in the #1263 base still uses a 2560-wide stride or a fixed window. The next step is to diff the batched CPU-miss/verify path (`expert_pool_dispatch_multi` callers under BGEN) between `6b8c080c`'s tree and `19f107de`.

## 3. Batched-verify crash arms (8K cold `single-user-turn-v1`, code, 400 tokens, candidate only, 1 launch each)

| Arm | Internal run `40b560297b` | Candidate `19f107de` | Champion (internal run, for reference) |
|---|---|---|---|
| `c=4 df2_max_t=16`, 5600 slots | crash 2/2 | **OK**, 131.79 tok/s, min free 2,183 MiB | 127.46 |
| `c=4 df2_max_t=16`, 4200 slots | crash 2/2 | **OK**, 101.94 tok/s, min free 4,545 MiB | 113.95 |
| `c=8 df2_max_t=40`, 5600 slots | SIGSEGV 2/2 | **OK**, 164.83 tok/s, min free 1,209 MiB | 148.44 |

The SIGSEGV is fixed. These tok/s figures are single, unbracketed launches from an engine whose batch output is not lossless. They are not a speed result and must not be compared with the champion.

## 4. 8K speed A/B: not run

Section 2 fails the gate. The champion figures this would have been measured against are `c=1` spec 0 70.21 / MTP 87.57 / DFlash2 t=8 94.26; `c=4` t=8 126.27 / t=16 127.46 / t=40 125.18; and `c=8` t=8 145.15 / t=40 148.44 tok/s.

## 5. Guardrails

- 95 container launches on GPU 0 only. The GPU 1 (Vault) compute-app list was identical before and after every launch, and no container saw `/dev/nvidia1`.
- Root disk on `RTX 5060 Ti box`: at least 16,465,854,464 bytes free at every launch (floor 16,000,000,000). Binaries, logs and caches live in `<work>/runs/basalt-16gb-r1263fix/` on `tank/home`. The temporary binaries were deleted at close-out.
- GPU 0 was idle (2 MiB) with no containers running at close-out.

## Files

- `gate36-summary.json`: solo and batch gate (candidate, `af7153c7`)
- `attr36-summary.json`: `--spec 0` attribution (port only; `af7153c7`+#1290)
- `champ36-summary.json`: champion batch reference
- `crash36-summary.json`: batched-verify crash arms
- `gate.log.txt`: combined run log
- `output-ids.jsonl.gz`: token IDs from every launch
- `gpu0.csv.gz`: GPU 0 samples
- `raw-logs.tar.gz`: engine stderr plus root-disk and Vault before/after records
- `binaries.sha256`, `provenance.json`, `harness/`
