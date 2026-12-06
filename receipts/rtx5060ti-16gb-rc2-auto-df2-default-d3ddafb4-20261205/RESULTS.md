# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120a`, S128/S256 low-cache): RC2 + automatic `dflash2-nvfp4` default (`d3ddafb4`) vs RC2 `6278d542` (internal run)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: REJECT at Tier-1 exact parity.**
> The GB10 c=8 greedy inexactness from internal run **also shows on `sm_120a` 16 GB**.
>
> - d3ddafb4 does what it promises. With no flags, it runs the bundled pack's dflash2 section on the NVFP4 engine. Its output is bit-identical to an explicit `--drafter dflash2-nvfp4` on both builds: **5,396 / 5,396** tokens, 34/34 rows.
> - **Default != `--spec 0`:** **5,012 / 5,396** tokens and 31/34 rows (`fast_gate.py` tier 1 exact: `spec_8` PASS, `spec_0` FAIL at flat index 1,656: ref 264, cand 279).
>   - The **8-slot `bgen8` row fails at both S128 and S256**. Slot 0 (conv) diverges, so bgen8 matches only **1,556 / 1,812** tokens.
>   - At S128, the 4-slot `bgen4` prose slot also diverges at token 120.
> - **This inexactness is already in RC2 `6278d542`.** The A `--drafter dflash2-nvfp4` legs reproduce the same rows and tokens bit for bit. B `--spec 0` == A `--spec 0` on 5,396 / 5,396 tokens.
> - **The default moves from exact to inexact.** On this pack the RC2 default drafts nothing, and A default == A `--spec 0` on 5,396 / 5,396 tokens. So the d3ddafb4 change would move the 16 GB one-card server default from an exact path to an inexact one, the same finding as GB10 internal run.
> - Per the card ("if exact"), **no A→B→A speed bracket ran**.
> - **Next step:** gate the fix stack `cea5baa9` (d72817f5 c=8 exactness fix + auto-DF2 default) on RTX 5060 Ti box with this same harness. Internal run got it exact on the RTX PRO 4500 (19/19 incl. bgen8), but it could not run the bundled-pack auto-default leg (no disk for 85d2c8607e). The bundled pack is now staged on RTX 5060 Ti box.

## Binaries and pack

| Role | Commit | CAS sha256 (verified on RTX 5060 Ti box) | Toolchain |
|---|---|---|---|
| A (parent) | Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d` | `58785f8d5df4eae359174850493f436988c6ebc7511913b6ba03f0dd1fe83b93` (the earlier run's parent) | CUDA 13.4.92 (`nvcc-gcc15`) + g++-15 15.3.0, `sm_120a`, Release, `qwen4exp` |
| B (candidate) | `private lab engine` `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c` | `4e5d07d279ef23c2a8c079514bc0b25360e5ee708647a26203a26d5eb59d0223` (RTX PRO 4500 box build, internal runs) | same, `toolchain_check: match` |

- The card's artifact `9bb44325…` (RTX 5090 box) no longer exists and one site cannot reach it (see internal runs). B is therefore the RTX PRO 4500 box CAS build `4e5d07d2` of the same commit.
- Its CAS manifest had no `toolchain` block. The block in `tier1_parity/cas-manifest-cand-4e5d07d2.json` was filled in read-only from the build dir that produced it (`run/build-sm120/CMakeCache.txt` and `CMake{CUDA,CXX}Compiler.cmake`): nvcc 13.4.92, host g++-15 15.3.0, `120a-real`. Both arms use the same `ccache_contract` CUDAFLAGS.
- Zero compiles and zero source edits on RTX 5060 Ti box or CPU host. Both binaries were copied in, and both run on the internal run glibc 2.44 overlay.
- Pack: bundled-DF2 `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607ef80f00d4f6e3a49c6d37ea695e0b1f`, sha256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`, 46,176,601,478 B. It was downloaded to RTX 5060 Ti box `/home` (ZFS) and verified there.
  - RTX 5060 Ti box's own `Qwen4-35B-A3B-NVFP4.basalt` (45,358,979,090 B) has no dflash2 section. d3ddafb4's auto-default would never fire on that pack, so testing it there would mean nothing.
- Hardware: RTX 5060 Ti 16 GB, `RTX 5060 Ti box` only (`CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`; the container asserts `/dev/nvidia1` absent). RTX 5060 Ti box (GPU 1, off-limits) was never touched.
  - The root-disk floor of ≥16 GB was enforced on every 0.6 s tick (16.45 GB free before and after).
  - Lease: RTX 5060 Ti box epoch 16, gpu_run `gate1b` (2,972 s, 16 heartbeats, 0 SSH failures).

## Tier-1 exact parity (`harness/gate279.py` + `harness/leg279.py`)

- Each leg is one fresh `basalt --serve` on the stdin wire, inside the `run-0fc3f1.sh` container with `--memory=15g`.
- Flags: `--deterministic-parity --kv int8 --kv-resident 0 --mmap-experts --expert-cache 128|256 --prompt-cache 0 --max-running 8 --max-context 8192 --ple-io direct --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --prefill-cpu-share 0 --exp a3b_down_stream_min=65,host_moe_plan=0`, plus the leg's own variant flag:
  - `default`: no flag
  - `df2nvfp4`: `--drafter dflash2-nvfp4`
  - `spec0`: `--spec 0`
- `--answer-room` and `--calibrate-prompts` belong to `serve.server` and `speed_receipt.py`. The raw wire has neither.
- Every row is greedy (`temperature=0`). Each leg has 17 rows:
  - 5 solo `GEN` rows at 256 tokens: conv, struct, prose, code, and conv again (repeat check)
  - one 4-slot `BGEN` round at 128 tokens: conv, struct, prose, code
  - one **8-slot `BGEN` round** at 128 tokens: conv, struct, prose, code, chat, thinking, a 2K prefill slice, conv
- Every B-default engine log contains `drafter: the pack's dflash2 section on the NVFP4 engine (default; --drafter or --spec 0 overrides)`.

| pair (S128 + S256) | equal rows | equal tokens | bgen8 tokens | result |
|---|---:|---:|---:|---|
| **B default vs B `--drafter dflash2-nvfp4`** | 34/34 | 5,396/5,396 | 1,812/1,812 | bit-exact |
| **B default vs B `--spec 0`** | **31/34** | **5,012/5,396** | **1,556/1,812** | **FAIL** |
| B `--spec 0` vs A `--spec 0` | 34/34 | 5,396/5,396 | 1,812/1,812 | bit-exact |
| B default vs A `--drafter dflash2-nvfp4` | 34/34 | 5,396/5,396 | 1,812/1,812 | bit-exact (the d3ddafb4 code is not the cause) |
| A `--drafter dflash2-nvfp4` vs A `--spec 0` | 31/34 | 5,012/5,396 | 1,556/1,812 | same rows and tokens as B (pre-existing in RC2) |
| A default vs A `--spec 0` | 34/34 | 5,396/5,396 | 1,812/1,812 | RC2 default drafts nothing on this pack (0/0 drafts) |

Diverged rows. Each one is identical in B default, B df2nvfp4 and A df2nvfp4:

| slots | row | first diff | DF2-NVFP4 (default) | `--spec 0` |
|---|---|---:|---|---|
| S128 | `bgen8:0:conv` | token 0 | `5612 20459 513 279 53566 314` | `1206 3418 6278 5638 20459 11` |
| S128 | `bgen4:2:prose` | token 120 | `… 31708 10426 \| 279 3255 314 23785` | `… 31708 10426 \| 264 21957 4145 3255` |
| S256 | `bgen8:0:conv` | token 0 | `760 15346 6463 1881 264 2972` | `1206 3418 6278 5638 20459 11` |

- **On sm_120a 16 GB the fork is earlier than on GB10.** In the 8-slot round, slot 0 is admitted through the single-sequence prefill (the wire's `T`/`DONE` path) before the other 7 slots are batch-admitted. Its very first token already differs between the DF2-NVFP4 legs and the `--spec 0` legs.
- The same conv prompt gives different first tokens across these legs:
  - DF2 legs: slot 0 matches the solo and bgen4 conv rows (5612 at S128, 760 at S256).
  - `--spec 0` legs: slot 0 matches the batch-admitted conv slots 4 and 7 (1206).

  This is a near-tie at token 0 that resolves differently depending on the engine path. The difference is deterministic, not run-to-run noise: per-leg digests are identical across A and B, and identical across repeated variants.
- On GB10 the fork came at token 125 (internal run). The fix to check is d72817f5 in `cea5baa9`.
- The raw wire lines were checked by hand (`T 5612` vs `T 1206` as the first admitted token), so this is not a harness attribution artifact.

## VRAM, fallbacks, stalls

| leg | VRAM free with everything loaded (MiB) | min free during run (MiB) | drafts accepted / offered |
|---|---:|---:|---|
| S128 DF2-NVFP4 (B default / B df2 / A df2) | 10,124 | 9,921 | 1,760 / 4,260 (41.3%) |
| S128 `--spec 0` / A default | 11,256 | 11,199 | 0 / 0 |
| S256 DF2-NVFP4 | 9,908 | 9,707 | 1,781 / 4,185 (42.6%) |
| S256 `--spec 0` / A default | 11,040 | 10,983 | 0 / 0 |

- The DF2-NVFP4 drafter costs about 1.13 GiB of VRAM at 16 GB: 430.48 MiB of weights, 718.68 MiB total with its head and scratch. About 9.7 GB stays free at S256 c=8.
- The only fallback line in any leg is `basalt verify: warning: fallback: glue off for the layer's experts (types 40 / 40)`, and it appears in every leg on both arms.
- Every leg ran without crashes, `BWAIT` or `BPREEMPT`. Ready time was 2.7–4.1 s.

## Files

- `harness/`: `run-0fc3f1.sh` (container + root-floor/VRAM guard), `leg279.py` (one leg), `gate279.py` (all legs + pairs)
- `tier1_parity/`:
  - `gate279-summary.json`: every pair with the per-row first diff and diff window
  - `gate1_pass.json`: `fast_gate.py` tier 1 exact, FAIL at `stage2_parity`
  - `gate_spec0.json` / `gate_spec8.json`: fast_gate inputs
  - `legs/*.json`: per-leg args, drafter lines and token rows
  - `binaries.sha256`, `pack.sha256`, CAS manifests (per-kernel `ptxas_gate` lists stripped), `gpu_run-gate1b.json`
