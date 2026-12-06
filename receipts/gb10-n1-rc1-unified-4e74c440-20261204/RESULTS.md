# Qwen4 RC1 unified `4e74c440` vs `1a4c7f07` on DGX Spark #1 GB10 (sm_121a): REJECT (Tier-1 c=4 BGEN parity)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

Equal collaborators: **Lasse (Maxrio9 / @lasse_ai)** and **Niklas Lenz (Nipale-ai / @niklaslenz_ai)**.

Internal run, `DGX Spark #1`, 2026-12-04.

## Verdict

**REJECT on the sm121 lane, by the card's Tier-1 rule.** Tier-2 and Tier-3 were not run, as the card requires.

- **Tier-0: PASS.**
- **dec_moe_parity `--a3b`: 90/90 bitwise equal.**
- **c=1 exact parity: PASS everywhere.**
  - RC cold A/A is identical.
  - RC equals `1a4c7f07` on conv/struct/prose/code in spec0, MTP and external NVFP4 DFlash2.
  - Repeated position-zero requests are identical.
  - The 32K int8 QSA fixture passes.
- **c=4 real BGEN: FAILS the card's "match the RC spec-0 IDs" requirement.**
  - Cold A/A is bit-identical, all four slots overlap, and the first-fit histograms are nonzero and identical.
  - The batched IDs still diverge from the RC c=1 spec-0 oracle:
    - **conv at token 29** (41080 → 10551)
    - **prose at token 54** (13437 → 12838)
    - **code at token 54** (413 → 948)
    - struct matches 512/512.
  - The divergence is the same in spec0, MTP and DFlash2, so it is drafter-independent.

**Root cause is localized. The batch variance predates the RC on GB10; it is not an RC regression.**

1. A prompt run alone in slot 0 of the same `--max-running 4` engine matches c=1 exactly. The slot pool and KV layout are therefore not the cause.
2. Dropping `q80p_2048=1` gives the identical divergence. The exp flag is not the cause.
3. The repo's own `tools/batch_identity.py` (normal batching, no `--deterministic-parity`, spec 0, 4 slots) reports `BATCH DIFFERS` for both binaries. Base `1a4c7f07` and RC produce **bit-identical batched outputs**, including prose at token 54 (13437 → 12838). Every "alone" run matches solo.

On sm_121a, rows decoded together in one batched group are not bit-equal to solo decode. The RTX 5090 (sm_120, internal run) and PRO 6000 (internal run) lanes do show c=4 == c=1. The RC's new batched-parity gate therefore cannot pass on GB10 until the sm_121 batched decode path is made batch-invariant, or the gate's oracle is redefined as c=4 spec0, which passes here.

**Breakthrough:** none. No Tier-2/3 speed numbers were taken, so this is not a `>=+5%` result and not a new GB10 champion. The release notes should not announce anything for GB10.

## Tier-0 (native AArch64 build on DGX Spark #1, cores 12–19, CPU-only)

Both binaries were built natively on DGX Spark #1 from `rtxpro6000:/scratch/work/run/source.bundle`, using the card's `setup_command`, `baseline_build_command` and `build_command` verbatim.

There were two environment-only deviations, both recorded in `harness/run_builds.sh`:
- DGX Spark #1 has no system `ninja`, so a private pip `ninja` was put on PATH.
- CMake picked the system CUDA 12.0 `/usr/bin/nvcc`, which rejects `compute_121a`. `CUDACXX=/usr/local/cuda/bin/nvcc` (CUDA 13.0.88) was pinned, which is what earlier DGX Spark #1 builds used.

CPU ctest: 7/7 passed (`build/rc-build-ctest-tail.log`).

Parent-relative `ptxas-diff.py` (`tier0/tier0.json`): **PASS**.

| Check | Result |
|---|---|
| CUDA units and functions | 114/114 units, 4058/4058 functions |
| Records | 0 added, 0 removed, 0 missing units |
| Stack/spill growth | 0 new or increased records |
| Peak static smem | 48128 B (limit 101376 B) |
| int8 QSA opt-in | `mov #0xa610 // 42512` → `cudaFuncSetAttribute` in `qsa_prompt_attn.cu.o`, for both `q4_flash` and `q4_moe` `launch_warp` (`tier0/qsa-prompt-0xa610-excerpt.log`) |
| Architecture | Both binaries are AArch64 ELF (`tier0/file.txt`) |

CAS staging on `gb10-n1:<cas>/` (`tier0/cas.sha256`):

| Artifact | SHA-256 | Path |
|---|---|---|
| RC `basalt` (4e74c440) | `481a9b54e5c0b06df821571249537d6879f5d4437a2417e2234757c5c209082d` | `gb10-n1:<cas>/481a9b54…/basalt` |
| `tier0.json` | `ac088c7206b1173a6c64a8280033aed021c17b1dc1517a1a6ec0a84475d8afad` | `gb10-n1:<cas>/481a9b54…/tier0.json` |
| RC `dec_moe_parity` | `90cc759d42be3ad99f48dbee1d90ef85646582f05e65f8af3cb81d019271924d` | `gb10-n1:<cas>/90cc759d…/dec_moe_parity` |
| Base `basalt` (1a4c7f07) | `7db2b468216bb9279a8de46dd8135465fd10a4e78fb70b73dc11355e6c27b951` | `gb10-n1:<cas>/7db2b468…/basalt` |

## Tier-1 (DGX Spark #1 GB10, every GPU run under `memguard.sh` 2.5 GiB / 4 s / 1.0 GiB via `guard.py`)

**Fixed setup in every arm:**
- Model: `Qwen4-35B-A3B-NVFP4.basalt`.
- Engine flags: `--deterministic-parity --kv int8 --prompt-cache 0 --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --ple-io mapped --exp a3b_down_stream_min=65,df2_busy_slots=8,df2_busy_window=1,q80p_2048=1`.
- Fixed positive residency: `--expert-profile qwen4exp-40x256.prof --expert-cache 10240`.
- Decode: greedy, `temperature=0`, 512 tokens per prompt, `--max-context 8192`.
- Fixtures: conv/struct/prose come from the repo's `data/bench`. `code` (45 tokens) and `long32k` (32000 tokens of serve/qwen4exp C++ source) were tokenized with the pack tokenizer under the same chat template (`fixtures/`).
- `--answer-room` was omitted because it is a Python `serve.server` flag the engine rejects. The engine-direct protocol has no answer reservation.

**Residency and IO:**
- Experts live 100% in VRAM (16.9 GiB, 0 RAM/SSD).
- GB10 mapped PLE is active: `160003584 Q8_0 rows, 20.27 GiB shared by CPU and GPU`.
- No memguard kills. Minimum MemAvailable was 53.2 GiB (Tier-1) and 37.4 GiB (diagnostics). Swap did not grow beyond the 4 GiB in use before the run.

### dec_moe_parity `--a3b`
90/90 checks bitwise equal, `dec_moe_parity: all bitwise equal` (`tier1/dec_moe_parity_a3b.log`).

### c=1 (`tier1/c1_report.json`)
Each arm runs one engine with the sequence conv, struct, prose, code, then conv and code again. The repeats are position-zero requests on the same slot.

| Arm | vs RC spec0 oracle (4×512) | pos-0 repeats | Drafts accepted / offered |
|---|---|---|---|
| RC spec0 cold A1 vs A2 | **identical** | identical | — |
| base spec0 | **2048/2048** | identical | — |
| base / RC `--spec 8 --drafter mtp` | **2048/2048** each | identical | 1799 / 8925 (both) |
| base / RC `--spec 8 --dflash2 RadixArk--Qwen4-35B-A3B-Dflash2` | **2048/2048** each | identical | 2190 / 6230 (both) |
| base / RC `--drafter dflash2`, `--drafter dflash2-nvfp4` | N/A: `pack has no dflash2 section` | — | — |

The pinned drafter `RadixArk--Qwen4-35B-A3B-Dflash2` has `model.safetensors` sha256 `50dd263e…dc9d` and `config.json` sha256 `62812584…801f`.

### 32K int8 QSA fixture (`tier1/long_report.json`)
32000 prompt tokens, 256 generated, `--max-context 33024`.
- RC spec0 = base spec0 = RC DFlash2 = RC MTP: **256/256** each.
- Drafts observed: DFlash2 158/693, MTP 139/826.
- Prompt time: RC 7642 ms and base 7689 ms (about 4.2K tok/s); the 32K prompt-time difference is within noise.

### c=4 real BGEN (`tier1/c4_report.json`)
RC only, as the card specifies: `1a4c7f07` forces a solo engine under `--deterministic-parity`. Setup: `--max-running 4`. Slots 0–3 get conv/struct/prose/code, submitted in order with `more=1` on the first three commands, 512 tokens each, two cold runs per mode.

| Mode | Cold A/A IDs | Overlap | First-fit histogram (A1 = A2) | vs RC c=1 spec0 |
|---|---|---|---|---|
| spec0 | identical | yes | `1 groups x512` | **FAIL**: conv@29, prose@54, code@54; struct 512/512 |
| `--drafter mtp` | identical | yes | `1 groups x314` | **FAIL** (same positions and tokens) |
| `--dflash2 <dir>` | identical | yes | `1 groups x237` | **FAIL** (same positions and tokens) |

All three modes produce the same batched IDs, so c=4 spec8 equals c=4 spec0, 2048/2048 per mode. The failure is against the c=1 solo oracle, which is the criterion the sm120 lanes used.

### Divergence localization (`diag/`)

| Probe | Result |
|---|---|
| `--max-running 4` engine, each prompt alone in slot 0 | **== c=1 oracle**, 2048/2048 |
| Without `q80p_2048=1`: c=1 vs c=1 with it | identical |
| Without `q80p_2048=1`: c=4 vs c=1 | same divergence (conv@29, prose@54, code@54) |
| `tools/batch_identity.py --slots 4 --tokens 512` (no deterministic mode), base | `BATCH DIFFERS`: conv@17, prose@54 (13437 → 12838); all alone runs IDENTICAL |
| Same, RC | `BATCH DIFFERS`, **bit-identical to base's together output** |

`batch_identity.py` puts conv in both slot 0 and slot 3, so its batch composition differs from the Tier-1 c=4 run. That explains conv diverging at token 17 instead of 29. Its slot-3 position-0 mismatch looks like a T-line attribution artifact of the tool under `BADM 2`. The key result is that base and RC give bit-identical batched output.

## Tier-2 / Tier-3
**Not run.** The card says to stop after a Tier-1 parity failure. The ABBA driver is staged in `harness/abba.sh` and `harness/arm.sh`: base/RC/RC/base at 8K c=1,4,8, then 32K and 131072, under the production `--ple-io mapped`, `df2_busy_slots=8,df2_busy_window=1` and `df2_max_t=40` (the A/A-qualified GB10 width). It can be rerun once the GB10 batched path or the gate is settled.

## Suggested follow-up
1. Find the sm_121-only batched decode kernel path whose reduction order depends on the group's row count, then make it row-invariant. Candidates are the GB10 mapped-PLE batched gather, the QSA int8 decode at T>1, and the A3B MoE at batched T. `dec_moe_parity --a3b` passes at T=1..16, which points away from the MoE tail.
2. Alternatively, decide whether the GB10 batched gate should compare against c=4 spec0, which passes here, rather than c=1.

## Layout
- `tier0/`: tier0.json, gzipped ptxas logs, the QSA disassembly excerpt, `file` output and CAS digests.
- `tier1/`: per-arm cmd.json and stderr, plus the c1/c4/long reports, the dec_moe log and guard telemetry.
- `diag/`: c4 localization and `batch_identity` for both binaries.
- `harness/`: tier1.py, c4diag.py, the build wrapper, and the staged ABBA scripts.
- `fixtures/`: the exact token IDs used.
- `build/`: build and ctest tails.
