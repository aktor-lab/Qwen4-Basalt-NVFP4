# Internal run: GB10 sm_121a cross-arch gate, RC2 + automatic `dflash2-nvfp4` default (`d3ddafb4`) vs RC2 `6278d542`: REJECT at Tier-1 exact parity

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- Host: DGX Spark #6 (NVIDIA GB10 DGX Spark, 121 GiB unified memory, `sm_121a`), one site. Internal run.
- Candidate B: `private lab engine @ d3ddafb4` (`opt/qwen4-rc2-auto-df2-default`). It is the RTX 5090 internal run KEEP, auto-promoted from internal run.
- Parent A: RC2 `6278d542`.
- Pack: bundled-DF2 `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e`, sha256 `40f7b2c0…dee9`, 46,176,601,478 B. The sha256 was verified on DGX Spark #6, see `pack.sha256`.
- Kernels: zero edits. The change is host-only: `cli/drafter_default.hpp`, `qfn_run.cpp` and the help text.

## Verdict: REJECT (Tier-1 exact). Cause: an inexactness that RC2 already has, not the d3ddafb4 code

On GB10, d3ddafb4 does exactly what it promises. With no flags, it runs the pack's dflash2 section on the NVFP4 engine. Its output is bit-identical to an explicit `--drafter dflash2-nvfp4`, both on its own build and on parent A.

The problem is that **the NVFP4 DFlash 2 engine is not token-exact against `--spec 0` on sm_121a**. That is already true in RC2 `6278d542`. The previous default, the pack's BF16 block drafter, is exact. On GB10 this change therefore moves the one-card server default from an exact path to an inexact one. The card requires default == `--drafter dflash2-nvfp4` == `--spec 0`, so it fails. Following the card, no ABBA ran and no speed numbers were taken.

## Binaries

| arm | commit | `basalt` sha256 | built |
|---|---|---|---|
| A | RC2 `6278d542` | `717907b3b6c5…0f54` | DGX Spark #4 (internal run staging). Copied to DGX Spark #6 `<cas>`. |
| B | `d3ddafb4` | `85880b1a48c4…9689` | DGX Spark #6, `tools/basalt_build.sh` configure+build, then `compile_stage.py stage` by hand (see Tier-0) |

Toolchain: both arms use nvcc 13.0.88 (`/usr/local/cuda`), GNU 13.3.0, cmake 3.28.3, Makefiles, no ccache, `-DBASALT_MODELS=qwen4exp` and `CMAKE_CUDA_ARCHITECTURES=121a-real`. A's CAS manifest predates toolchain recording, so `gpu_run` reported the toolchain check as `unknown`. B's manifest records 13.0.88 / GNU 13.3.0 / sm_121.

B was first started on the DGX Spark #1 hub (Grace cores 12-19). It collided with DGX Spark #1's internal run Tier-3 ABBA quiet-host guard, so the coordinator stopped it. B was then rebuilt on DGX Spark #6, which is this item's own lease host, before any GPU job started there. Nothing was built on CPU host.

## Tier-0 (ptxas, `sm_121a`): delta PASS, 0 new spills or stack

| | kernels | max regs | max static smem | spill st | spill ld | stack | violations |
|---|---:|---:|---:|---:|---:|---:|---:|
| A `6278d542` | 8,201 | 255 | 48,128 B | 37,036 B | 83,128 B | 20,472 B | 762 |
| B `d3ddafb4` | 8,201 | 255 | 48,128 B | 37,036 B | 83,128 B | 20,472 B | 762 |

After anonymous-namespace hashes are normalized, B has 0 new and 0 removed violation records (`tier0_delta_d3ddafb4_vs_6278d542_sm121.json`). The absolute gate fails on both arms because of the 762 violations RC2 already has; the 5090 saw 769 on sm_120a. That is why `basalt_build.sh` stopped before staging, and why staging was run by hand with the same ptxas log. The `cpu_tests_passed: true` field in `stage_d3ddafb4.json` is the stager's default. CPU ctest was **not** run on DGX Spark #6. The 5090 run passed `qwen4exp_drafter_default_test`.

## Tier-1 exact parity (`harness/parity253.py`, gpu_run `parity2`, 272 s)

Each leg is one fresh `basalt --serve` (stdin wire) under memguard.sh 2.5 GiB / 4 s / 1.0 GiB. Flags: `--deterministic-parity --kv int8 --prompt-cache 0 --ple-io mapped --max-running 8 --max-context 8848 --expert-cache 10240 --expert-profile qwen4exp-40x256.prof --adapt-swaps 0 --peer-adapt-swaps 0 --suffix-draft 0 --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8`. `--answer-room` is a serve.server option and does not exist on the raw wire. Every row is greedy (`temperature=0`).

Each leg has 19 rows and 4,864 tokens:
- 7 solo rows: conv, struct, prose and code at 512 tokens, plus the 8K code, prose and structured fixtures at 256 tokens.
- One 4-slot BGEN round at 256 tokens.
- One 8-slot BGEN round at 128 tokens (4 short prompts, 3 at 8K, conv again).

| pair | equal rows | equal tokens | result |
|---|---:|---:|---|
| **B default** vs B `--drafter dflash2-nvfp4` | **19/19** | 4,864/4,864 | bit-exact |
| **B default** vs B `--spec 0` | **18/19** | 4,736/4,864 | **FAIL**: `bgen8` slot 0 (conv) |

Every B-default engine log shows `drafter: the pack's dflash2 section on the NVFP4 engine (default; --drafter or --spec 0 overrides)`.

`fast_gate.py --track basalt --arch sm_121 --tier 1 --quality-mode exact --parity-first` (`out/fast_gate_tier1.json`): **FAIL** at `stage2_parity`. `spec_8` matched all 4,864 tokens. `spec_0` first diverges at flat index 3,965, where the reference has 303 and the candidate has 321.

### Raw diff (`bgen8:0:conv`, 128 tokens, first diff at token 125)

```
B default / B --drafter dflash2-nvfp4 / A --drafter dflash2-nvfp4 : ... 310 2426 795 16155 | 321 49835 303
B --spec 0 / A --spec 0 / A default (BF16 block drafter)           : ... 310 2426 795 16155 | 303 264 8097
```

The fork comes 125 tokens into the c=8 round, in one slot only. That points to a near-tie that resolves differently between the NVFP4 DF2 verify window (8 slots, batched) and the plain single-token decode. Only one of the 19 rows is affected.

### Attribution, run after the FAIL (gpu_run `attrib`, 3 parent legs; `out/parity/attribution_summary.json`)

| pair | equal rows | tokens |
|---|---:|---:|
| A `--drafter dflash2-nvfp4` vs A `--spec 0` | 18/19 | 4,736/4,864, the **same row and token** as B |
| A default (BF16 block drafter) vs A `--spec 0` | **19/19** | 4,864/4,864 |
| B `--spec 0` vs A `--spec 0` | 19/19 | 4,864/4,864 |
| B `--drafter dflash2-nvfp4` vs A `--drafter dflash2-nvfp4` | 19/19 | 4,864/4,864 |
| B default vs A default | 18/19 | 4,736/4,864 (default changed from exact to inexact) |

Leg digests: the NVFP4-DF2 legs (A df2nvfp4, B df2nvfp4, B default) all hash to `4ac1bc3306b1644c`. The exact legs (A spec0, B spec0, A default) all hash to `0a19d5ef876486a5`.

### Confound check: stock engine knobs (gpu_run `noexp`; `out/parity_noexp/`)

The GB10 `--exp q80p_2048=1` knob only applies on the NVFP4 DF2 path; the BF16 legs log it as ignored. Internal run on the 5090 ran without `--exp`. The three B legs were therefore repeated with **no `--exp`**:

- default == `--drafter dflash2-nvfp4`: 19/19.
- default vs `--spec 0`: 18/19, with the same row, token and digests.

The divergence comes from the NVFP4 DF2 engine on sm_121a, not from the harness knobs.

## Not run

- The `gpu_run --profile iterate` A→B→A ABBA at c=1/4/8 on the bundled pack did not run. The card says to stop on a Tier-1 FAIL. There are no GB10 speed numbers for this change.

## Follow-up (enqueued)

Make the NVFP4 DFlash 2 engine (`decode/dflash2_nvfp4`, graphed verify window) greedy-exact against `--spec 0` on sm_121a at c=8. The reproducer is `bgen8` slot 0 conv on pack 85d2c860, token 125, and it already fails on RC2 `6278d542`. Then re-gate d3ddafb4, or its successor, on GB10. The same 8-slot BGEN row should be added to the sm_120a parity set: The earlier run's parity covered only solo rows and a 4-slot round, so it may not have reached this case.

## Files

- `out/parity/<leg>/{cmd.json,rows.json,engine.log,wire.log}`, `out/parity/parity_summary.json`, `out/parity/attribution_summary.json`, `out/parity/gate_spec{0,8}.json`
- `out/parity_noexp/…`, `out/fast_gate_tier1.json`, `out/binaries.sha256`, `out/sysstate/host_env_parity.txt`
- `tier0_delta_d3ddafb4_vs_6278d542_sm121.json`, `ptxas_gate_d3ddafb4_sm121.json`, `stage_d3ddafb4.json`, `pack.sha256`
- `harness/`: `common253.py`, `parity253.py`, `attrib253.py`, `noexp253.py`, `run_arm253.py` (ABBA arm, not run), `main253.sh`, `job_*.sh`, `build_gb10-n2.sh`

Nothing public: no PR and no post.
