# Internal run: sm_120a cross-arch gate of the c=8 DF2-NVFP4 exactness fix + auto-DF2 default (`cea5baa9`) vs RC2 `6278d542` (RTX PRO 4500 32 GB)

Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).

**Verdict: REJECT (do not promote).** Exactness passes completely on sm_120a. The gate rejects on throughput: the
default DF2 path loses **-7.68 % on conv c=1** (A1->A2 drift 0.52 %). The cause is draft acceptance, not kernel time.
`dl` falls from 2.85 to 2.68 at an identical verify step of 8.86 -> 8.87 ms, because the fixed engine now produces a
different, exact greedy continuation of that prompt. A kernel-only `--spec 0` ABBA is flat on prose, conv and
structured at c=1 (within ±0.8 %).

- Host RTX PRO 4500 box (RTX PRO 4500 Blackwell, 82 SMs, `sm_120a`, driver 620.73.04, kernel 7.3.6-5-rtxpro4500), lease epoch 26.
- Candidate: `private lab engine` `neon/gb10-df2-nvfp4-c8-exact-6278d542` @ `cea5baa9` (fix `d72817f5` + auto-DF2 default
  `801d80df`/`cea5baa9`). Parent: RC2 `6278d542`. Zero source/kernel edits.
- Pack `Qwen4-35B-A3B-NVFP4.basalt` (sha256 `3e69f13e…`), external DFlash 2 drafter dir `qwen4-basalt/dflash2`.
- Queue card: `queue/basalt-sm120/012-df2-nvfp4-c8-greedy-exactness-sm121-sm120-cross.json` (promoted from internal run).

## Build and Tier 0

Both commits were built on RTX PRO 4500 box CCD1 (`taskset 6-11,18-23`, `-j 6`) through `tools/basalt_build.sh` with an
identical toolchain: overlay CUDA 13.4.92 `nvcc-gcc15`, g++ 15.3.0, `BASALT_CUDA_CC=120`, `BUILD_TESTING=ON`
(`harness/build-88251c.sh`). The binaries were staged into the CAS at `~/.cache/qwen4-cas`:

| arm | commit | CAS sha256 |
|---|---|---|
| A | `6278d542` | `5ff94f81129f430f66fc1c5dcabb586f1bf0ceb068ec767ceeec31ecc8c74221` |
| B | `cea5baa9` | `0435ce70233d27f1fddff14bd24bfc3fa686075db25fc853e01bafeea0652134` |

`fast_gate.py` toolchain_check: `match` (no diffs).

- The absolute `compile_stage.py check-ptxas` gate (no `--allow-zero-kernels`) fails identically on both arms. Each
  arm has 8,201 kernels checked and the same RC2-wide totals: 35,536 B spill stores and 79,636 B spill loads, all
  pre-existing in RC2. This matches internal run.
- Kernel-by-kernel delta (`harness/ptxas_diff-7237d7.py`, `ptxas_kernel_diff.json`) **PASS**: 4,052 records per arm,
  0 changed records and 0 new or increased spill/stack. Max SMEM is 48,128 B. There are 4 added and 4 removed kernels,
  and they are the same `ple_win_conv{,_seg}_kernel` instantiations with the new `advance_history` bool parameter.

## Unit tests and batch check

- ctest on the candidate: 4/4 pass. `dense_tc_parity` PASS. `mid_chain_parity 20: bitwise`; in `cea5baa9` the
  `bo2` comparison is no longer guarded by `sms >= 160`, so it is enforced on 82 SMs. `ple_win_parity`: PLE WINDOW
  PARITY OK (bitwise). `qwen4exp_drafter_default_test`: all passed.
- ctest on the parent: 3/3 pass. The parent's `mid_chain_parity` still skips `bo2` below 160 SMs.
- `basalt --diag-batch-check --max-running 8 --tokens-file fixtures/struct.ids` (98-token prompt):

| leg | result |
|---|---|
| B no `--exp` | **480 windows compared, 0 differ: PASSED** |
| B `--exp a3b_down_stream_min=65,df2_max_t=8` | **480 / 0 differ: PASSED** |
| A no `--exp` | 480 / **480 differ: FAILED** (reproduces the RC2 bug on sm_120a) |

## Tier 1 exact parity (19 rows / 4,864 tokens, incl. the 8-slot bgen8 round)

The row set is internal runs's. There are 7 solo rows: conv, struct, prose and code at 512 tokens, plus 8192-code,
8192-prose and 8192-structured at 256 tokens. Then come a bgen4 round (conv, struct, prose, code; 256 tokens) and a
bgen8 round (conv, struct, prose, code, 8192-code, 8192-prose, 8192-structured, conv; 128 tokens). All 8 bgen8 slots
were admitted before the first finished.

Every leg is one fresh `basalt --serve` with `--deterministic-parity --max-running 8 --kv int8 --prompt-cache 0`.
`--exp a3b_down_stream_min=65,df2_max_t=8` is held in every `-exp` leg (`harness/parity-c6d382.py`).

| leg (B = cea5baa9) | flags | vs `B --spec 0 --exp` |
|---|---|---|
| B-default-exp | no drafter/spec flag, `--exp` | **19/19 rows, 4,864/4,864** |
| B-default-noexp | no flags at all | **19/19, 4,864/4,864** |
| B-df2-exp | `--dflash2 DIR` (default width), `--exp` | **19/19, 4,864/4,864** |
| B-df2s8-exp | `--spec 8 --dflash2 DIR`, `--exp` | **19/19, 4,864/4,864** |
| B-df2-noexp | `--dflash2 DIR` | **19/19, 4,864/4,864** |
| B-spec0-noexp | `--spec 0` | **19/19, 4,864/4,864** |

All seven B legs hash to `734e7599d6f149c527ab2424d5c44d8a8a4cf169dbdd93f4497fb0a115b68818`.

Informational parent (A) results:
- A `--dflash2` vs A `--spec 0`: **17/19** rows. The diverging rows are bgen4 slot 2 (prose) and bgen8 slot 0 (conv),
  which is the RC2 c>1 DF2 inexactness the fix targets.
- A `--spec 0` vs B `--spec 0`: 4/19. The fix changes the target's FP32 reduction order on 82 SMs: Q8_0
  `ssm_out`/`attn_output` go from `KS=1` to `KS=2`, matching `mid_chain`.

`fast_gate.py --tier 1 --quality-mode exact --parity-first`: **PASS** for `cea5baa9-B-df2-exp` and for
`cea5baa9-B-default-exp` (spec_0 4,864 and spec_8 4,864 matched tokens).

**Auto-default caveat:** the auto-DF2 rule fires only when the pack bundles a `dflash2` section. The RTX PRO 4500 box pack
`3e69f13e` has none, and the bundled pack `85d2c8607e` (45 GB) cannot be staged here: `/home` has 7.5 GB free and the
shared disk 0.4 GB. So the no-flag legs above run the pack's plain default, and the NVFP4 DF2 engine that the auto
default selects is exercised through `--dflash2 DIR`. The selection rule itself is covered by
`qwen4exp_drafter_default_test`. A true bundled-pack auto-default leg on sm_120a still needs a host that has
`85d2c8607e` (internal run ran it on RTX 5090 box's RTX 5090).

## Cold ABBA, `gpu_run.py --profile iterate` (A1 -> B1 -> B2 -> A2)

Each arm runs one fresh server: `--dflash2 DIR` (the DF2 default engine), `--exp a3b_down_stream_min=65,df2_max_t=8`,
`--kv int8 --prompt-cache 0 --answer-room 0 --max-running 8`. The bench is `bench/speed_receipt.py --profile iterate
--calibrate-prompts` (8K prompts, 2 reps, 200 tokens), with one call per workload x concurrency. Values are the median
stream decode tok/s; A and B are each the mean of their two arms.

### DF2 default path

| workload | c | A (A1/A2) | B (B1/B2) | delta | A drift | dl A->B | verify ms A->B |
|---|---|---|---|---|---|---|---|
| prose | 1 | 285.89 (283.12/288.66) | 300.39 (299.76/301.03) | **+5.07%** | 1.96% | 2.55->2.63 | 9.03->8.89 |
| prose | 4 | 134.91 (126.29/143.52) | 138.77 (141.59/135.95) | +2.86% | 13.64% | 1.74->1.71 | 22.29->22.22 |
| prose | 8 | 85.54 (86.96/84.13) | 90.31 (89.86/90.76) | +5.57% | 3.25% | 1.01->1.01 | 25.88->25.39 |
| code | 1 | 287.30 (286.00/288.60) | 281.97 (285.61/278.32) | -1.86% | 0.91% | 2.41->2.47 | 8.49->8.88 |
| code | 4 | 122.31 (113.07/131.56) | 125.06 (116.34/133.79) | +2.25% | 16.35% | 1.61->1.65 | 22.01->22.26 |
| code | 8 | 89.07 (87.19/90.96) | 89.80 (88.31/91.29) | +0.81% | 4.32% | 1.01->1.00 | 25.52->25.38 |
| conv | 1 | 340.78 (341.66/339.90) | 314.60 (311.45/317.74) | **-7.68%** | 0.52% | **2.85->2.68** | 8.86->8.87 |
| conv | 4 | 133.53 (147.08/119.97) | 131.75 (124.05/139.46) | -1.33% | 18.43% | 1.71->1.73 | 22.49->22.60 |
| conv | 8 | 90.79 (90.71/90.88) | 88.19 (88.31/88.06) | -2.87% | 0.19% | 1.00->1.00 | 25.27->25.60 |
| structured | 1 | 286.92 (287.25/286.59) | 271.02 (280.73/261.32) | -5.54% | 0.23% | 2.51->2.48 | 8.87->9.36 |
| structured | 4 | 129.83 (138.41/121.25) | 135.00 (135.71/134.30) | +3.99% | 12.40% | 1.70->1.70 | 22.65->22.75 |
| structured | 8 | 85.11 (84.53/85.68) | 84.56 (84.69/84.43) | -0.64% | 1.36% | 1.00->1.00 | 25.97->26.03 |

`fast_gate.py --tier 2` FAIL (stage1_perf). The 4-workload c=1 mean is 292.0 for B vs 300.2 for A (-2.74 %). The c=8
aggregate is 219.7 vs 240.7 (-8.7 %), but c=8 aggregates are bimodal in both arms (A conv c=8 agg 463 vs 201) and
cannot decide anything, as in internal runs.

### Kernel-only control: `--spec 0` (same order, same flags, no drafter)

| workload | c=1 A -> B | c=4 A -> B | c=8 A -> B |
|---|---|---|---|
| prose | 206.41 -> 206.37 (-0.02%) | 110.72 -> 104.30 (-5.80%; B1 96.95, B2 111.64) | 86.90 -> 87.64 (+0.85%) |
| code | 205.50 -> 203.18 (-1.13%; B1 200.95, B2 205.41) | 101.32 -> 103.27 (+1.92%) | 90.28 -> 90.06 (-0.23%) |
| conv | 205.31 -> 205.66 (+0.17%) | 113.77 -> 112.12 (-1.45%) | 87.25 -> 88.24 (+1.14%) |
| structured | 204.40 -> 205.93 (+0.75%) | 107.86 -> 105.91 (-1.80%) | 84.64 -> 86.39 (+2.06%) |

Per-token step time at c=1 is unchanged: 4.88-4.96 ms in both arms. The two `--spec 0` flags come from single noisy
B1 reps; the other rep of each matches A.

## Reading

- **Exactness: PASS on sm_120a.** Every requirement in the queue card that this host can run passes: 19/19 rows
  (bgen8 included) with and without `--exp`, `mid_chain_parity` bitwise including `bo2` on 82 SMs, and
  `--diag-batch-check --max-running 8` 480/480. The parent fails both of the last two checks.
- **Throughput: REJECT under the per-workload rule** (a default-path regression in prose or conv rejects even when
  another workload improves). Conv c=1 is -7.68 % against 0.52 % drift; prose c=1 is +5.07 %.
- **The cause is acceptance, not kernels.** The conv c=1 verify step is unchanged (8.86 -> 8.87 ms) and `dl` drops
  2.85 -> 2.68. The `--spec 0` control is flat. Aligning `dense_tc` to `KS=2` changes the target's greedy text on this
  82-SM card (A spec0 != B spec0 on 15/19 rows), so each 8K prompt gets a different continuation that is easier or
  harder to draft. The same effect appears in internal run on GB10 (structured c=1 -2.97 %, `dl` -5.45 %).
- Code and structured c=1 verify ms rise +4.6 % and +5.5 %, but most of that comes from one B rep (structured B2
  9.66 ms vs B1 9.05). The `--spec 0` control shows no matching step-time increase.
- **Next step:** with 2 reps of one 8K prompt per workload, acceptance shifts from content cannot be told apart from
  real losses. Before re-deciding, run a `--profile qualify` multi-prompt ABBA (more prompts per workload, 400
  tokens) on the default DF2 path, and run one true bundled-pack auto-default leg on a host with `85d2c8607e`.

## Files

`parity/` (per-leg `cmd.json`, `rows.json`, `engine.log`, `wire.log`; `parity_summary.json`; gate inputs),
`fast_gate_tier1_*.json`, `fast_gate_tier2.json`, `diag/` (`diag_noprompt/` holds the first attempt, which had no
prompt and hit "needs a longer prompt"), `ctest-*.log`, `ptxas_kernel_diff.json`, `ptxas_gate-*.json.gz`,
`abba/` and `abba_s0/` (per-arm `arm_stats.json`, `receipt_*.json`, `bench_*.log`, `engine.log.gz`),
`abba_summary.json`, `abba_s0_summary.json`, `perf_for_gate*.json`, `job_*.log`, `harness/`, and `fixtures/` (the
Internal run fixture set; conv/prose/struct are md5-identical to `data/bench`).
