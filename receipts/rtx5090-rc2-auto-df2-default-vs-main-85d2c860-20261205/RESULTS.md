# RTX 5090 32 GB (`sm_120a`): RC2 + automatic `dflash2-nvfp4` default (`d3ddafb4`) vs upstream `main` `9de6226b27` on community-1, bundled-DFlash2 pack `85d2c860` (internal run)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: PASS (complete).** With no flags, the new build now runs the bundled pack's DFlash2 section on the graphed NVFP4 engine. On the official `community-1` preset it is **+10.9%** faster overall than upstream `main`: **877.4 vs 791.3 tok/s** in a cold matched ABBA. The per-fixture deltas are struct **1,190.9 vs 1,035.4 (+15.0%)**, conv 531.2 vs 502.1 (+5.8%) and prose 454.2 vs 407.6 (+11.4%). The earlier run's RC2 shipped at 356.5 tok/s on the same preset because it drafted nothing.
- **The change (no kernel edits):** `private lab engine` (now `private lab engine`, private), branch `opt/qwen4-rc2-auto-df2-default`, commits `ce56ca55` and `d3ddafb4` on top of RC2 `6278d542`. The change applies to a one-card `basalt serve` whose pack carries a `dflash2` section for a 2048-wide target. If no `--drafter` and no `--dflash2 DIR` is given, and `--spec` is not 0 or 1, the build now selects `dflash2-nvfp4`. Explicit `--drafter`, `--dflash2` and `--spec 0/1` behave exactly as before, and so do `basalt generate`, peer and split starts. The rule lives in the host-only `src/models/qwen4exp/cli/drafter_default.hpp`. It is covered by the CPU test `qwen4exp_drafter_default_test` (10 checks; `ctest` 2/2 passed together with `qwen4exp_kv_batch_test`). Zero `.cu`, `.cuh` or PTX edits.
- **Parity: PASS (`fast_gate.py --tier 1 --parity-first --quality-mode exact`).** The default-flag output is bit-exact against the same build with an explicit `--drafter dflash2-nvfp4` and with `--spec 0`. Both comparisons give **11/11 rows and 3,840/3,840 tokens**. The engine log of every default leg shows `drafter: the pack's dflash2 section on the NVFP4 engine (default; ...)`.
- **Tier-0 ptxas gate: FAIL, inherited and not caused by this change.** This build is the first sm_120a build of the RC2 line configured with `-Xptxas=-v`. Its gate checked 8,201 kernels and found **769 stack-frame/spill violations**, and `tier0_passed` is false. RC2 `a47d58bb`'s recorded PASS was vacuous: `kernels_checked: 0`, because that build dir was configured without `-Xptxas=-v`. Main `9de6226b27` (`a083c6d9`) also fails with 769 violations. 677 of ours match main's after normalizing anonymous-namespace hashes. The remaining 92 are in RC2's own `dec_moe` kernels (`native_down_multi`, `native_down_sub8`, …), which this change does not touch. That is a separate kernel item, so this receipt does not fix it.
- **Stock settings, nothing changed:** power limit **450 W** (enforced 450 W, driver default 600 W, max 600 W). Application clocks "Not Active". Max clocks SM 3,105 MHz and memory 14,001 MHz. Under load, the busy SM clock median was 2,737–2,797 MHz (max 2,902) and busy power averaged 405–417 W (max 466 W). Driver 610.43.02, PCIe 5.0 x16, AMD Ryzen 9 9950X.

## Binaries

| arm | commit | `basalt` sha256 | `basalt-bench` sha256 | built |
|---|---|---|---|---|
| A, new default | private lab engine `d3ddafb4` (parent RC2 `6278d542`) | `9bb44325…1351` (CAS `rtxpro6000:/scratch/cas/9bb44325…`) | `77c793c4…b772` | RTX PRO 6000 box, `basalt_build.sh` configure + `compile_stage.py stage`, `-DBASALT_MODELS=qwen4exp`, sm_120a |
| B, upstream main | `9de6226b27` | `a083c6d9…5bda` (internal run CAS) | `0fde128a…cc0c` | Internal run |

`ce56ca55` built first (`921dd5c7…`). `d3ddafb4` only adds an `#include <initializer_list>` to the CPU test, and its `basalt` differs from `ce56ca55`'s only in the embedded commit string (30 bytes). `basalt_build.sh` linked successfully but did not find the binary, because the repo writes it to `<src>/bin` rather than the build dir. The script's own staging step (`compile_stage.py stage` with the same ptxas log) was therefore run by hand. Nothing was built on CPU host.

## Environment (same for both arms, as in internal run)

Both RTX PRO 6000 box binaries need `GLIBC_2.43`, and RTX 5090 box's Debian 13 has 2.41. Every leg therefore runs in the same rootless `ubuntu:26.04` container. The GPU is passed through CDI, the host's CUDA 13 libraries are mounted read-only, and networking is `--network host`. Packs and fixtures are mounted read-only from the earlier run's work dir. The new arm's `data/` (expert profiles) comes from its own source tree and is byte-identical to RC2's. The bundled pack was read into page cache before the first leg.

## Step 1: exact greedy parity (`harness/parity-507a4a.py`)

Each leg is one fresh `basalt --serve` (stdin wire) running `--kv int8 --max-context 8704 --prompt-cache 0 --max-running 4` with `temperature=0`. Every leg has 7 solo rows: conv, struct, prose and code at 512 tokens, plus the 8K-deep code, prose and structured fixtures at 256 tokens. A 4-slot BGEN round of 256 tokens follows. That is 11 rows and 3,840 tokens per leg.

| pair | equal rows | tokens | result |
|---|---:|---:|---|
| **new default** vs new `--drafter dflash2-nvfp4` | **11/11** | 3,840 | **bit-exact** |
| **new default** vs new `--spec 0` | **11/11** | 3,840 | **bit-exact** |

`fast_gate.py` result: `out/fast_gate-88001f.json`, status PASS, `spec_0` and `spec_8` each 3,840 matched tokens. GPU job `parity` (gpu_run) COMPLETED in 62 s.

## Step 2: official `community-1` preset, cold matched ABBA, bundled pack `85d2c860`

The command for each leg is `basalt-bench --community --model PACK --submitter …`. The preset fixes the engine args to `--gpu 0 --max-context 66661 --kv int8`, with no drafter flags, and each binary drives its own sibling `basalt`. Every decode set and every prefill ran in a fresh engine process. Order: A1 → B1 → B2 → A2. GPU job `community1-abba` (`--profile qualify`) COMPLETED in 253 s.

| leg | engine | overall tok/s | conv | struct | prose | accept conv/struct/prose % | dl conv/struct/prose | pp16K | pp64K |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| A1 | new default `d3ddafb4` | 878.5 | 544.9 | 1,194.2 | 443.7 | 38.1 / 91.6 / 28.5 | 5.0 / 6.9 / 4.2 | 17,912 | 18,515 |
| B1 | main `9de6226b27` | 789.7 | 531.0 | 1,043.4 | 399.4 | 75.4 / 96.7 / 62.5 | 2.3 / 6.6 / 1.4 | 17,335 | 18,226 |
| B2 | main `9de6226b27` | 792.8 | 473.2 | 1,027.3 | 415.7 | 72.1 / 95.0 / 65.5 | 1.9 / 6.6 / 1.5 | 16,964 | 18,261 |
| A2 | new default `d3ddafb4` | 876.2 | 517.4 | 1,187.5 | 464.6 | 37.1 / 91.8 / 30.6 | 4.6 / 6.9 / 4.3 | 17,665 | 18,541 |
| **A mean** | new default | **877.4** | 531.2 | **1,190.9** | 454.2 | 37.6 / 91.7 / 29.6 | 4.8 / 6.9 / 4.3 | 17,789 | 18,528 |
| **B mean** | main | **791.3** | 502.1 | **1,035.4** | 407.6 | 73.8 / 95.9 / 64.0 | 2.1 / 6.6 / 1.5 | 17,150 | 18,244 |
| **Δ new vs main** | | **+10.9%** | +5.8% | **+15.0%** | +11.4% | | | +3.7% | +1.6% |
| Internal run RC2 as shipped | `6278d542` | 356.5 | 359.5 | 355.8 | 358.8 | no drafting | – | 17,219 | 18,518 |

- **Spread:** A1 and A2 differ by 0.3% overall, and B1 and B2 by 0.4%. Main reproduces the earlier run's 789.9 to within 0.2%.
- **Sanity checks against internal run:** struct at 1,190.9 matches #234's decode-only Y2/Y3 (1,197.5, forced `--drafter dflash2-nvfp4`) to within 0.6%. Overall is 877.4 here against 901.5 in that harness. The difference is mostly conv and prose, which the preset samples at T=0.6 with a clock seed. Those fixtures also run cold in the community preset, while #234's X/Y harness kept the engine warm across fixtures, so the two absolute values are not interchangeable.
- **Acceptance vs draft length:** the graphed NVFP4 DF2 drafts much deeper on conv and prose (dl about 4.8 / 4.3 vs 2.1 / 1.5). It accepts a lower share of those drafts but still gets more tokens per window. Struct shows the same pattern as in #234: equal depth (6.9 vs 6.6) and a cheaper verify window.
- Prefill is equal within noise. The +3.7% at 16K is a single cold read per leg.

## Files

- `out/summary-9b83e4.json`: every leg, the A and B means and the deltas, and power and clock statistics (from `nvsmi.csv`, 500 ms samples, busy = samples above 150 W).
- `out/<leg>/community/runs/qwen4-35b-a3b/*.json`: raw community-1 rows. `out/<leg>/stdout.txt`: bench tables. `out/<leg>/logs/`: engine logs.
- `out/parity/<leg>/{rows.json,cmd.json,engine.log,wire.log}`, `out/parity/parity_summary.json`, `out/parity/gate_spec{0,8}.json`, `out/fast_gate-88001f.json`.
- `out/host_env_{parity,abba}.txt`, `out/binaries.sha256`.
- `harness/run-59a793.sh`, `harness/parity-507a4a.py`.

Nothing public: no PR upstream and no post.
