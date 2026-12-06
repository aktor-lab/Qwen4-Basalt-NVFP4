# RTX 5090 32 GB (`sm_120a`): community-1 cold ABBA, Unified RC2 `6278d542` vs upstream `main` `9de6226b27` on the bundled-DFlash2 pack `85d2c860` (internal run)

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict: CONDITIONAL.** On the official `community-1` preset (engine defaults, no flags), RC2 `6278d542` loses by **−54.9%** overall: 356.5 vs 789.9 tok/s. The cause is drafter selection, not kernel speed. RC2's default drafter does **not** engage the bundled pack's DFlash2 section, so every window is plain decode (0 drafted, 1.00 tokens/window). The same RC2 binary with `--drafter dflash2-nvfp4` on the same pack is **+14.2%** faster than upstream `main` overall: 901.5 vs 789.2 tok/s, with structured output at 1,197.5 vs 1,039.3 (+15.2%). That result comes from a bracketed ABBA on the same decode-only harness. RC2 can only beat `main` on community-1 once it selects `dflash2-nvfp4` by default whenever a pack carries a DFlash2 section, or once it is rebased onto `9de6226b27`.
- **Step 1, pack: PASS.** `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607ef80f00d4f6e3a49c6d37ea695e0b1f` `Qwen4-35B-A3B-NVFP4.basalt` has sha256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` and is 46,176,601,478 B. Both values match the card. The pinned `4c3f4dbf3b` pack has sha256 `1352133c…e41d625` and is 45,373,384,493 B, matching the published hash. The external `RadixArk/Qwen4-35B-A3B-Dflash2` passes its `SHA256SUMS`. Note that the pack's README at `85d2c860` is stale: it still lists the old SHA and says DFlash2 "is not included". The file itself carries the DFlash2 section.
- **Upstream's claim reproduces on our 5090:** `main` `9de6226b27` on the bundled pack gives B1/B2 means of **789.9 overall** (claim 783.8), **1,040.8 struct** (claim 1,040.2), **96.3% struct acceptance** (claim 96.2%) and **dl 6.6** (claim 6.6).
- **Step 3, parity: PASS.** RC2 with pinned `4c3f4dbf3b` + external DF2 (`--dflash2 DIR`) and RC2 with the bundled pack (`--drafter dflash2-nvfp4`) are **bit-identical: 11/11 rows, 3,840 tokens**. Both are also identical to RC2 `--spec 0` on the pinned pack. Under `main --spec 0`, the pinned and bundled packs are also 11/11 identical, so the model body is unchanged.
- **Zero CUDA or kernel edits.** RC2 is the CAS binary `a47d58bb…` unchanged. Upstream `main` `9de6226b27` was built unmodified on RTX PRO 6000 box through `tools/basalt_build.sh` with `-DBASALT_MODELS=qwen4exp`. That gave `basalt` `a083c6d9…` and `basalt-bench` `0fde128a…`, both staged in `rtxpro6000:/scratch/cas`. Its Tier-0 ptxas gate reports `passed=false` with 769 violations, mostly non-zero stack frames plus spills in upstream's own kernels. It is a reference baseline, not a candidate. Nothing was built, cloned or downloaded on CPU host.
- **Stock settings: nothing was changed.** The power limit was **450 W**: enforced 450 W, against a driver default of 600 W and a maximum of 600 W. Application clocks were "Not Active", with no offsets set. Max clocks were SM 3,105 MHz and memory 14,001 MHz. Measured under load, the busy SM clock median was 2,767–2,880 MHz (max 2,902), memory ran at 13,801 MHz, and busy power averaged 356–433 W (max 466 W). Driver 610.43.02, persistence on, PCIe 5.0 x16, AMD Ryzen 9 9950X.

## Environment caveat (same for every arm)

Both rtxpro6000-built `basalt` binaries need `sqrtf@GLIBC_2.43`, and RTX 5090 box's Debian 13 has glibc 2.41. To run the **exact** CAS binary without patching or rebuilding it, every leg runs in the same rootless `ubuntu:26.04` container (glibc 2.43). The GPU is passed through CDI (`--device nvidia.com/gpu=all`), the host's CUDA 13 libraries are mounted read-only, and networking is set to `--network host`. Each arm is an install root of `bins/<arm>/{bin,data}` that carries its own source tree's `data/` (expert profiles), because the engine looks up `data/profiles` relative to its own binary. The first attempt at A1 aborted before READY because the profile was missing. That attempt was discarded and the job relaunched. `basalt-bench` could not measure the host-to-device copy speed (memlock 8 MiB on both host and container), so the community rows carry no `h2d_gbps`. The engine's own PCIe probe read 47.2 GB/s.

## Step 2a: official `community-1` preset, cold matched ABBA, bundled pack `85d2c860`

The command for every leg is `basalt-bench --community --model PACK --submitter … --fixtures data/bench --logs …`, and each binary drives its own sibling `basalt`. The engine args, which the preset fixes, were `--gpu 0 --max-context 66661 --kv int8`. Each decode set and each prefill ran in a fresh engine process, so every leg is cold. Order: A1 → B1 → B2 → A2. Both packs were read into page cache before the first leg, so every leg saw the same cache state.

| leg | engine | overall tok/s | conv | struct | prose | accept conv/struct/prose % | dl conv/struct/prose | pp16K | pp64K |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| A1 | RC2 `6278d542` | 356.9 | 360.3 | 356.2 | 359.9 | – (no drafting) | – | 17,299 | 18,593 |
| B1 | main `9de6226b27` | 786.6 | 493.9 | 1,038.9 | 420.5 | 74.9 / 95.9 / 65.0 | 2.0 / 6.6 / 1.6 | 16,999 | 18,226 |
| B2 | main `9de6226b27` | 793.1 | 474.5 | 1,042.7 | 419.8 | 68.2 / 96.7 / 64.5 | 2.0 / 6.6 / 1.6 | 17,371 | 18,221 |
| A2 | RC2 `6278d542` | 356.0 | 358.6 | 355.4 | 357.7 | – (no drafting) | – | 17,139 | 18,443 |
| **A mean** | RC2 | **356.5** | 359.5 | 355.8 | 358.8 | – | – | 17,219 | 18,518 |
| **B mean** | main | **789.9** | 484.2 | **1,040.8** | 420.2 | 71.6 / **96.3** / 64.8 | 2.0 / **6.6** / 1.6 | 17,185 | 18,224 |
| **Δ RC2 vs main** | | **−54.9%** | −25.8% | −65.8% | −14.6% | | | +0.2% | +1.6% |
| upstream claim | main | 783.8 | | 1,040.2 | | – / 96.2 / – | – / 6.6 / – | | |

The A legs are tight (A1/A2 differ by 0.3%), and so are the B legs (0.8%). Per the preset, `conv` and `prose` are sampled at temperature 0.6 with a clock seed, so their acceptance moves between legs (B conv 74.9 vs 68.2). `struct` is greedy and stable. Prefill is equal within noise.

## Step 2b/2c: same decode-only harness (`basalt-bench -t conv,struct,prose -o json`, same engine args + drafter flag)

| leg | engine / pack / drafter | overall | conv | struct | prose | accept c/s/p % | dl c/s/p | tokens/window c/s/p | struct ms/window |
|---|---|---:|---:|---:|---:|---|---|---|---:|
| X1 | RC2 / pinned `4c3f4dbf3b` / `--dflash2` ext RadixArk | 887.1 | 577.7 | 1,187.8 | 445.9 | 43.4 / 91.6 / 29.0 | 4.57 / 6.91 / 4.10 | 2.99 / 7.33 / 2.19 | 6.167 |
| X2 | RC2 / bundled / default | 355.9 | 359.3 | 355.1 | 357.6 | 0 / 0 / 0 | 0 | 1 / 1 / 1 | 2.816 |
| X3 | RC2 / bundled / default | 355.8 | 359.4 | 354.9 | 357.7 | 0 / 0 / 0 | 0 | 1 / 1 / 1 | 2.817 |
| X4 | RC2 / pinned / `--dflash2` ext | 892.0 | 538.3 | 1,188.2 | 468.0 | 39.0 / 91.9 / 31.1 | 4.60 / 6.91 / 4.25 | 2.79 / 7.35 / 2.32 | 6.184 |
| Y1 | main / bundled / default (DF2) | 800.9 | 482.0 | 1,046.6 | 436.7 | 71.4 / 96.8 / 67.3 | 1.97 / 6.51 / 1.65 | 2.41 / 7.30 / 2.11 | 6.978 |
| Y2 | RC2 / bundled / `--drafter dflash2-nvfp4` | 896.3 | 592.9 | 1,197.6 | 447.3 | 43.7 / 91.9 / 28.3 | 4.98 / 6.93 / 4.33 | 3.18 / 7.37 / 2.23 | 6.154 |
| Y3 | RC2 / bundled / `--drafter dflash2-nvfp4` | 906.6 | 538.8 | 1,197.4 | 455.6 | 39.6 / 92.4 / 30.1 | 4.54 / 6.88 / 4.15 | 2.80 / 7.36 / 2.25 | 6.149 |
| Y4 | main / bundled / default (DF2) | 777.4 | 464.6 | 1,032.0 | 419.9 | 68.5 / 96.0 / 65.4 | 1.91 / 6.52 / 1.55 | 2.31 / 7.26 / 2.01 | 7.034 |
| **Y ABBA Δ** | RC2-df2nvfp4 (901.5) vs main (789.2) | **+14.2%** | +19.6% | **+15.2%** | +5.4% | | | | **−12.0%** |

- **Where RC2's win comes from:** on structured output both engines keep about 7.3 tokens per window, but an RC2 window costs **6.15 ms** against main's **7.0 ms**. That 12% per-window gain comes from the RC2 stack (graphed NVFP4 DFlash2 + wide Q8_0 head + the reviewed kernel work). On conv and prose, RC2's graphed DF2 drafts deeper (dl about 4.5 vs 2.0). It accepts a lower share (about 40% vs 70%) but still yields more tokens per window (2.8–3.2 vs 2.3–2.4).
- **External vs bundled drafter on RC2:** pinned + ext DF2 averaged 889.6 tok/s (X1/X4) and bundled + `dflash2-nvfp4` averaged 901.5 (Y2/Y3), a gap of −1.3%. Struct is 1,188.0 vs 1,197.5. The same drafter weights give the same acceptance on struct (91.6–92.4%).
- The X/Y harness keeps the engine warm across the three fixtures within a leg, so its absolute values are not interchangeable with the community rows. Compare legs only within one harness.

## Reference: `community-1` on the pinned `4c3f4dbf3b` pack (no DF2 section, so the MTP default; single legs)

| leg | engine | overall | conv | struct | prose | accept c/s/p % | dl c/s/p | pp16K | pp64K |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| P1 | main `9de6226b27` | 619.1 | 506.0 | 680.7 | 461.1 | 67.3 / 73.2 / 58.5 | 1.5 / 3.3 / 1.3 | 17,572 | 18,107 |
| P2 | RC2 `6278d542` | 638.8 | 539.3 | 691.0 | 502.8 | 68.5 / 73.5 / 62.8 | 1.5 / 3.0 / 1.3 | 17,498 | 18,489 |

With MTP on the pinned pack, RC2 is +3.2% overall. These are single unbracketed legs, so treat the number as indicative.

## Step 3: exact greedy parity (`harness/parity-5d9b16.py`)

Each leg is one fresh `basalt --serve` (stdin wire) in the same container, run with `--kv int8 --max-context 8704 --prompt-cache 0 --max-running 4`. Generation is `temperature=0`. There are 7 solo rows: conv, struct, prose and code at 512 tokens, plus the 8K-deep code, prose and structured fixtures at 256 tokens. A 4-slot BGEN batch round of 256 tokens on conv, struct, prose and code follows. That is 11 rows and 3,840 tokens per leg.

| pair | equal rows | tokens | result |
|---|---:|---:|---|
| **RC2 pinned + `--dflash2` ext vs RC2 bundled `--drafter dflash2-nvfp4`** | **11/11** | 3,840 | **bit-exact** |
| RC2 pinned `--spec 0` vs RC2 pinned + ext DF2 | 11/11 | 3,840 | bit-exact |
| RC2 pinned `--spec 0` vs RC2 bundled `dflash2-nvfp4` | 11/11 | 3,840 | bit-exact |
| RC2 pinned `--spec 0` vs RC2 bundled default (no drafting) | 11/11 | 3,840 | bit-exact |
| main pinned `--spec 0` vs main bundled `--spec 0` | 11/11 | 3,840 | bit-exact: same model body |
| main bundled `--spec 0` vs main bundled default (DF2) | 8/11 | 3,840 | the three 8K-deep solo rows differ at token 0/0/1; all short and batch rows are equal |
| RC2 `--spec 0` vs main `--spec 0` (pinned) | 8/11 | 3,840 | cross-engine: RC2's kernels (wide Q8_0 head and others) round differently; short code row and 2 of the 8K rows differ at token 0 |

The divergence on `main` itself is informational: upstream says its DF2 path matches `--spec 0`, but on 8K-deep prompts the first generated token already differs. That points to prefill numerics under the DF2-enabled path (block-input tap recording or batched context) rather than to speculation. The padded 8K fixtures have flat first-token distributions. RC2 shows no such split.

## Next

1. Make RC2 (or its successor) select `dflash2-nvfp4` by default when the pack has a DFlash2 section and one card is used. This is a host-side drafter-selection fix with no kernel change. Then rerun this community-1 ABBA. The expected result from Y2/Y3 is about +14% over `main` on the official preset.
2. Or rebase RC2's four KEEP commits onto `9de6226b27` (queue item `rebase-main-9de6226b-dflash2-*` already exists) and check whether upstream's DF2 default plus the RC2 kernels keep the 6.15 ms window.
3. Before quoting main's "greedy == spec 0" upstream, track down main's 8K-deep first-token divergence between `--spec 0` and DF2. Nothing has been posted publicly.

## Files

- `out/summary.{json,csv}`: every leg, including NVML power and clock statistics from `nvsmi.csv` (500 ms samples).
- `out/<leg>/community/runs/qwen4-35b-a3b/*.json`: the raw community-1 rows. `out/<leg>/stdout.txt`: the bench tables. `out/<leg>/logs/`: engine logs.
- `out/<leg>/bench.json`: full per-leg detail for the decode-only legs.
- `out/parity/<leg>/{rows.json,cmd.json,engine.log}`, `out/parity/parity_summary.json`, `out/parity/parity_pairs.json`.
- `out/host_env.txt`, `out/binaries.sha256`, `out/packs.sha256`, `out/ext_df2.sha256check`.
- `harness/run-2a16d9.sh`, `harness/parity-5d9b16.py`, `harness/summarize-39cc1e.py`.
- GPU jobs (`the internal benchmark runner`): `community1-abba-r2` (COMPLETED, 613 s) and `community1-y-legs-r2` (COMPLETED, 145 s). The first attempts, `community1-abba` (missing expert profile) and `community1-y-legs` (SIGPIPE in the host-record step), measured nothing and were discarded.
