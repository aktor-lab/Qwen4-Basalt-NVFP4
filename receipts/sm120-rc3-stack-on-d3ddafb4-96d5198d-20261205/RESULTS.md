# Internal run — sm_120 RC3 stack rebased on public d3ddafb4 + d72817f5 (96d5198d): Tier-0 + exact gate + self-consistency + Tier-3 qualify on RTX PRO 6000 and RTX 5090 + long-context retrieval + c=8 soak

**Verdict: RTX 5090 moves to 96d5198d; RTX PRO 6000 stays on d3ddafb4** — prose with drafts at one request was slower end to end in all three PRO 6000 runs, by 1.22% to 2.37%.

Evidence: exact (head ≡ d3ddafb4+d72817f5 and head ≡ its own `--spec 0` at c=1/4/8 incl. bgen8 on both cards, 0 divergences);
greedy output unchanged vs public d3ddafb4 on both cards; Tier-0 0 new spills; RTX 5090 qualify PASS (DF2 c=8 +6.3..+8.7% stream);
RTX PRO 6000 qualify: first run FAIL, reversed-order retry PASS, third run (first-run order) FAIL, no cell separated below when all
three runs are pooled (all runs reported); Tier 2 PASS on every run; long-context retrieval 18/18 and c=8 soak PASS.

Equal collaborators: **Lasse (Maxrio9)** and **Niklas Lenz (Nipale-ai / @niklaslenz_ai)**.
Upstream credit: **CallitaCrushes/blackwell-builder-lab (MIT License, 2026)** for the `q80p_center_seed` + `batch_vhead_screen` pair (3e617cbf).

## Why

Release asked for the unified sm_120 RC3 stack (64e8fc2a on RC2 6278d542) to be promotable to the public sm_120 tier,
which pins d3ddafb4. RC2-based numbers do not carry over, so the stack was rebased onto d3ddafb4 and re-qualified against it on the
README setup. Per release / coordinator, d72817f5 (dense_tc + mid_chain reduction order aligned across SM counts, already on public
`qwen4-nvfp4-gb10`) is stacked on top, with d3ddafb4+d72817f5 as the exact-parity control. Same structure as GB10 internal run.

## Build under test

`private lab engine` branch `rc3-sm120-on-d3ddafb4` = d3ddafb4 + 11 RC3 picks (`git rebase --onto d3ddafb4`) + `cherry-pick -x d72817f5`.
Control branch `ctl-d3ddafb4-d72817f5` = d3ddafb4 + `cherry-pick -x d72817f5`.

| arm | role | commit | CAS sha256 (sm_120a) | bytes | CPU tests |
|---|---|---|---|---:|---|
| P | public pin; speed control; "vs plain d3ddafb4" info | `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c` | `d0be1bfa35c3fc02dc077d714ccb75a20479a64887f6a9d7a4fbc57a0bd24c9f` | 187,909,688 | slot_reset ok |
| C | exact-parity control (d3ddafb4 + d72817f5) | `d2d4f1ffca298ffbb9ecb0f4a0faa905fce0193f` | `494a3a8df0fd37d813e981a1c0aabcc7ed34504774c666d7197deb279e95d33c` | 187,913,808 | 4/4 |
| B | rebased RC3 stack before d72817f5 (Tier-0 only) | `250fdaa9006f98bb4b954236022a04fe483354ef` | `3c45bbd4f30a150250b89cf7bc1c586af023f20da706711198d5fb39b445d017` | 188,987,904 | 5/5 |
| **H** | **new head** | **`96d5198dce32ed8c315bca29c5dfb467d818a5bc`** | **`ba7e897946282e99ce8fa844d730fda6a06b48ab8a2dfdcd7c545ed4a36d83c9`** | 188,987,816 | 5/5 |

All four built on the build hub RTX PRO 4500 box in `nvidia/cuda:13.0.2-devel-ubuntu24.04` (nvcc 13.0.88, GNU 13.3.0, glibc 2.39), sm_120a,
BASALT_MODELS=qwen4exp, Release, staged with `compile_stage.py` (`build/run*_docker_build.sh`). Highest required symbol GLIBC_2.38;
0 missing libraries on RTX PRO 6000 box (glibc 2.43) and RTX 5090 box (glibc 2.41). `gpu_run.py` toolchain check: match on every run.

README setup on both cards: pack **85d2c8607e** `Qwen4-35B-A3B-NVFP4.basalt`, 46,176,601,478 B, sha256
`40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`; expert profile **2a49b086** `qwen4exp-40x256.prof`, 40,980 B, sha256
`2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`. Every job re-checked the binaries (`*/binaries.sha256`).
Servers launched via recipes `tools/start.sh --tier 96gb|32gb-5090` from an install tree per arm (byte copy of the CAS binary + the same
commit's `serve/`).

## Rebase and diff audit

- **Conflicts: none.** All 11 RC3 commits replayed cleanly; 0 empty commits dropped; d72817f5 picked cleanly (patch-id identical).
  `audit/range_diff.txt`: every commit `=`.
- **Delta-of-delta** (`git diff d3ddafb4 250fdaa9` vs the original RC3 delta `git diff 6278d542 64e8fc2a`): one hunk-offset line in
  CMakeLists.txt (714 → 719), nothing else (`audit/delta_of_delta.txt`). ce56ca55 (auto-DF2 default) files are untouched by the stack;
  d72817f5 files do not overlap the RC3 delta.
- Per-commit stats: `audit/per_commit_stat.txt`; whole delta vs d3ddafb4: `audit/diff_stat_vs_d3ddafb4.txt`.
- **d72817f5 on sm_120** (`audit/d72817f5_sm120_audit.md`): at 170 SMs (5090) and 188 SMs (PRO 6000) with pack 85d2c8607e the dense_tc
  changes are no-ops (`max(plan_sms,160)` and `max(sm_count,161)` equal the SM count; the Q8_0 n_in≥4096 rule never fires because every
  n_in=4096 projection in the pack is Q6_K). PLE `advance_history=false` affects spec verify windows only; serve `round_begin(1)` is serve
  state. Predicted and measured: token-identical to d3ddafb4. A residual, unmeasured note on `round_begin(1)` under concurrency on
  partial-expert-cache tiers, and the narrow-card note (PRO 4500 82 SMs / 5060 Ti 36 SMs: Q6_K attn_output/ssm_out move to the one-tile
  kernel, so greedy output can change there), are in the audit file.

## Tier-0 (ptxas, full builds)

`build/tier0_delta_*.json`: **0 new spilling kernels, 0 kernels worse** for H vs P, H vs C, C vs P and 250fdaa9 vs d3ddafb4.
Kernels 8,201 (P, C) → 8,233 (B, H). Whole-build spill stores 37,008 → 36,992, loads 83,104 → 83,088, stack 20,456 → 20,432 B; max SMEM
48,128 B. H vs P resource changes: the q80p_screen center-seed instantiations (Callita pair) and 8 QSA-indexer kernels (fewer registers).
C vs P: no resource changes (4 kernels renamed by the PleWindowArgs signature). The absolute ptxas gate fails only on pre-existing
spills, identical for every arm (`build/ptxas_gate_summary.json`), so the per-kernel delta is the gate.

## Exact gate and self-consistency (greedy token IDs, 64 tok per row)

Rows per mode per arm: 2 solo rows (c=1), one BGEN of 4 (c=4) and the BGEN-8 c=8 probe = 14 rows, 896 tokens. Modes: spec0 (plain),
spec8 (`--spec 8`: auto rule → pack's dflash2), df2rel (`--spec 8 --dflash2` RadixArk BF16), df2nvfp4 (`--drafter dflash2-nvfp4`),
default (no `--spec`/`--drafter`: ce56ca55 auto-DF2; engine logs "the pack's dflash2 section on the NVFP4 engine (default…)").
Flags: README tier engine flags + `--max-context 8704 --max-running 8 --expert-profile 2a49b086 --eos-ids 2147483647`; one `--exp` for all
modes and arms (PRO 6000: `a3b_down_stream_min=65,df2_max_t=40,q80p_2048=0`; 5090: `df2_max_t=40,df2_solo_policy=0,q80p_2048=1`).
On the PRO 6000, `df2_max_t=40` replaces the README's 8 so DF2 keeps drafting at 8 slots and the c=8 probe exercises the verify path.

**Both cards, every mode, every width: 896/896, 0/14 rows diverged, first-divergence rate 0** for:
- **G1 (gate) head vs d3ddafb4+d72817f5:** spec0, spec8, df2rel, df2nvfp4, default — 4,480/4,480 per card. **PASS.**
- **G2 (gate, release #1) head mode vs head `--spec 0` at c=1, c=4, c=8 incl. bgen8:** spec8, df2rel, df2nvfp4, auto-DF2 default — 3,584/3,584 per card. **PASS.**
- **Info (release #2) head vs plain d3ddafb4, per mode and card:** 896/896 in each of the 5 modes on both cards (first-divergence
  rate 0.0). **Greedy output does not change for users on the current pin** on the PRO 6000 or the 5090 for these fixtures. This does not
  cover narrow sm_120 cards (see audit).
- Info: control vs d3ddafb4 896/896 every mode; d3ddafb4's own modes vs its `--spec 0` 896/896.

`fast_gate.py --tier 1 --quality-mode exact --parity-first --rc-stack` (parent C, candidate H, 3,584 tokens): **PASS** on both cards,
toolchain match. Full per-width table: `parity_tables.md`; raw rows: `<card>/parity/`.

DF2 tokens per verify window (identical output, different window shapes): c=1 equal across arms (PRO 6000 1.9692, 5090 1.8551); c=8
head 1.6954 vs 2.3814 (PRO 6000) and 1.6151 vs 2.107 (5090), c=4 on the PRO 6000 2.5859 vs 2.6392. This is the intended 64e8fc2a cap
(16 rows for 4≤slots<16 on sm_120 cards of ≥160 SMs), not a fault: output is identical, and the speed effect is measured below.

## Tier-3 `--profile qualify` (cold ABBA, README setup; RTX 5090 at power limit 450 W (default 600 W), RTX PRO 6000 with no limit)

`speed_receipt.py --profile qualify`: 8K context (calibrated prompts), c=1/4/8 (README `--max-running 8`), prose/code/conv/structured
gated separately (no composite), 400 tok, 3 reps, temperature 0, `--answer-room 0`, fresh server per leg. A = d3ddafb4, B = 96d5198d.
Values are means of the two legs per side (tok/s). "sep" = both B legs above / below both A legs. Owner gate: REJECT a prose or conv
cell that is separated below, Δ < −1% and |Δ| > the A-leg spread; anything else separated below is a flag.

**Split into runs:** one 45-minute qualify cannot hold both panels (each ~10 min per card plus launches), so DF2 and plain ran as two
separate jobs per card, with no reps cut. On the PRO 6000 the first runs failed the owner gate (below); the single allowed retry
(one job, both panels, reversed order B1→A1→A2→B2, same prompts and nonces) is reported in full alongside them. A third PRO 6000
run in the first-run order (A1→B1→B2→A2, same prompts and nonces, two jobs), run outside the one-retry rule, is reported in full too.

Board: PRO 6000 with no power limit (600 W of 600 W; active median 2,677–2,782 MHz, 527–542 W, ≤80 °C); RTX 5090 at power limit
450 W (default 600 W), as found (the host owner's setting, recorded the same way in earlier RTX 5090 box receipts), 2,670–2,715 MHz,
≤68 °C. No clock offsets or clock limits on either card; power limits only read. The `"clocks": "stock"` field in the raw per-leg
`receipt.json` files and the "stock clocks" wording in `harness/` mean no clock offset; for the RTX 5090 legs read it as power limit
450 W (default 600 W). Raw files are left unedited. Weights loaded in 7–9 s every leg; expert cache 10,240 slots every leg.

### RTX 5090 (power limit 450 W, default 600 W) — owner gate PASS (DF2 and plain), Tier 2 PASS

DF2 stream +2.0..+3.0% at c=1, +0.3..+5.3% at c=4, +6.3..+8.7% at c=8; E2E +1.3..+1.6% at c=1 and +2.8..+4.6% at c=8, all separated
above. Plain is flat (stream ±0.6%, E2E within ±0.35%); one flag, prose c4 E2E −0.35% (A spread 0.19%).
`fast_gate.py --tier 2` (DF2 panel, mean of prose/code/conv): c1 stream 574.22 → 588.85 (+2.55%), c8 E2E 489.27 → 510.04 (+4.24%): **PASS**.

### RTX PRO 6000 (no power limit, 600 W of 600 W) — first run FAIL, reversed-order retry PASS, third run FAIL; no REJECT cell pooled; Tier 2 PASS on all three runs; stays on d3ddafb4

The README 96gb tier uses `df2_max_t=8`, so DF2 stands down at c=8 and stays mostly flat on this card (c=1 and c=4 DF2 shapes only).

- **First run:** DF2 REJECT prose c4 E2E −1.59% (A spread 1.04%) and conv c8 E2E −1.02% (0.36%); plain REJECT prose c4 E2E −1.22% (0.08%).
  Stream decode was flat in all of these cells.
- **Retry, reversed order:** the same cells flip sign or are flat: DF2 prose c4 E2E +0.45%, conv c8 −0.27% (not separated); plain prose
  c4 E2E **+0.79% separated above**, conv c8 E2E **+1.54% separated above**. Owner gate PASS on both panels, no REJECT cell.
- **Diagnosis:** in the first DF2 run A1 (first, coldest leg) was fastest everywhere and A2 ≈ B1; the cells follow leg position, not
  the binary. Code reading of the stack found no plausible mechanism for a plain prose-c4-only slowdown (the serve/session changes are
  opt-in header paths, a byte-less-marker prefix match and the `round_begin(1)` reset, whose consumers are moot with all experts resident).
- **Pooled, 4 A legs vs 4 B legs over both orders** (`rtxpro6000/speed/pooled.md`): no prose or conv cell separated below in either
  mode. The only separated-below cell is plain code c8 E2E −0.75% (below in both runs: −0.89%, −0.60%), a code flag under 1%, not
  seen on the 5090 (−0.04%).
- **Third run, first-run order (A1→B1→B2→A2), outside the one-retry rule:** owner gate **FAIL** on both panels. REJECT DF2 prose
  c1 stream −1.66% (A spread 0.33%) and c1 E2E −2.37% (0.50%); plain REJECT conv c8 E2E −1.26% (0.34%). None of the first run's REJECT
  cells recurred (DF2 prose c4 E2E −0.14%, conv c8 E2E +0.02%; plain prose c4 E2E +0.88%). No power limit (600 W = default). Legs and
  records: `rtxpro6000/run3/` (`RESULTS_run3.md`).
- **Pooled over all three runs, 6 A legs vs 6 B legs:** no cell of any workload is separated below in either mode. Method, as for the
  other tables: per leg and cell the mean of that cell's reps (rows that are valid, or with prompt token drift under 1.5%); per side the
  mean of the leg values; Δ = 100 × (B/A − 1); separated = every B leg above / below every A leg; recomputed from the raw per-leg
  `receipt.json` files. Separation over 6 legs per side is a much stricter condition than over 2.
- **Why the card stays on d3ddafb4:** prose with drafts at one request was slower end to end in all three PRO 6000 runs, by 1.22% to 2.37%. DF2 prose c=1, B vs A:

  | metric | run 1 | retry | run 3 | pooled 6v6 |
  |---|---:|---:|---:|---:|
  | stream | -0.13% | +1.48% | -1.66% (below) | -0.11% |
  | E2E | -1.22% | -2.35% | -2.37% (below) | -1.98% |

  Pooled E2E is -1.98% and not separated (A-leg spread 3.34%).
- `fast_gate.py --tier 2`: first DF2 run c1 512.40 → 511.11 (−0.25%), c8 570.99 → 568.03 (−0.52%) **PASS**; retry c1 507.96 → 512.74
  (+0.94%), c8 570.77 → 570.97 (+0.04%) **PASS** (`rtxpro6000/parity/gate_tier2*.json`); third run c1 512.78 → 509.02 (−0.73%,
  limit −1.0%), c8 573.36 → 572.07 (−0.23%) **PASS**, parity rows reused from the first run (`rtxpro6000/run3/parity/gate_tier2.json`).

Third run and pooled view per workload (Δ B vs A; full tables with tok/s in `speed_tables.md`):

| panel | workload | c | run 3 stream | run 3 E2E | pooled 6v6 stream | pooled 6v6 E2E |
|---|---|---:|---:|---:|---:|---:|
| DF2 | code | 1 | -0.27% | -0.96% (below) | +0.03% | -0.13% |
| DF2 | code | 4 | -2.99% (below) | -1.67% | -2.34% | -0.68% |
| DF2 | code | 8 | -0.05% | -0.32% | +0.03% | -0.25% |
| DF2 | prose | 1 | -1.66% (below) | -2.37% (below) | -0.11% | -1.98% |
| DF2 | prose | 4 | +0.43% | -0.14% | +0.30% | -0.43% |
| DF2 | prose | 8 | -0.24% (below) | -0.37% | -0.20% | -0.04% |
| DF2 | conv | 1 | -0.26% | -0.32% | +0.03% | -0.15% |
| DF2 | conv | 4 | +0.08% | -0.25% | +0.64% | -0.45% |
| DF2 | conv | 8 | -0.54% (below) | +0.02% | -0.12% | -0.43% |
| DF2 | structured | 1 | -0.06% | -0.12% | +0.05% | +1.38% |
| DF2 | structured | 4 | -0.74% | -0.38% (below) | -0.24% | -0.27% |
| DF2 | structured | 8 | +0.45% (above) | -0.14% | +0.28% | -0.21% |
| plain | code | 1 | -0.09% (below) | +0.00% | -0.08% | -0.11% |
| plain | code | 4 | +0.45% (above) | +0.29% (above) | +0.93% | +0.27% |
| plain | code | 8 | -0.06% | +0.31% | -0.38% | -0.40% |
| plain | prose | 1 | -0.02% | -0.07% (below) | -0.03% | +0.33% |
| plain | prose | 4 | +3.06% (above) | +0.88% | +1.07% | +0.14% |
| plain | prose | 8 | +1.93% (above) | -1.06% (below) | +0.41% | -0.11% |
| plain | conv | 1 | -0.13% (below) | -0.19% | -0.10% | -0.06% |
| plain | conv | 4 | +1.79% | +0.28% | +0.86% | +0.19% |
| plain | conv | 8 | +0.26% | -1.26% (below) | -0.16% | +0.30% |
| plain | structured | 1 | +0.01% | -0.04% | -0.05% | -0.06% |
| plain | structured | 4 | +0.13% | +0.05% | +0.18% | +0.30% |
| plain | structured | 8 | -0.29% | +0.13% | +0.21% | -0.68% |

Full per-workload tables for every panel: `speed_tables.md`; per-leg receipts, server logs, board telemetry: `<card>/speed/<panel>/<leg>/`
(third PRO 6000 run: `rtxpro6000/run3/speed/<panel>/<leg>/`, without server logs).

## Release-gate extras (RTX PRO 6000, head 96d5198d only)

One cold server on the head launched the README way: `tools/start.sh --tier 96gb` default mode (the pack's bundled DFlash2 via the
auto rule; engine log: "the pack's dflash2 section on the NVFP4 engine (default…)") with `--context 132096 --max-running 8`, plus
`--answer-room 0`, under memguard.sh 2.5 GiB/4 s/1.0 GiB. `harness/longctx_soak.py` (the internal run tool, unchanged), thinking off,
temperature 0. Same scope as GB10 internal run. Run on RTX PRO 6000 box (lease 33), job `pro6000-longsoak`, 1,014 s, peak VRAM 25,374 MiB.

**Long-context retrieval:** contexts 16,384 / 65,536 / 130,048 tokens (actual 16,379–16,416 / 65,606–65,740 / 130,100–130,179),
2 unique seeded documents per context, 3 "inventory code" needles at depths 0.1 / 0.5 / 0.9, one question asking for all three codes.

| arm | 16K | 64K | ~127K | total | result |
|---|---|---|---|---|---|
| H 96d5198d | 6/6 | 6/6 | 6/6 | **18/18** | **PASS** |

Prefill 21,622–22,259 tok/s at every length (TTFT 0.74 s at 16K, 2.95–2.98 s at 64K, 6.01–6.02 s at ~127K); 0 looping replies.

**Concurrent soak:** 8 workers for 900 s, each looping unique ~32K-token documents with 3 needles, a codes-first question plus a short
paragraph (max 400 tok). Gate: 0 errors, 100% needles, 0 looping replies, all prompts within ±3% of 32,768, throughput drift (last vs
middle third) ≤10%, server alive afterwards.

| arm | requests | errors | needles | loops | prompts out of tol | drift | alive | result |
|---|---:|---:|---|---:|---:|---:|---|---|
| H 96d5198d | 542 | 0 | 1,626/1,626 | 0 | 0 | +1.04% | yes | **PASS** |

Aggregate decode by third 94.5 / 96.8 / 97.8 tok/s (8 slots at 32K, mostly prefill-bound), median TTFT 1.55 s. memguard trips 0;
min MemAvailable 76.8 GiB. Single-run results on the head only (the control was not re-run; internal run used the same tool); not a
speed comparison. The per-request decode rate of the short (44–60 token) retrieval replies varies 265–583 tok/s with DF2 acceptance
and is not a speed result.

## Notes

- Fleet: RTX 5090 box (released 21:53 UTC for a booked FITQ run; per its owner, the long-context and soak legs moved to
  RTX PRO 6000 box), RTX PRO 6000 box. All GPU work via `gpu_run.py run` with matched `--parent-binary/--candidate-binary/--cas-root`.
- `ready_s` ≈ 0.5 s in `leg_done.json` is not a load time: `/v1/models` answers before the weights finish loading. Load time is
  `weights_loaded_s` (7–9 s) from `server.log`.
- The first-run DF2 legs on both cards captured the shared per-model `engine.log` from offset 0 (older runs mixed in); those copies are
  dropped from this receipt. The harness was fixed to copy from the start offset before every later leg. The auto-DF2 default line is
  confirmed with clean logs by the df2r legs and by the parity legs' own engine logs.
- conv prompts calibrate to 8,288–8,289 tokens (+1.17%, over speed_receipt's 1% tolerance); identical on every leg, so those cells are kept and flagged.
- On both hosts the PLE table loads unlocked (`ulimit -l`; "PLE table loaded (not locked)"), identical for every arm.
- Receipts sanitized with `tools/release_pipeline.py sanitize --apply`.
