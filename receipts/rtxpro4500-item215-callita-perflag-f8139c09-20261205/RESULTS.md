# Item #215 — CallitaCrushes MIT per-flag stack (f8139c09) on RTX PRO 4500 32 GB: Tier-1 exact parity FAIL → STOP (Neon audit)

**Equal collaborators:** Lasse (`Maxrio9` / @lasse_ai) & Niklas Lenz (`Nipale-ai` / @niklaslenz_ai).
**Upstream credit:** CallitaCrushes/blackwell-builder-lab (MIT License, commit `132aba88`).

| | |
|---|---|
| Queue card | `basalt-sm120/001-neon-callita-per-flag-kernel-abba-sm120` (P1 Item #198) |
| Candidate | `Maxrio9/basalt-lab@f8139c0964d6ce33706b8f04aff020a3db16ae9d` (`neon/callita-5090-flags-on-4e74c440`), CAS `abb5f468783a45e25acec0225c209794f67b99c998827eadadda7babca903f1f` |
| Baseline | untouched `4e74c440` CAS `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a` |
| GPU | omarchy-itxed, RTX PRO 4500 Blackwell 32 GB, sm_120a, stock 200 W / stock clocks (never modified) |
| Binaries | pure pre-built CAS, sha256-verified on host; zero builds, zero kernel edits |
| base_exp | `a3b_down_stream_min=65,df2_max_t=40,df2_solo_policy=0,q80p_2048=1` |
| Harness | `item215_parity_gate.py` (raw `--serve` GEN/BGEN, `--deterministic-parity`, 128 greedy tok/row, 2 rounds per batch width, `--max-context 8704`, int8 KV, all experts resident) |

## Verdict

**Tier-1 FAIL / STOP.** In arm 5 (all flags combined plus `df2_c4_cap=8,df2_busy_slots=8`), DFlash2 `--spec 8` at c=8/16/32 corrupts the **first token of reused slot 0 in round 2**. Conv fixture, round 1, slot 0: the candidate emits token id `2` at position 0. The baseline emits `4350` in both DFlash2 and `--spec 0`. The failure repeats identically at c=8, c=16 and c=32.

The per-flag ABBA (step 3) was **not run**, following the STOP-on-parity-failure guardrail. Tier-2 was not run either.

## Parity counts

Matched comparisons: candidate vs untouched baseline, same width and same mode.

| Comparison | Rows | Tokens |
|---|---|---|
| arm5 `--spec 0` c=1/4/8/16/32 vs base `--spec 0` | 125/125 | 16,000/16,000 ✅ |
| arm5 DF2 c=1/4 vs base DF2 | 13/13 | 1,664/1,664 ✅ |
| arm5 DF2 c=8 vs base DF2 | 14/16 | 1,792/2,048 ❌ |
| arm5 DF2 c=16 vs base DF2 | 29/32 | 3,712/4,096 ❌ |
| arm5 DF2 c=32 vs base DF2 | 63/64 | 8,064/8,192 ❌ |
| arms 1, 2a, 2b, 3, 4 (DF2 c=1/4, `--spec 0` c=1/8) vs base | 170/170 | 21,760/21,760 ✅ |
| sampled `--spec 0` c=4/8 (narrow top_k=40/64, wide top_k=0, penalties): arm5 vs base | 8/8 cells | 12,288/12,288 ✅ |
| sampled DF2 c=4: penalties | 1/1 | ✅ |
| sampled DF2 c=4: narrow top_k=40 and 64 (diverge at round 2), wide top_k=0 (diverges at token 30) | 0/3 | ❌ (not attributed: `df2_c4_cap`/`busy_slots` change the draft schedule and therefore RNG use; no baseline+CAP control) |
| sampled base A/A determinism | 12/12 | 16,384/16,384 ✅ |

Mismatching DF2 rows (from `item215_parity_diagnostics.json`):

* **Candidate-specific (first-token corruption):** c=8, c=16 and c=32, round 1, slot 0, `conv`: first_diff=0, candidate token `2` vs base `4350`. Base DF2 equals base `--spec 0` on these rows.
* **Pre-existing baseline DF2 inexactness:** c=8 r1 s6, c=16 r0/r1 s14, `prose`: first_diff=120. Here the **candidate** equals base `--spec 0`, and the baseline's own DF2 differs from its own `--spec 0` (`base_df2_c8` round 1 ≠ round 0).

## Gate as specified (c=1 `--spec 0` oracle) is unusable on this base_exp

With this base_exp, the untouched `72cc3331` itself fails cross-width identity: 70/250 base rows pass and 180 fail. BGEN rows at c≥4 diverge from the c=1 GEN oracle: `conv` at token 29 (slot 0) or 0 (slots ≥4), `prose` at 54, `code` at 9. Only `struct` matches. The baseline is round-to-round deterministic in `--spec 0`. `fast_gate.py --tier 1 --quality-mode exact --parity-first` therefore reports FAIL (`gate_pass.json`, spec_0 first diff at concatenated index 669). The verdict above relies on the matched candidate-vs-baseline comparisons.

## Audit asks (Neon)

1. Run a baseline+CAP control (`72cc3331` with `--exp <base_exp>,df2_c4_cap=8,df2_busy_slots=8`, DF2 c=8). This shows whether the slot-0 token-`2` corruption is the existing CAP/busy_slots path or new code (`batch_vhead_screen` R≤8 `batch_keep`, `q80p_center_seed`, `fp4_head_evict`, `df2_reorder_sel`/`df2_graph_upload`). Then bisect each flag at DF2 c=8 with two rounds.
2. Explain the baseline's c=1 GEN vs c≥4 BGEN divergence under `df2_solo_policy=0,q80p_2048=1` with `--deterministic-parity` (Item #206's base_exp without these two flags was cross-width identical).

## Files

* `parity_summary.json`, `item215_parity_diagnostics.json`, `gate_pass.json`, `fast_gate.log`, `item215_parity_gate.py`
* `raw/<leg>/{rows.json,cmd.json,engine.log}` for the implicated legs
* Full raw tree (76 legs, wire + engine logs): omarchy-itxed `item215-callita-perflag/item215-parity-raw.tgz` (sha256 `6c2742978943416bf1f886f7b88b9f4fc12d58a5eb7b5a5cb5991e1bc92235ff`)
