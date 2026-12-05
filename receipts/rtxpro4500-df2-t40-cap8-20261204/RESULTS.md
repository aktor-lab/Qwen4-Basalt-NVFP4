# Internal run — RTX PRO 4500 (32 GB, sm_120): `df2_max_t=40,df2_c4_cap=8,df2_c8_cap=8` vs `df2_max_t=8`

**Equal collaborators:** Lasse ([`Maxrio9`](https://github.com/Maxrio9)) and Niklas Lenz ([`Nipale-ai`](https://github.com/Nipale-ai) / `@niklaslenz_ai`).

**Verdict: REJECT (no gain on PRO 4500).** Parity is clean and c>=4 is neutral (the caps pin c>=4 windows to the same 8 rows as t=8). But c=1 does not improve: 8K c=1 is -0.8% e2e / -1.0% decode, and 32K c=1 is +2.1% decode / +0.6% e2e, which is inside the ~3% within-arm leg spread. The earlier `+6.4%` 32K solo observation did not reproduce. This is not a `>=+5%` breakthrough. Keep `df2_max_t=8,df2_solo_policy=0`.

## Setup (zero-compile)

- Host `RTX PRO 4500 box`, NVIDIA RTX PRO 4500 Blackwell 32 GB, lease_epoch 7. Each job was wrapped in `desktop-gpu --timeout`. Everything ran under `<WORK_DIR>/qwen4-basalt/df2t40cap8`.
- Binary: `6fea45931921c69e71ea48935dcafc3044f28420` (Wave-8 + main 9de6226b champion, internal run-verified). SHA-256 `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05`. Both `6fea459319` and the card's `40b560297b` read `df2_c4_cap` / `df2_c8_cap` (`qfn_serve.cpp:47-48`, `QfnSession::round_rows`).
- Runtime env: `env.sh` (`LD_LIBRARY_PATH=<WORK_DIR>/qwen4-basalt/overlay/lib64`, `CUDA_VISIBLE_DEVICES=0`).
- Common flags: `--kv int8 --ple-io direct --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --answer-room 0 --spec 8 --drafter dflash2`. A (baseline) exp is `a3b_down_stream_min=65,q80p_2048=1,df2_max_t=8,df2_solo_policy=0`. B (candidate) exp is `a3b_down_stream_min=65,q80p_2048=1,df2_max_t=40,df2_c4_cap=8,df2_c8_cap=8,df2_solo_policy=0`.

## Tier-1 exact greedy parity (temperature 0, 256 tokens, `--eos-ids` disabled)

| c | cand vs `--spec 0` oracle | base t8 vs oracle | cand vs base t8 |
|---|---|---|---|
| 1 (`--deterministic-parity`) | 1536/1536 ✅ | 1536/1536 | 1536/1536 ✅ |
| 1 (serving path, `--max-running 8`, no det flag) | 1536/1536 ✅ | 1536/1536 | 1536/1536 ✅ |
| 4 | 1638/2048 ⚠️ | 1638/2048 (identical positions) | **2048/2048 ✅** |
| 8 | 3868/4096 ⚠️ | 3868/4096 (identical positions) | **4096/4096 ✅** |

At c>=4, both DFlash2 arms diverge from spec0 at exactly the same positions, so this is pre-existing and not caused by the lever:
- **Real numerical divergence** between batched spec-verify and spec0: `r0_0_conv` pos 66 and prose pos 254 at c=4; `r0_0_conv` pos 66 and `r1_0_conv` pos 174 at c=8.
- **Harness artifact** at c=4: the `r1_0_conv` pos 0 mismatch comes from a pre-`BADM` `T` line being attributed to slot 0 in the oracle's round 1.

The candidate is token-identical to the production t=8 baseline at every concurrency. Its c=1 serving path, where t=40 actually takes effect, is exact against the spec0 oracle.

## Tier-2 cold ABBA (B1 t8 → C1 t40cap8 → C2 t40cap8 → B2 t8; fresh server per leg; `speed_receipt.py --calibrate-prompts --nonce-seed abba-v1 --reps 3 --max-tokens 400`)

8K: `--max-context 16384 --max-running 8`, workloads code/prose/structured/conv. 32K: `--max-context 36864 --max-running 4`, workloads code/prose/structured. All 48 cells were valid, and every `server.log` done-row mapped to its cell (156/156 per 8K leg, 9/9 per 32K leg).

Values are means over workloads and over the two legs of each arm.

| cell | e2e agg tok/s A → B | decode agg tok/s A → B | TTFT s A → B | `dl` A → B | windows/s per stream (tg/dl) A → B | agg windows/s A → B | min free VRAM MiB (A / B) |
|---|---|---|---|---|---|---|---|
| 8K c=1 | 176.84 → 175.43 (**-0.80%**) | 285.91 → 283.17 (-0.96%) | 0.866 → 0.869 | 2.358 → 2.367 | 119.76 → 118.38 (-1.15%) | 121.25 → 119.66 | 6273 / 6192 |
| 8K c=4 | 244.08 → 242.93 (**-0.47%**) | 308.98 → 295.84 (-4.25%)¹ | 3.344 → 3.351 | 1.712 → 1.704 | 56.65 → 56.32 (-0.58%) | 180.47 → 173.49¹ | |
| 8K c=8 | 270.87 → 270.28 (**-0.22%**) | 291.75 → 290.99 (-0.26%) | 6.873 → 6.880 | 1.000 → 1.000 | 53.86 → 53.72 (-0.26%) | 291.75 → 290.99 | |
| 32K c=1 | 85.12 → 85.66 (**+0.63%**) | 286.21 → 292.34 (+2.14%)² | 3.302 → 3.300 | 2.522 → 2.489 (-1.3%) | 115.60 → 116.45 (+0.73%) | 113.64 → 117.61 | 7275 / 7044 |

¹ The c=4 decode-span metric is dominated by two span outliers that cancel: conv was -28.9% and prose +21.0%. Per-workload e2e moved by only -2.1 to +0.7%, and the per-stream windows/s matched.
² The 32K decode legs were A 290.43 / 281.99 and B 298.51 / 286.16. Both arms show the same leg-1 > leg-2 drift, and the ±1.5–2% spread within each arm is about as large as the delta. Per workload: prose +5.6%, code +1.9%, structured -1.2%. `dl` went down slightly, not up.

At c=8 drafting is almost off: `dl=1.0`, and rows without drafts print no `dl`, which we count as 1.0. This is the same in both arms.

## Mechanism

`round_rows()` returns `min(batch_rows, max(slots, cap))` once slots ≥4. With `df2_c4_cap=8` / `df2_c8_cap=8`, both arms run 8-row windows at c>=4. That is why the outputs are bit-identical and the throughput is neutral. At c=1 with `--spec 8`, a solo DFlash2 window rarely needs more than 8 verify rows: mean `dl` is about 2.4 at 8K and 2.5 at 32K. Raising the row ceiling to 40 therefore barely changes `dl` or windows/s on this GDDR7 card.

## Files

- `parity/parity_summary.json` (c=1/4/8) and `parity/parity_summary_c1_nodet.json` (c=1 serving path). Per-cell `cmd.json` and the parity logs are in `logs/`.
- `abba/<ctx8k|ctx32k>/<leg>/{command.txt,receipt.json,harness.log,server_done.log}`. `abba_summary.json` is the per-cell agg/decode tok/s, TTFT, `dl`, windows/s and min free VRAM.
- Scripts: `run_tier1_parity.py`, `run_abba_leg.sh`, `run_abba_all.sh`, `summarize_abba.py`.
