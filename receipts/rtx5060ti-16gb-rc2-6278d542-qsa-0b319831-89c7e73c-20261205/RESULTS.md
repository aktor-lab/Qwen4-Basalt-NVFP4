# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`, S128/S256 low-cache): Unified RC2 `6278d542` + upstream `0b319831` QSA & session-cache fixes (`89c7e73c`, internal run)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict for the RTX 5060 Ti 16 GB: KEEP (complete + promote for RTX PRO 6000 box Tier-3 and sm_121 sibling verification).**
>
> - **Tier-0 `ptxas` PASS (`sm_120a`)**: 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads, max 1,152 B smem (limit 101,376 B), max 40 registers across all 22 `native_qsa_indexer.cu` kernels (`commit_seg` 39→40 / 37→40 regs, `commit_layers` 39→39 / 39→40 regs, identical smem). Both arms built with identical toolchain (`nvcc-gcc15` CUDA 13.4.92 + `g++-15` 15.3.0 + `sm_120a`, `toolchain_check: match`).
> - **Tier-1/2 exact parity PASS**: `fast_gate.py --tier 1 --parity-first --quality-mode exact` matched **10,496 / 10,496** candidate token IDs against toolchain-matched RC2 `6278d542` across S128 and S256:
>   - `spec_0`: **3,840 / 3,840**
>   - `spec_8` (MTP + DFlash2 `t=16`, c=1 solo + c=4 BGEN, device & host tails, A/A): **6,656 / 6,656**
> - **Production IDs**: 100% exact match across all 32 benchmark launches (6 cells × ABBA + BAAB confirmation on `S256 c=1,4`).
> - **Stall-free RC2 `1f760013` preserved**: **0 stalls ≥500 ms** across all 32 launches (eliminating the earlier run's `-17.5..-21.8%` c=8 gap and 2–10 stalls/launch).
> - **Zero separated >2% regression at any `(slots, c)`**:
>   - `S128`: `c=1` `64.51 → 74.06` (+14.81%, A1 cold ARC outlier `50.63`; warm `78.40 → 77.99`), `c=4` `34.49 → 34.87` (+1.10%), `c=8` `34.43 → 34.50` (+0.21%; H0 `-0.05%`).
>   - `S256`: `c=1` `82.52 → 76.49` (−7.30% mean / −6.58% med, overlapping `65.17..85.23` vs `77.68..85.86`, H0 `75.54 → 75.50` −0.04%; single-stream short-phase ZFS jitter), `c=4` `34.14 → 35.06` (+2.67% mean / +1.57% med across counterbalanced ABBA+BAAB `n=4/arm`; ABBA −3.81% flipped to BAAB +9.76%), `c=8` `34.02 → 34.79` (+2.26%; H0 +0.49%).
> - **VRAM & acceptance**: identical minimum free VRAM (`11495/11023/10387 MiB` at S128; `11279/10807/10159 MiB` at S256) and identical acceptance (`68.05%` S128 c=8, `67.95%` S256 c=8).

## Binaries and setup

| Role | Branch / Commit | CAS SHA-256 (verified on RTX 5060 Ti box) | Toolchain |
|---|---|---|---|
| Baseline (A) | Unified RC2 `6278d54247f615a6103b7b917b87d6d173cfa13d` | `58785f8d5df4eae359174850493f436988c6ebc7511913b6ba03f0dd1fe83b93` | CUDA 13.4.92 (`nvcc-gcc15`) + `g++-15` 15.3.0, `sm_120a` |
| Candidate (B) | `private lab engine` `neon/rc2-6278d542-qsa-0b319831` `89c7e73cfc2722d800c53ccd7794b64933ae0e9d` | `7f2b1242a7edd38013708ac4a5d7a4991315cd2cd2ffdace43f93755c4b8ab8b` | CUDA 13.4.92 (`nvcc-gcc15`) + `g++-15` 15.3.0, `sm_120a` |

- **Ported commits** (8 clean cherry-picks from `20031013..87f04e88`, excluding prefill GEMM commits `ed511041`/`789d6fac`):
  1. `f2db9f75` qwen4exp: disable lazy GDN commit under `--profile` (#1339)
  2. `8676a08e` serve: match byte-less turn markers by id in `meet_held` (#1340)
  3. `d2093dfd` qwen4exp: override `disk_row_cells()` with QSA `idx_block` (#1311)
  4. `be38786c` qwen4exp: the indexer commit rotates the kept rows by the window's rotary offset
  5. `6852a1f1` core, serve: honor conversation-cache budget in `put_slot` and support configurable session headers
  6. `6c5e3c79` serve: also recognize `x-opencode-session` ahead of `x-session-id`
  7. `7983c294` serve: support per-request `x-session-conversations: 1` slot pin
  8. `89c7e73c` serve: drop the `pin_session` hunk `run_raw` never defines
- **Hardware & isolation**: RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, GPU 0 ONLY; `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`; `/dev/nvidia1` absent; Vault untouched; root disk floor ≥16 GB enforced on every tick). Both arms ran on the matched glibc 2.44 overlay.

## ABBA / BAAB Results (`tier2_aba/abba_table.md`)

Recipe: `--kv int8 --kv-resident 0 --expert-cache 128|256 --ple-io direct --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --spec 8 --dflash2 --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0`, 2K calibrated ctx + 128 new @ `--max-context 8192`.

| Slots | c | Metric | n/arm | A mean (med) | B mean (med) | Mean delta | Med delta | Separated >2% reg | IDs match | Stalls (A/B) | Min free VRAM (MiB) |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---|
| S128 | 1 | warm_agg_decode | 2 | 64.51 (64.51) | 74.06 (74.06) | +14.81% | +14.81% | no | exact | [0, 0]/[0, 0] | 11495 |
| S128 | 4 | warm_agg_decode | 2 | 34.49 (34.49) | 34.87 (34.87) | +1.10% | +1.10% | no | exact | [0, 0]/[0, 0] | 11023 |
| S128 | 8 | warm_agg_decode | 2 | 34.43 (34.43) | 34.50 (34.50) | +0.21% | +0.21% | no | exact | [0, 0]/[0, 0] | 10387 |
| S256 | 1 | warm_agg_decode | 4 | 82.52 (83.27) | 76.49 (77.79) | -7.30% | -6.58% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 11279 |
| S256 | 4 | warm_agg_decode | 4 | 34.14 (34.57) | 35.06 (35.11) | +2.67% | +1.57% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 10807 |
| S256 | 8 | warm_agg_decode | 2 | 34.02 (34.02) | 34.79 (34.79) | +2.26% | +2.26% | no | exact | [0, 0]/[0, 0] | 10159 |

## Files
- `harness/`: `run-59056c.sh`, `gate262.py`, `measure262.py`, `bench262.py`, `analyze262.py`
- `tier1_parity/`: `gate1_pass.json`, `gate-spec0-S128-256-summary.json`, `gate-spec8-S128-256-summary.json`, `binaries.sha256`, CAS manifests
- `tier2_aba/`: `abba_table.md`, `bench262-analysis.json`, `gpu_run-*.json`
