# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`) — Wave-8 + `basalt main` (`9de6226b`) DFlash2 Champion (`6fea4593`) Screening

> [!NOTE]
> **Provenance note (2026-12-05, added after the run; measured data below unchanged):** these numbers were measured on engine `6fea4593` with the pre-#1263 pack (`45,358,979,090 B`, no dflash2 section, never hashed) + external RadixArk drafter and expert profile `qwen4exp-40x256.prof` sha256 `ac2ea854…` (`81,940 B`). They have **not** been re-measured on the setup the README recommends (official `85d2c8607e` pack + `6278d542` + pinned profile `2a49b086…`, `40,980 B`) and must not be attributed to `6278d542`. Informational, different harness: aktor-verify 0.1.5 on `85d2c8607e` + `6278d542` (`c=1`, greedy, thinking on, 8K) measured code `101.5–102.5` / prose `106.1–106.3 tok/s` decode.

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **16 GB Screening Verdict: CONDITIONAL PASS (Solo + `zero_slot` 100% PASS; pre-existing 16 GB `c=4` batch `spec0` drift remains; queue card kept open for 32/96 GB ABBA).**
> - **Solo + `zero_slot` exact greedy parity**: **PASS 100% (`384/384`)** on candidate `6fea4593` at both `S128` (94.5% CPU misses) and `S6300` (12.6% CPU misses), across `--deterministic-parity` and default `det=0`, `--spec 0`, explicit `--dflash2 /dflash2` (`df2_max_t=8`), `--drafter dflash2 --dflash2 /dflash2`, A/A repeatability, and 6-request consecutive pos-0 `zero_slot` repeats (`conv/struct/prose` x2).
> - **Reference `6bd4e414` is not a valid 16 GB partial-residency oracle**: `6bd4e414` (based on `#1263` without the upstream 16 GB partial-residency stride fix) fails its own speculative parity (`10/384` at `S128`, `14/384` at `S6300`) and exhibits early-EOS corruptions and non-repeatability in 8K ABBA (`repA=False` on 4/9 DFlash2 cells). Candidate `6fea4593` inherits the upstream `basalt main` (`9de6226b`) solo 16 GB partial-residency fix and produces the fixed `19f107de`/`6b8c080c` token stream (`conv` prefix `[2, 417, 12, 6330, 5972, 13, 87361, 8672]`).
> - **16 GB `c=4` batch parity**: Candidate `dflash2_ext` is `512/512` repeatable A/A at both `S128` and `S5600` with zero crashes, but `c=4` `spec0` A/A still exhibits the known pre-existing `#1263`-base 16 GB partial-residency batch drift (`431/512` at `S128`, `433/512` at `S5600`; `dflash2_ext vs spec0` `366/512` at `S128`, `427/512` at `S5600`).
> - **8K Cold ABBA (`c=1,4,8`)**: Candidate `6fea4593` achieved `12/12` repeatable cells (`repB=True`), zero crashes, zero preemptions, and **127.65 tok/s** `c=1` DFlash2 `t=8` decode (**+35.4%** vs old 16 GB champion `6b8c080c` at 94.26 tok/s), **181.43 tok/s** `c=4` agg decode, and **218.82 tok/s** `c=8` agg decode (**+50.8%** vs old 16 GB champion at 145.15 tok/s).
> - **Queue card**: `queue/basalt-sm120/000-rebase-main-9de6226b-wave8-champion-sm120.json` is NOT marked completed or rejected here because 32/96 GB full-residency target cards (`RTX 5090 box`, `RTX PRO 6000 box`, `RTX PRO 4500 box`) still require full ABBA.

Queue item: Internal run (`RTX 5060 Ti box`, `lease_epoch=5`, worker `brain0-p0-wave8-champion-6fea4593`).

## Binaries & Setup

| Role | Repo / Branch / Commit | Binary SHA-256 |
|---|---|---|
| Candidate (`B`) | `private lab engine` `rebase/qwen4-main-9de6226b-wave8-champion` `6fea45931921c69e71ea48935dcafc3044f28420` | `13f8953d4567cf2d4e748eb0620976f518775012a0b51b1bc6229e92e18d9e05` |
| Reference (`A`) | `6bd4e4148035c62dc48501e44976f39dec952ab3` (`reference-portable/basalt`) | `41cbbf612d23d31cf74cf8554e93e2f29f8704e6e760b1330a333db4ff81c463` |

- **Hardware**: `RTX 5060 Ti box` NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120`), driver `595.71.05`, CUDA `13.2` / runtime `13.3`, power limit `180.00 W`.
- **Model / Drafter / Profile**: `/data/models/Qwen4-35B-A3B-NVFP4.basalt` (pre-#1263 pack, MTP embedded, no embedded `dflash2` section), external NVFP4 DFlash2 drafter `/dflash2` (`basalt-16gb-dflash2/dflash2`), expert profile `qwen4exp-40x256.prof`.
- **Common low-cache flags**: `--gpu 0 --kv int8 --kv-resident 0 --prompt-cache 0 --mmap-experts --ple-io direct --ram-reserve-mib 6144 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --pool-workers 8 --adapt-swaps 0 --peer-adapt-swaps 0 --prefill-cpu-share 0 --suffix-draft 0 --expert-profile /work/qwen4exp-40x256.prof --exp a3b_down_stream_min=65,df2_max_t=8`. (Native `--serve` protocol; Python-server flags `--answer-room 0` and `--calibrate-prompts` correspond to `--prompt-cache 0` and exact-length 8192-token `single-user-turn-v1` prompts.)
- **Isolation**: Rootless Docker `python:3.12-slim` with `--device nvidia.com/gpu=0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0`, `--read-only --network=none --memory=15g`, asserting `/dev/nvidia0` present and `/dev/nvidia1` absent.

## 1. Tier-1 Exact Greedy Parity Gate

### Solo & Consecutive Pos-0 `zero_slot` (`conv`, `struct`, `prose`, 128 tokens each)

| Check | `S128` (94.5% misses) | `S6300` (12.6% misses) | Verdict |
|---|---|---|---|
| Candidate `dflash2_ext` vs Candidate `spec0` (`--deterministic-parity`) | **384/384** | **384/384** | PASS |
| Candidate `dflash2_ext` vs Candidate `spec0` (`det=0`) | — | **384/384** | PASS |
| Candidate `dflash2_ext` A/A (`det=0`) | — | **384/384** | PASS |
| Candidate `--drafter dflash2 --dflash2 /dflash2` vs `spec0` (`det=1`) | **384/384** | — | PASS |
| Candidate `zeroslot` `spec0` repeat `[3..5]` vs `[0..2]` (`det=1`) | **384/384** | **384/384** | PASS |
| Candidate `zeroslot` `dflash2_ext` repeat `[3..5]` vs `[0..2]` (`det=1`) | **384/384** | **384/384** | PASS |
| `--drafter dflash2` without `--dflash2` (both ref & cand) | rc=2 (`has no dflash2 section`) | — | Expected (pack has no embedded dflash2) |
| Reference `6bd4e414` `dflash2_ext` vs Reference `spec0` (`det=1`) | **10/384** (`first_diff=[1,1,0]`) | **14/384** (`first_diff=[0,0,4]`) | Ref broken on 16 GB |
| Candidate `spec0` vs Reference `spec0` (`det=1`) | 3/384 (`first_diff=[0,1,0]`) | 18/384 (`first_diff=[0,1,4]`) | Expected (cand carries 16 GB fix; ref does not) |

### Batch `c=4` Parity (`conv`, `struct`, `prose`, `code`, 128 tokens each = 512 IDs)

| Check (Candidate `6fea4593`) | `S128` | `S5600` | Note |
|---|---|---|---|
| `dflash2_ext` A/A | **512/512** | **512/512** | 100% repeatable, zero crashes |
| `spec0` A/A | 431/512 (`first_diff=[46,None,None,None]`) | 433/512 (`first_diff=[38,None,None,None]`) | Pre-existing 16 GB batch drift (same class as internal run `19f107de`) |
| `dflash2_ext` vs `spec0` | 366/512 (`first_diff=[14,None,None,96]`) | 427/512 (`first_diff=[42,None,None,None]`) | Driven by `spec0` batch drift |

## 2. Cold 8K ABBA (`baseline / candidate / candidate / baseline`, 8192 input / 400 max new tokens)

Power limit locked at `180.00 W` on all 48 launches. `A` = Reference `6bd4e414`, `B` = Candidate `6fea4593`.

| Cell (`--exp a3b_down_stream_min=65,df2_max_t=8`) | Slots | Fixture | Ref Dec / E2E (tok/s) | Cand Dec / E2E (tok/s) | Delta Dec / E2E | Cand Acc | Min Free VRAM | Repeat (`A`/`B`) | Notes |
|---|---:|---|---|---|---|---|---:|---|---|
| `c=1 --spec 0` | 7000 | `code` | 79.77 / 54.47 | 75.66 / 53.47 | -5.15% / -1.83% | — | 1,391 MiB | T / T | 400 / 400 tok |
| `c=1 --spec 0` | 7000 | `structured` | 93.67 / 61.97 | 94.06 / 62.12 | +0.42% / +0.23% | — | 1,391 MiB | T / T | 400 / 400 tok |
| `c=1 --spec 0` | 7000 | `technical-prose` | 90.80 / 60.92 | 91.74 / 26.60 | +1.03% / -56.34% | — | 1,395 MiB | T / T | Cand natural EOS at 81 tok |
| `c=1` DFlash2 `t=8` | 6300 | `code` | 104.68 / 64.94 | **106.91 / 66.43** | **+2.14% / +2.30%** | 234.5/325 (72.2%) | 1,695 MiB | **F** / **T** | Ref non-repeatable |
| `c=1` DFlash2 `t=8` | 6300 | `structured` | 97.24 / 9.81 | **152.49 / 81.94** | +56.82% / +735.01% | 266.0/323 (82.4%) | 1,695 MiB | T / **T** | Ref early-EOS at 25 tok |
| `c=1` DFlash2 `t=8` | 6300 | `technical-prose` | 109.05 / 22.80 | **123.56 / 73.22** | +13.31% / +221.14% | 218.0/326.5 (66.8%) | 1,695 MiB | **F** / **T** | Ref early-EOS at 85/47 tok |
| `c=4` DFlash2 `t=8` | 6200 | `code` | 181.51 / 83.32 | **153.38 / 91.97** | -15.50% / **+10.37%** | 696/922 (75.5%) | 1,221 MiB | **F** / **T** | Ref early-EOS at 1311/1600 tok |
| `c=4` DFlash2 `t=8` | 6200 | `structured` | 196.89 / 95.05 | **199.93 / 105.86** | **+1.54% / +11.38%** | 711/932 (76.3%) | 1,221 MiB | **F** / **T** | Ref early-EOS at 1455/1600 tok |
| `c=4` DFlash2 `t=8` | 6200 | `technical-prose` | 183.69 / 101.49 | **190.98 / 103.27** | **+3.96% / +1.76%** | 650/952 (68.3%) | 1,221 MiB | T / **T** | Both 1600/1600 tok |
| `c=8` DFlash2 `t=8` | 5600 | `code` | 214.94 / 94.38 | **175.80 / 98.48** | -18.21% / **+4.35%** | 0/0 | 1,443 MiB | T / **T** | Ref early-EOS at 2837/3200 tok (enabled drafting on remaining streams) |
| `c=8` DFlash2 `t=8` | 5600 | `structured` | 223.12 / 109.09 | **242.54 / 115.81** | **+8.70% / +6.16%** | 0/0 | 1,443 MiB | T / **T** | Ref early-EOS at 3141/3200 tok |
| `c=8` DFlash2 `t=8` | 5600 | `technical-prose` | 236.53 / 114.60 | **238.12 / 115.07** | **+0.67% / +0.41%** | 0/0 | 1,443 MiB | T / **T** | Both 3200/3200 tok |

### 16 GB Cell Means (Candidate `6fea4593`)

- **`c=1 --spec 0` (7000 slots)**: **87.15** decode tok/s (vs ref 88.08 tok/s, -1.06%).
- **`c=1` DFlash2 `t=8` (6300 slots)**: **127.65** decode tok/s / **73.86** E2E tok/s (mean acceptance 73.8%; **+35.4%** decode vs old 16 GB champion `6b8c080c` at 94.26 tok/s).
- **`c=4` DFlash2 `t=8` (6200 slots)**: **181.43** agg decode tok/s / **100.37** E2E tok/s (mean acceptance 73.4%).
- **`c=8` DFlash2 `t=8` (5600 slots)**: **218.82** agg decode tok/s / **109.79** E2E tok/s (0 drafts offered because `c=8 == df2_max_t=8`; **+50.8%** agg decode vs old 16 GB champion at 145.15 tok/s).
- **16 GB Resource Limits**: All `c=1, 4, 8` cells fit comfortably at 8K context with `--kv int8 --kv-resident 0 --prompt-cache 0` (`1,221–1,695 MiB` minimum free VRAM, zero OOMs, zero preemptions). At `c=8` with `df2_max_t=8`, DFlash2 offers 0 drafts while all 8 streams are active (speculation requires `df2_max_t > c`).

## 3. Guardrails & Clean-up Verification

- **79 total container launches** on `RTX 5060 Ti box` (`GPU 0` only).
- **GPU 1 (Vault / `jarvis_modelle.py`)**: `0` mismatches between `vault.before` and `vault.after` across all 79 launches; no container saw `/dev/nvidia1`.
- **Root disk (`/`)**: Minimum `16,457,453,568` bytes free during runs (floor `16,000,000,000`); `16,457,457,664` bytes (`16G`) free after deleting staged temp binaries.
- **Post-run GPU 0**: Idle (`2 MiB` used, `0%` util, zero compute processes, zero running containers).

## Files

- `tier1-parity-summary.json`, `tier1_parity.log`: Tier-1 `S128` cand vs ref parity gate
- `tier1-full-cand-summary.json`, `tier1_full_cand.log`: `S6300` solo+zeroslot and `S128`/`S5600` `c=4` batch parity
- `abba-8192-summary.json`, `abba62.log`: Cold 8K ABBA (`c=1,4,8`)
- `output-ids.jsonl.gz`: Full generated token IDs for every launch
- `gpu0.csv.gz`: Per-launch GPU 0 VRAM, utilization, power, and SM clock samples
- `binaries.sha256`, `provenance.json`, `harness/`: Binary checksums, provenance, and exact runner scripts
