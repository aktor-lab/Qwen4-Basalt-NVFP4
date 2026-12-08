# RTX 5090 (`63b439c9`) Pack B-Q6K (`abb82cb5`) Exact Greedy Parity & Cold ABBA Speed Qualification

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary Verdict
- **Exact Greedy Parity (`--spec 0`, `--spec 8`, G2):** **PASS (100% bit-exact)** across wire-protocol 8K fixtures (`896/896` tokens, `0/14` rows diverged at `c=1, 4, 8`) and HTTP per-workload `prose`, `code`, `conv`, `structured` (`12/12` exact across `c=1, 4, 8`).
- **Cold ABBA Speed (`--profile qualify`, 8K, `c=1, 4, 8`, `prose`/`code`/`conv`/`structured` separately, Pack B-Q6K `abb82cb5` vs baseline `85d2c8607e`):** mixed per-workload profile (mirrors Pack B-Q6K behavior on other tiers, with both faster and slower cells disclosed below):
  - **Faster on B-Q6K:** `prose` `c=1` stream **+8.21%** (`585.25` vs `540.83` tok/s), `prose` `c=8` stream **+2.53%** (`159.81` vs `155.87`), `code` `c=1` stream **+3.69%** / E2E **+1.44%** (`505.45` / `263.14` vs `487.49` / `259.41`), `code` `c=8` stream **+0.46%** / E2E **+0.47%** (`154.83` / `384.88` vs `154.12` / `383.07`), `conv` `c=8` stream **+0.71%** (`157.64` vs `156.53`), `structured` `c=4` stream **+1.57%** / E2E **+0.70%** (`233.09` / `346.12` vs `229.49` / `343.71`), `structured` `c=8` stream **+1.62%** (`154.59` vs `152.12`).
  - **Slower on B-Q6K (separated below, >1%):** `conv` `c=1` stream **-4.24%** / E2E **-2.34%** (`493.63` / `259.78` vs `515.46` / `266.00`), `conv` `c=4` stream **-3.71%** (`226.12` vs `234.84`), `prose` `c=4` stream **-2.42%** (`238.94` vs `244.86`, E2E neutral `+0.01%`), `prose` `c=1` E2E **-1.53%** (`270.56` vs `274.77` despite `+8.21%` decode stream), and `structured` `c=1` stream **-1.62%** (`566.07` vs `575.37`).

## Provenance & Artifacts

| Artifact | Path / Source | SHA-256 | Size (bytes) |
|---|---|---|---:|
| Engine binary (`basalt`, `sm_120a`) | `Maxrio9/basalt` `qwen4-nvfp4-rtx5090` @ `63b439c998e2352d31b1dd4d4dc399c2fe787dc2` (NVCC 13.3.73, GCC 14.2.0, `-DBASALT_MODELS=qwen4exp`) | `b1d197da1053ec077cef0452f0ff7d3da61d8ccd0ac53160c7fa6f1f67b5f5d5` | `188,237,368` |
| Candidate Pack B (B-Q6K) | `aktor-lab/Qwen4-35B-A3B-Basalt-NVFP4` @ `9425d7907248e95455ed4d54334e140411709d3d` (bundled `dflash2-nvfp4`) | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` | `46,176,596,756` |
| Baseline Pack A (`85d2c8607e`) | `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e` (`Qwen4-35B-A3B-NVFP4.basalt`, bundled `dflash2-nvfp4`) | `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` | `46,176,601,478` |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof` | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` | `40,980` |

## Hardware, Power Limit & Clock Disclosure
- **GPU:** NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, `sm_120`), driver `610.43.02`, persistence mode Enabled.
- **Power limit (openly disclosed):** **450.00 W** enforced limit (stock default / max limit is **600.00 W**). No clock or power-limit modifications were made by this run.
- **Observed clocks & thermals across all 4 cold ABBA legs (`A1, B1, B2, A2`):**
  - Active median SM clock: `2,722 / 2,707 / 2,685 / 2,700 MHz` (max observed `2,887–2,895 MHz`, max spec `3,105 MHz`).
  - Active median memory clock: `13,801 MHz` (max spec `14,001 MHz`).
  - Active median power draw: `448.19 / 449.00 / 448.78 / 449.56 W` (peak `465.96–467.75 W`, right at the 450 W cap).
  - Peak VRAM: `22,822–22,828 MiB`; max GPU temperature: `66 °C`.

## Server Flags (`32gb-5090` Tier)
```
--gpu 0 --kv int8 --ple-io direct --resident-experts --prompt-cache 0 \
--max-context 8704 --max-running 8 --expert-profile qwen4exp-40x256.prof \
--spec 8 --drafter dflash2-nvfp4 --exp df2_max_t=40,df2_solo_policy=0,q80p_2048=1 \
--answer-room 0
```
(`--spec 0` used for plain baseline parity mode.)

## Stage 1: Exact Greedy Parity (`--spec 0`, `--spec 8`, G2)

### Wire-Protocol Exact Integer Token-ID Parity (8K Fixtures, 64 tok/row, `c=1` x2 + `c=4` + `c=8` = 14 rows / 896 tokens)
| Check | Matched Tokens | Diverged Rows | Result |
|---|---:|---:|---|
| Pack B G2 (`--spec 8 --drafter dflash2-nvfp4` vs `--spec 0`) | **896 / 896** | **0 / 14** | **PASS** |
| Pack B Repeatability (`spec0r` vs `spec0`) | **896 / 896** | **0 / 14** | **PASS** |
| Pack A G2 (`--spec 8 --drafter dflash2-nvfp4` vs `--spec 0`) | **896 / 896** | **0 / 14** | **PASS** |
| Info-only: Pack B vs Pack A (`--spec 0` / `--spec 8`) | 168 / 896 | 12 / 14 | Expected (different quant weights) |

### HTTP Per-Workload Greedy Parity on Pack B (`--spec 8 --drafter dflash2-nvfp4` vs `--spec 0`, `T=0`, `seed=42`, `max_tokens=64`)
| Workload | `c=1` Exact | `c=4` Exact | `c=8` Exact | Result |
|---|---|---|---|---|
| `prose` | True | True | True | **PASS** |
| `code` | True | True | True | **PASS** |
| `conv` | True | True | True | **PASS** |
| `structured` | True | True | True | **PASS** |

## Stage 2: Paired Cold ABBA (`A1 -> B1 -> B2 -> A2`, `--profile qualify`)
- `speed_receipt.py --profile qualify`: `8192` calibrated tokens, `c=1, 4, 8`, `prose, code, conv, structured`, `3` reps, `256` max tokens, `T=0`, `--prompt-cache 0`, identical calibrated prompts across all 4 cold legs (`0` drift flags; all 48 leg-cells `valid: true`, prompt drift `0.07%–0.62%`).

| Workload | `c` | Stream A (tok/s) | Stream B (tok/s) | Stream Δ | Sep | E2E A (tok/s) | E2E B (tok/s) | E2E Δ | Sep |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `prose` | 1 | 540.83 | **585.25** | **+8.21%** | above | 274.77 | 270.56 | -1.53% | below |
| `prose` | 4 | 244.86 | 238.94 | -2.42% | below | 351.22 | 351.24 | +0.01% | no |
| `prose` | 8 | 155.87 | **159.81** | **+2.53%** | above | 386.61 | 388.11 | +0.39% | no |
| `code` | 1 | 487.49 | **505.45** | **+3.69%** | above | 259.41 | **263.14** | **+1.44%** | above |
| `code` | 4 | 217.82 | 216.97 | -0.39% | no | 336.72 | 338.15 | +0.43% | no |
| `code` | 8 | 154.12 | **154.83** | **+0.46%** | above | 383.07 | **384.88** | **+0.47%** | above |
| `conv` | 1 | 515.46 | 493.63 | **-4.24%** | below | 266.00 | 259.78 | **-2.34%** | below |
| `conv` | 4 | 234.84 | 226.12 | **-3.71%** | below | 344.14 | 342.64 | -0.43% | below |
| `conv` | 8 | 156.53 | **157.64** | **+0.71%** | above | 384.95 | 385.40 | +0.12% | no |
| `structured` | 1 | 575.37 | 566.07 | -1.62% | below | 281.42 | 278.75 | -0.95% | below |
| `structured` | 4 | 229.49 | **233.09** | **+1.57%** | no | 343.71 | **346.12** | **+0.70%** | above |
| `structured` | 8 | 152.12 | **154.59** | **+1.62%** | above | 383.73 | 383.06 | -0.18% | no |
