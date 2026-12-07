# Pack B-Q6K Bundled `dflash2-nvfp4` Verification on DGX Spark GB10 (`sm_121`)

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** & **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

Date: 2026-12-06

## Setup

| Field | Value |
|---|---|
| Candidate pack (B) | `Qwen4-35B-A3B-NVFP4.basalt` (Pack B-Q6K), SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`, `46,176,596,756` B |
| Baseline pack (A) | `jesdga/Qwen4-35B-A3B-Basalt` @ `85d2c8607e`, SHA-256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`, `46,176,601,478` B |
| Engine | Basalt RC3 `cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72` (`sm_121a`, binary SHA-256 `c891d264…`, `182,624,192` B) |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof` (`40,980` B, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`) |
| Flags | `--drafter dflash2-nvfp4 --spec 8 --kv int8 --ple-io mapped --prompt-cache 0` (bundled drafter, no external `--dflash2`) |
| Platform & clocks | NVIDIA DGX Spark GB10 121 GiB, driver `595.99.02`, CUDA `13.2`. **No 2,200 MHz GPU clock limit was configured** on this run (`board.csv` peak `2,190 MHz`). |
| Speed profile | `speed_receipt.py --profile iterate`, ABBA (`df2`) plus one reversed-order retry (`df2r`) |

## Verification Summary

| Check | Result |
|---|---|
| Exact greedy parity (G0 determinism `B_spec0` vs `B_spec0r`; G2 `B_df2nvfp4` vs `B_spec0`; `A_df2nvfp4` vs `A_spec0`) | **PASS** — `560/560`, `div=0/14` in every self-parity check |
| `c=1` prose (Pack B-Q6K vs `85d2c8607e`) | **+11.30%** stream (`124.60` vs `111.95` tok/s), **+4.31%** E2E (reversed retry: `+11.44%` stream / `+4.41%` E2E) |
| `c=1` code (Pack B-Q6K vs `85d2c8607e`) | **+2.21%** stream (`98.85` vs `96.72` tok/s), **+0.69%** E2E (reversed retry: `+2.68%` stream / `+1.20%` E2E) |
| `c=1` conv (Pack B-Q6K vs `85d2c8607e`) | `-16.38%` stream (`103.06` vs `123.25` tok/s), `-6.53%` E2E (reversed retry: `-16.29%` / `-6.58%`; 2-prompt `--profile iterate` run where prompt #2 matched baseline — see note below) |
| `c=4` cells (prose / code / conv) | **Order-unstable / low-confidence** across ABBA and reversed retry (not cited as steady gains or regressions) |

## Per-Workload Speed Tables (`--profile iterate`, Bundled `dflash2-nvfp4`)

### Forward ABBA (`df2`)

| Workload | `c` | Stream A (`85d2c8607e`) | Stream B (B-Q6K) | Stream Δ | E2E A | E2E B | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 111.95 | 124.60 | **+11.30%** | 45.58 | 47.54 | +4.31% |
| prose | 4 | 49.33 | 44.12 | -10.55% *(unstable)* | 58.07 | 57.34 | -1.26% |
| prose | 8 | 31.10 | 32.30 | +3.84% | 59.53 | 61.43 | +3.19% |
| code | 1 | 96.72 | 98.85 | **+2.21%** | 44.01 | 44.31 | +0.69% |
| code | 4 | 48.66 | 47.95 | -1.48% *(unstable)* | 56.28 | 57.45 | +2.09% |
| code | 8 | 33.50 | 34.05 | +1.64% | 61.20 | 62.41 | +1.96% |
| conv | 1 | 123.25 | 103.06 | **-16.38%** | 48.16 | 45.01 | **-6.53%** |
| conv | 4 | 45.78 | 50.35 | +9.97% *(unstable)* | 55.35 | 57.12 | +3.19% |
| conv | 8 | 31.45 | 31.89 | +1.38% | 60.32 | 61.05 | +1.22% |

### Reversed-Order Retry (`df2r`)

| Workload | `c` | Stream A (`85d2c8607e`) | Stream B (B-Q6K) | Stream Δ | E2E A | E2E B | E2E Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 | 111.61 | 124.38 | **+11.44%** | 45.77 | 47.78 | +4.41% |
| prose | 4 | 46.41 | 44.75 | -3.56% *(unstable)* | 58.47 | 57.72 | -1.30% |
| prose | 8 | 31.98 | 32.17 | +0.61% | 61.63 | 61.66 | +0.04% |
| code | 1 | 96.22 | 98.80 | **+2.68%** | 44.08 | 44.61 | +1.20% |
| code | 4 | 49.56 | 46.43 | -6.32% *(unstable)* | 57.39 | 57.12 | -0.47% |
| code | 8 | 33.92 | 33.91 | -0.03% | 62.81 | 62.66 | -0.25% |
| conv | 1 | 123.28 | 103.20 | **-16.29%** | 48.47 | 45.28 | **-6.58%** |
| conv | 4 | 49.89 | 49.91 | +0.04% *(unstable)* | 56.80 | 57.28 | +0.85% |
| conv | 8 | 32.17 | 31.97 | -0.62% | 61.43 | 61.36 | -0.12% |

## Caveats & Notes

- **`conv c=1` note:** in this 2-prompt `--profile iterate` run, `conv c=1` measured `-16.38%` stream / `-6.53%` E2E (`-16.29%` / `-6.58%` on reversed retry) due to lower draft acceptance on prompt #1 (`52%` -> `37%`), while prompt #2 matched baseline. Full `sm_120` qualification runs were pack-neutral or positive on `conv` (`+2.86%` stream on RTX PRO 4500, `+3.05%` E2E on RTX PRO 6000), so this 2-prompt `iterate` delta is not treated as a headline regression.
- **`c=4` instability:** `c=4` cells (`prose`, `code`, `conv`) shifted substantially between the forward ABBA and reversed retry and are low-confidence under `--profile iterate`.
- **Clock note:** unlike the earlier `8554b537` legacy-pack `aktor-verify` receipt (which ran with a `2,200 MHz` GPU clock limit via `nvidia-smi -lgc`), no `2,200 MHz` GPU clock limit was configured on this run (`board.csv` peak `2,190 MHz`).
- **Why `qwen4-nvfp4-gb10` was re-pinned to `cea5baa9`:** running Pack B-Q6K with the bundled `dflash2-nvfp4` drafter on `cea5baa9` resolved the earlier `code c=1` slowdown seen when `8554b537` fell back to the external BF16 `--dflash2` drafter (`+2.21%` / `+2.68%` here).
