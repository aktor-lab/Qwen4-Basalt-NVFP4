# Internal run — DGX Spark GB10, public README setup, RC3 GB10 stack `829a9755` (2026-12-05)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

**Authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.

A repeat of the internal run README-setup run (`receipts/gb10-readme-setup-cea5baa9-20261205/`) with one intended change: the engine is the RC3 GB10 stack `829a9755` (KEEP) instead of public `cea5baa9`. Same box (DGX Spark #2), same legacy pack file, same external RadixArk DFlash2 drafter files, same pinned expert profile, identical `basalt serve` argv, stock clocks, nothing else on the GPU. Measured with public aktor-verify **0.1.6** (internal run used 0.1.5), 1 request, 8K, README Step 6 command with `--weights`. Nothing was tuned.

## Engine identity

The run used lab commit `829a9755c1dc63b5d10a69054839212c72e9118a` (`private lab engine`). Public `Maxrio9/basalt` `qwen4-nvfp4-gb10` carries the same engine as one commit, `8554b537fb1510ceefce948373e3e0274e33bddb` (parent `cea5baa9`). The two are tree-identical: `git rev-parse <commit>^{tree}` gives `2e427e48c291eb23c39774bb3e991959a6d867d6` for both, and `git diff 829a9755 8554b537` is empty (checked read-only on DGX Spark #2 after fetching `qwen4-nvfp4-gb10`, whose tip is `8554b537`). The result in this receipt therefore applies to public `8554b537`. The card names `829a9755` because `--engine-version` was taken from the lab checkout.

## Result

| Field | `829a9755` (this run, aktor-verify 0.1.6) | `cea5baa9` (aktor-verify 0.1.5) | Δ |
|---|---|---|---|
| aktor-verify exit code | **0** (expected range `ok`) | 0 | |
| Decode, code (median of 3) | **99.72 tok/s** (100.11 / 99.61 / 99.72) | 93.66 (93.68 / 93.08 / 93.66) | **+6.5%** |
| Decode, prose (median of 3) | **119.80 tok/s** (119.84 / 119.80 / 119.43) | 113.97 (113.97 / 115.36 / 113.80) | **+5.1%** |
| Prefill, 8K (8,192 prompt tokens, cold) | **3,963.3 tok/s** | 3,953.3 | +0.3% |
| First token, 8K | **2.067 s** | 2.072 s | −0.2% |
| Sanity | **8/8 pass** | 8/8 | |
| Weights | **verified**, sha256 `1352133c…e41d625` | verified, same | |
| Peak system memory (unified) | 54.26 GiB | 54.14 GiB | |
| GB10 power (partial sensor, aktor) | peak 42.2 W, mean 35.2 W | peak 42.4 W, mean 35.5 W | |
| vs Aktor Lab reference (card line) | **106%** (reference now = the #338 run, code 93.66) | 84% (old reference 111.8, aktor 0.1.4) | |
| Manifest floors (GB10) | decode ≥ 74.9, prose ≥ 91.2, prefill ≥ 3,163: all met | decode ≥ 89.4, prose ≥ 90.4, prefill ≥ 3,148: all met | |
| aktor receipt id | `2b3c9478` (integrity sha256 `2b3c94784df1d1c75131427e4194def306023548f516309e7cc6186d88bc7571`) | `cba57972` | |

Against the old reference/floors that internal run was scored on (111.8 tok/s; 89.4 / 90.4 / 3,148) this run would read 89% and still meet every floor.

**Warnings:** aktor-verify `engine version differs: recipe declares 'cea5baa9', server/flag reports '829a9755'`. This is expected and correct: the public manifest pins `cea5baa9`, and README Step 6 now passes `--engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)"`, so aktor compares commits and flags the RC3 stack (card: `ENGINE DIFFERS FROM RECIPE`, `deviations: engine.version`). Server log: `the device-planned MoE tail is off: every expert is resident` (expected at 10,240 slots, same as #338) and 6× `max tokens reached while thinking` (aktor's 256-token decode requests, same as #338). No other warnings.

## What differs from internal run (besides the engine)

1. **aktor-verify 0.1.5 → 0.1.6** (`v0.1.6` → `f40a2740`). The public README Step 6 now uses 0.1.6.
2. **Recipe checkout:** public `Qwen4-Basalt-NVFP4` @ `b843b2a5` (current public main, the commit that moved the Verify commands to 0.1.6) instead of `9a2e4b14`. Consequences: `aktor.json` (sha256 `a0086016…6f88a2`) now carries the DGX Spark reference = the #338 run (code 93.66 / prose 113.97 / prefill 3,953.3 / TTFT 2.072, `cea5baa9`) and floors at 80% of it, so the "% of reference" line is directly "vs cea5baa9 on the README setup". `tools/start.sh` (sha256 `cc2c7f4e…a7b365`) now absolutises `--dflash2`; with the absolute path passed here the resolved argv is **byte-identical** to #338 apart from the workspace directory name (`argv_dryrun.txt`).
3. **`--engine-version 829a9755`** is passed (new README Step 6 form), so the card names the commit instead of `basalt 0.6.2`.

## Exact setup

| Item | Value |
|---|---|
| Host | DGX Spark GB10 (`DGX Spark #2`), 121 GiB unified, Ubuntu 24.04.5, kernel 7.0.0-1019-nvidia, driver 595.99.02, CUDA 13.0.88 |
| GPU state | nothing else on the GPU (`nvidia-smi --query-compute-apps` empty before start and after stop: `gpu_apps_pre.txt`, `gpu_apps_post.txt`) |
| Clocks | 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), set by a systemd unit (the earlier wording "stock: no application/locked clocks" predates the lock check and is wrong; `Applications Clocks Setting: Not Active`); power limit `N/A` (not exposed on GB10); max graphics clock 3,003 MHz; observed **2,184–2,190 MHz** (P0) across all 111 one-second samples covering the whole aktor run (`gpu_samples.csv`) |
| Engine | `private lab engine` `release/qwen4-rc3-gb10-stack-on-cea5baa9` @ `829a9755c1dc63b5d10a69054839212c72e9118a` (= `cea5baa9` + `cherry-pick -x 23f161be` + `cherry-pick -x 736b4dec`; `git rev-parse HEAD` checked, clean tree), `basalt v0.6.2` |
| Engine binary sha256 | **`4635b5a5e0dbac0d381c322b749b928b958874d9cfcc1952b6c2ecab8cbab43a`** (183,700,624 B; sm_121a, nvcc 13.0.88, GNU 13.3.0, `BASALT_MODELS=qwen4exp`, Release; built on DGX Spark #2 with `tools/basalt_build.sh`) |
| Python deps | the #338 README Step 3 venv (Python 3.12.3); `requirements.txt` and `serve/` are unchanged between `cea5baa9` and `829a9755` |
| Pack | `jesdga/Qwen4-35B-A3B-Basalt` @ `4c3f4dbf3b`, `Qwen4-35B-A3B-NVFP4.basalt`, the copy internal run downloaded on DGX Spark #2; **45,373,384,493 B**, sha256 **`1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`** (full `sha256sum` before start, and again by aktor `--weights`) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2`, the #338 download, passed as an absolute path; `model.safetensors` 790,326,352 B sha256 `50dd263e…b7ad3dc9d`, `config.json` sha256 `62812584…6e0c07e96a0801f` |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof` from public recipe `b843b2a5`, **40,980 B**, sha256 **`2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`**; this exact file is the one the server loaded (`expert-profile=…/Qwen4-Basalt-NVFP4/configs/profiles/qwen4exp-40x256.prof` in `server.log`). Not `ac2ea854`. |
| aktor-verify | 0.1.6 (`git+https://github.com/aktor-lab/aktor-verify@v0.1.6` → `f40a2740`) |

All hashes: `hashes.txt`.

Launcher (`start.sh --dry-run` output, `argv_dryrun.txt`):

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./basalt/bin/basalt serve --model ./models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8080 --gpu 0 --ple-io mapped --expert-cache 10240 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --max-context 8704 --max-running 8 --expert-profile <workspace>/Qwen4-Basalt-NVFP4/configs/profiles/qwen4exp-40x256.prof --spec 8 --dflash2 <workspace>/models/RadixArk--Qwen4-35B-A3B-Dflash2 --exp q80p_2048=1
```

started as `tools/start.sh --tier spark --basalt-bin ./basalt/bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --dflash2 <workspace>/models/RadixArk--Qwen4-35B-A3B-Dflash2 --host 127.0.0.1 --port 8080`. Load: 19.4 GiB (cuda0 18.9 GiB, ram 0.5 GiB) in 5.1 s, 8 slots × 8,704.

Verify (README Step 6):

```
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify --url http://127.0.0.1:8080/v1 --recipe ./Qwen4-Basalt-NVFP4/aktor.json --weights ./models/Qwen4-35B-A3B-NVFP4.basalt --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
```

Smoke test (README Step 5 prompt, `max_tokens` 512): 417 tokens, 95.2 tok/s server-reported, `finish_reason=stop`, 103/224 drafts accepted (`smoke.json`).

## Build note

The internal run CAS entry `ac20f9e8…` is no longer present in DGX Spark #2's `<cas>` (nor on DGX Spark #1), and Niklas's `DGX Spark #6` was unreachable, so `829a9755` was rebuilt on DGX Spark #2 with `tools/basalt_build.sh` (CPU only, under memguard). The binary has the same size as `ac20f9e8` (183,700,624 B) and identical Tier-0 totals (8,233 kernels; spill stores 37,020, loads 83,112, stack 20,448 B; max SMEM 48,128 B: `build/ptxas_gate_summary.json`), but a different sha256 because the build embeds source paths (`../wt-829a9755/src/...`). As in internal run, the absolute Tier-0 gate fails on pre-existing sampler/mmq/wgemm spills, so `basalt_build.sh` did not stage the binary into CAS; it was used from the build tree.

## Files

- `aktor/receipt.json`, `aktor/receipt.png`: the sealed aktor-verify receipt, unmodified (also at `gb10-n2:~/run/aktor-receipt-2026-12-05-2b3c9478/`)
- `aktor_stdout.txt`, `aktor_version.txt`, `aktor_rc.txt`: aktor-verify console output, version and exit code
- `argv_dryrun.txt`: resolved launcher argv; `server.log`: measured server; `smoke.json`; `models.json`
- `hashes.txt`: binary, profile, drafter, `aktor.json`, `start.sh`, pack
- `engine_commit.txt`, `engine_status.txt` (empty = clean), `recipe_commit.txt`
- `clocks_pre.txt`, `clocks_post.txt`: `nvidia-smi -q -d CLOCK,POWER,PERFORMANCE`; `gpu_samples.csv`: 1 Hz clocks/power for the whole aktor run
- `nvsmi_pre.txt`, `nvsmi_loaded.txt`, `gpu_apps_pre.txt`, `gpu_apps_post.txt`, `free_pre.txt`, `host.txt`
- `build/ptxas_gate_summary.json`
