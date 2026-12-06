# Internal run — DGX Spark GB10, public README setup, Basalt `cea5baa9` (2026-12-05)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

**Authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`), equal co-authors.

One Basalt run on a DGX Spark with exactly the public README GB10 row (`qwen4-nvfp4-gb10` @ `cea5baa9`, `--tier spark`, legacy pack `4c3f4dbf3b`, external RadixArk DFlash2, pinned expert profile), measured with public aktor-verify 0.1.5, 1 request, 8K, using the README Step 6 command with `--weights`. Nothing was tuned.

## Result

| Field | Value |
|---|---|
| aktor-verify exit code | **0** (expected range `ok` for the GB10 manifest row) |
| Decode, code (median of 3) | **93.66 tok/s** (runs 93.68 / 93.08 / 93.66) |
| Decode, prose (median of 3) | **113.97 tok/s** (runs 113.97 / 115.36 / 113.80) |
| Prefill, 8K (8,192 prompt tokens, cold) | **3,953.3 tok/s** |
| First token, 8K | **2.072 s** |
| Sanity | **8/8 pass** |
| Weights | **verified**, sha256 `1352133c…e41d625` (45,373,384,493 B) |
| Peak system memory (unified) | 54.14 GiB |
| GB10 power (partial sensor) | peak 42.4 W, mean 35.5 W |
| vs Aktor Lab reference (DGX Spark, 111.8 tok/s, aktor-verify 0.1.4) | 84% |
| Manifest floors (GB10) | decode >= 89.4, prose >= 90.4, prefill >= 3,148: all met |
| aktor receipt id | `cba57972` (integrity sha256 `cba5797242fa4f0786caa7009689d985ea262d28eb522e9ce00765600ad294ec`) |

**Warnings:** aktor-verify `engine version differs: recipe declares 'cea5baa9', server/flag reports 'basalt 0.6.2'` (the server's `/props` reports the semver, not the commit; the card shows `ENGINE DIFFERS FROM RECIPE`). Server log: `the device-planned MoE tail is off: every expert is resident` (expected at 10,240 slots).

## README setup finding: the Quick-start launch with a relative `--dflash2` fails

README Step 5 (and the `start.sh` default) passes `--dflash2 ./models/RadixArk--Qwen4-35B-A3B-Dflash2`. `basalt serve` resolves `--model` to an absolute path but then changes directory to the basalt install root before starting `python -m serve.server`, so the relative drafter path no longer resolves:

```
[server] error: qwen4exp dflash2: cannot open ./models/RadixArk--Qwen4-35B-A3B-Dflash2/config.json (92132 MiB of 124608 MiB VRAM free on this GPU)
```

(`server_attempt1_relative_df2.log`). The measured run passes the same drafter directory as an absolute path, as the README's GB10 manual block (section 4, `--dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2`) writes it; every other flag is the unchanged `start.sh --tier spark` output. Fix candidates (not applied here): make `start.sh` absolutise `--dflash2` / the auto-discovered drafter dir, or have `basalt serve` absolutise `--dflash2` like `--model`.

Also: `basalt serve` needs the basalt source tree around the binary (it runs `python -m serve.server` from the install root) and the README Step 3 venv; a bare binary fails with `No module named 'serve'`.

## Exact setup

| Item | Value |
|---|---|
| Host | DGX Spark GB10, 121 GiB unified, Ubuntu 24.04.5, kernel 7.0.0-1019-nvidia, driver 595.99.02, CUDA 13.0.88 |
| GPU state | nothing else on the GPU (`nvidia-smi --query-compute-apps` empty before start and after stop) |
| Clocks | 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), set by a systemd unit (the earlier wording "stock: no application/locked clocks" predates the lock check and is wrong; `Applications Clocks Setting: Not Active`); power limit `N/A` (not exposed on GB10); max graphics clock 3,003 MHz; observed 2,177–2,190 MHz during the run (P0) |
| Engine | `Maxrio9/basalt` `qwen4-nvfp4-gb10` @ `cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72` (`git rev-parse HEAD` checked), `bin/basalt` = sm_121a CAS build of that commit, `basalt v0.6.2` |
| Engine binary sha256 | `c891d264a27ab19a57ef451edd23341827ecb7f21333f5dcb55ad239adcb77c4` (182,624,192 B; nvcc 13.0.88, `-gencode arch=compute_121a,code=sm_121a`) |
| Python deps | fresh venv, `pip install -r requirements.txt huggingface_hub` (Python 3.12.3) |
| Pack | `jesdga/Qwen4-35B-A3B-Basalt` @ `4c3f4dbf3b`, `Qwen4-35B-A3B-NVFP4.basalt`, freshly downloaded with `hf download … --revision 4c3f4dbf3b`; **45,373,384,493 B**, sha256 **`1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`** (full `sha256sum` checked before start) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2`, freshly downloaded to `./models/RadixArk--Qwen4-35B-A3B-Dflash2` (`model.safetensors` 790,326,352 B) |
| Expert profile | `configs/profiles/qwen4exp-40x256.prof` from the public recipe repo, **40,980 B**, sha256 **`2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`** |
| Recipe repo | public `Qwen4-Basalt-NVFP4` @ `9a2e4b14` (`aktor.json` sha256 `c4676fc5…57c9297`, identical to this repo; `tools/start.sh` differs from this repo by one comment line) |
| aktor-verify | 0.1.5 (`git+https://github.com/aktor-lab/aktor-verify@v0.1.5` → `7cb3e7b0`) |

Launcher (README Step 5, `--dry-run` output, `argv_dryrun.txt`):

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 ./basalt/bin/basalt serve --model ./models/Qwen4-35B-A3B-NVFP4.basalt --host 127.0.0.1 --port 8080 --gpu 0 --ple-io mapped --expert-cache 10240 --vram-elastic --adapt-swaps 0 --peer-adapt-swaps 0 --prompt-cache 0 --max-context 8704 --max-running 8 --expert-profile <workspace>/Qwen4-Basalt-NVFP4/configs/profiles/qwen4exp-40x256.prof --spec 8 --dflash2 <workspace>/models/RadixArk--Qwen4-35B-A3B-Dflash2 --exp q80p_2048=1
```

started as `tools/start.sh --tier spark --basalt-bin ./basalt/bin/basalt --model ./models/Qwen4-35B-A3B-NVFP4.basalt --dflash2 <workspace>/models/RadixArk--Qwen4-35B-A3B-Dflash2 --host 127.0.0.1 --port 8080`. These are the same flags as the README GB10 manual block (balanced default, `--max-running 8`, `--exp q80p_2048=1`). Load: 19.4 GiB (cuda0 18.9 GiB, ram 0.5 GiB) in 4.0 s, KV 1.9 GiB, 8 slots × 8,704.

Verify (README Step 6):

```
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.5 aktor-verify --url http://127.0.0.1:8080/v1 --recipe ./Qwen4-Basalt-NVFP4/aktor.json --weights ./models/Qwen4-35B-A3B-NVFP4.basalt --yes
```

Smoke test (README Step 5 prompt, `max_tokens` 512): 395 tokens, 99.9 tok/s server-reported, TTFT 0.2 s, `end=stop` (`smoke.json`).

## Files

- `aktor/receipt.json`, `aktor/receipt.png`: the sealed aktor-verify receipt, unmodified
- `aktor_stdout.txt`: aktor-verify console output
- `argv_dryrun.txt`: resolved launcher argv
- `server.log`: measured server; `server_attempt1_relative_df2.log`: the failed README-literal launch
- `clocks_pre.txt`, `clocks_post.txt`: `nvidia-smi -q -d CLOCK,POWER[,PERFORMANCE]`; `gpu_samples.csv`: 1 Hz clocks/power for the first ~75 s of the aktor run
- `smoke.json`, `host.txt`
