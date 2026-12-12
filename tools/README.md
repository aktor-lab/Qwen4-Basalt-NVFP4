# Launcher & Verification Tools

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- [`start.sh`](start.sh) — Clean per-tier launcher supporting `--tier 16gb|32gb-5090|32gb-pro4500|96gb|spark`, `--mode dflash2|mtp|plain`, `--context`, `--max-running`, `--lora omp|hermes|<owner/repo>|<dir>[:scale]` (default: off), and `--dry-run`.
- [`lora_resolve.py`](lora_resolve.py) — Preset, cache, and Hugging Face PEFT LoRA resolver (`adapter_config.json` + `adapter_model.safetensors`, default off; opt-in experimental presets `omp` by `wolfiesch` and `hermes` by `harness-hub`).

## Quick Example

```bash
# Preview the exact resolved launch command without starting the server (default: no LoRA)
./tools/start.sh --tier 32gb-5090 \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dry-run

# Opt-in experimental harness LoRA presets (requires a load-time --lora Basalt binary; default off):
#   omp:    wolfiesch/Qwen4-35B-A3B-omp-v3-lora (by wolfiesch; +16.67 pp accuracy lift, 2.02x speedup inside OMP)
#   hermes: harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview (by harness-hub; Hermes Agent adaptation / latency reduction)
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --lora omp --dry-run
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --lora omp:0.8 --dry-run
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --lora hermes --dry-run
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --lora /path/to/peft-lora --dry-run
```

Pack handling: `start.sh` identifies the pack by exact size (override with `--pack-kind bundled|legacy|custom`). With a bundled-DF2 pack — default Pack B-Q6K (`abb82cb5`, `46,176,596,756` B) or documented alternative `85d2c8607e` (`46,176,601,478` B, reused without re-downloading 46 GB) — `32gb-5090`, `32gb-pro4500`, and `96gb` omit `--dflash2` because the pinned engine auto-selects `dflash2-nvfp4` (`0c1d4d027` on the RTX 5090, `fd3d2da61` on PRO 6000 with `prefill_p1=1` enabled in `dflash2` and `plain` modes, `5a3210f2c` on PRO 4000–5000), and `--tier spark` (pinned `2564611b5`) passes `--spec 8 --drafter dflash2-nvfp4` (an explicit `--dflash2 <dir>` override still works). `start.sh` runs the binary you pass; `scripts/install.sh` builds the engine pinned for your card. On `--tier 16gb` (pinned `2d37ba027`, no auto-default) `--mode dflash2` stops with an error unless you pass `--dflash2 <dir>` (or `QWEN4_DFLASH2`); the default MTP mode needs no drafter. With the legacy `4c3f4dbf3b` pack it reuses the pack (zero 46 GB re-download), finds `RadixArk--Qwen4-35B-A3B-Dflash2` next to the pack or in the HF cache, and passes `--dflash2 <dir>` (including on `--tier spark`). `--mode mtp` passes `--drafter mtp` explicitly on `sm_120`, so a bundled pack does not switch MTP recipes to a DFlash2 drafter.

For OpenAI-compatible HTTP serving via Basalt's `serve.server`, always pass `--answer-room 0` when benchmarking 400-token reasoning completions so `--answer-room auto` does not trigger a mid-stream re-prefill.

Load-time `--lora` requires a Basalt binary compiled with load-time `--lora` merge support; `start.sh` checks `basalt --list-flags` before launching and exits with an actionable error if the binary lacks `--lora`.
