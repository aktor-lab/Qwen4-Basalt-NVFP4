# Launcher & Verification Tools

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- [`start.sh`](start.sh) — Clean per-tier launcher supporting `--tier 16gb|32gb-5090|32gb-pro4500|96gb|spark`, `--mode dfly2|dflash2|mtp|plain`, `--dfly2-qsa <path>` (alias `--dfly2`), `--preset default|64k|speed|8k-speed`, `--expert-cache <N>`, `--context`, `--max-running`, `--lora omp|hermes|<owner/repo>|<dir>[:scale]` (default: off), optional `--looped` / `--loop-adapter <alesha-v3|owner/repo[:file]|path>` (`--loop-passes 1|2|3`, `--loop-cd-omega`, `--loop-cd-ref prev|first`, default: off), `--loopcd-mode off|wrap` (default: off), and `--dry-run`.
- [`lora_resolve.py`](lora_resolve.py) — Preset, cache, and Hugging Face PEFT LoRA resolver (`adapter_config.json` + `adapter_model.safetensors`, default off; opt-in experimental presets `omp` by `wolfiesch` and `hermes` by `harness-hub`).
- [`loop_resolve.py`](loop_resolve.py) — Preset, cache, integrity validator, and Hugging Face downloader for optional Looped Qwen4 checkpoints (default off; opt-in `alesha-v3` -> `sliderforthewin/Looped-Qwen4-35B-A3B` @ `1574631bdf25566d969a65292cc41234da4228c8`, MIT, `ckpt_best_alesha_v3.safetensors` + `ckpt_best_alesha_v3.json`) and Patch `0001` `--loopcd-mode wrap`.

## Quick Example

```bash
# Preview the exact resolved launch command without starting the server (default: no LoRA, no loop adapter)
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

# Opt-in experimental Track B Looped Qwen4 + Patch 0001 LoopCD wrap guard (default off):
#   alesha-v3: sliderforthewin/Looped-Qwen4-35B-A3B (MIT; T=2, omega=0.0 lifts AIME 2026 83.3% -> 90.0% at -18.1% completion tokens, 0.79x per-token rate, 77.3% DFlash2 acceptance)
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --looped --dry-run
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --looped --loopcd-mode wrap --dry-run
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --loopcd-mode wrap --dry-run
./tools/start.sh --tier 32gb-5090 --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --loop-adapter owner/repo:ckpt.safetensors --loop-passes 3 --dry-run
```

> [!WARNING]
> `--loop-cd-omega` defaults to `0.0` (`OFF`) because untrained non-zero `omega` regresses adversarial flaw-checking (`Proofs25`: `44% -> 24%` at `omega=0.15`), whereas `T=2 (omega=0.0)` lifts `AIME 2026` `83.3% -> 90.0%` at `-18.1%` completion tokens (`0.79x` per-token rate, `77.3%` DFlash2 acceptance).

Pack handling: `start.sh` identifies the pack by exact size (override with `--pack-kind bundled|legacy|custom`). With a bundled-DF2 pack — default Pack B-Q6K (`abb82cb5`, `46,176,596,756` B) or documented alternative `85d2c8607e` (`46,176,601,478` B, reused without re-downloading 46 GB) — `32gb-5090`, `32gb-pro4500`, and `96gb` omit `--dflash2` because the pinned engine auto-selects `dflash2-nvfp4` (`eee32b19b` on the RTX 5090, `7b4773dbe` on PRO 6000 with `prefill_p1=1` enabled in `dflash2` and `plain` modes, `7b1c97c15` on PRO 4000–5000), and `--tier spark` (pinned `98c56e3f8`) passes `--spec 8 --drafter dflash2-nvfp4` (an explicit `--dflash2 <dir>` override still works). All 5 tiers enable hybrid suffix drafter `--suffix-draft 3` by default (`--suffix-draft 0` opt-out). `start.sh` runs the binary you pass; `scripts/install.sh` builds the engine pinned for your card. On `--tier 16gb` (pinned `dfly2-qsa` `57a3318aa`), the default mode is `--mode dfly2` at `64K` context (`--max-context 65536`, `--expert-cache 6300`, `--checkpoint-pool-mib 0`, `<= 14,924 MiB <= 15,279 MiB`) with `--preset speed` (`--max-context 8704`, `--expert-cache 6875`, `<= 15,232 MiB`) for 8K peak throughput; `start.sh` auto-discovers the BF16 `aktor-lab/DFly2-QSA-Qwen4-35B-A3B` (`2e61637d692b`) checkpoint next to the pack or in the HF cache (or via `--dfly2-qsa` / `QWEN4_DFLY2`). Opt-in `--mode mtp`, `--mode dflash2` (with explicit `--dflash2 <dir>` or `QWEN4_DFLASH2`), and `--mode plain` remain available on `16gb`, and `--mode dfly2` is also available opt-in on all other tiers. With the legacy `4c3f4dbf3b` pack it reuses the pack (zero 46 GB re-download), finds `RadixArk--Qwen4-35B-A3B-Dflash2` next to the pack or in the HF cache, and passes `--dflash2 <dir>` (including on `--tier spark`). `--mode mtp` passes `--drafter mtp` explicitly on `sm_120`, so a bundled pack does not switch MTP recipes to a DFlash2 drafter.

For OpenAI-compatible HTTP serving via Basalt's `serve.server`, always pass `--answer-room 0` when benchmarking 400-token reasoning completions so `--answer-room auto` does not trigger a mid-stream re-prefill.

Capability & cache guards: Load-time `--lora` requires a Basalt binary compiled with load-time `--lora` merge support (`basalt --list-flags`). `--looped` / `--loop-adapter` requires a Basalt binary listing `--loop-adapter` and `--loop-passes` in `basalt --list-flags` (and `loop_resolve.py` validates non-empty binary `.safetensors` headers/payloads, rejects HTML error pages / Git LFS pointers, verifies the companion `.json` sidecar, and checks exact SHA-256 digests for `alesha-v3`: `ckpt_best_alesha_v3.safetensors` `81018c42c6306985eb6dbe535affc3f3954b86e3c8c95ea44101acef05478130` and `ckpt_best_alesha_v3.json` `a740d572cac82ce4b3f6e9fdbbdc339d77dbae97527adc29b222ba48a49f4de0`). `--loopcd-mode wrap` requires Patch `0001` support in `basalt serve --help` and runs standalone on unlooped base `Qwen4-35B-A3B` or paired alongside `--looped`. `ENGINE_PIN.json` remains untouched in Phase 1.

Upstream credits (Looped Qwen4 & LoopCD): `boernerpascal` & `woodsonl` (`jesdga95/basalt#1845`), `florian862-art` (`jesdga95/basalt#1427`), `ronald337k` (`ashhart/TensorFold#6324` & `#6582`), Jason Titus (`sliderforthewin/Looped-Qwen4-35B-A3B`, `jasontitus/loopedqwen`, MIT), Alexey (`@superalesha` / `alesha-pro/Looped-Qwen3.8-Flash-Next`), Apple (`arXiv:2610.02185`), and EMNLP 2026 (`arXiv:2609.24196`).
