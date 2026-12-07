# Launcher & Verification Tools

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- [`start.sh`](start.sh) — Clean per-tier launcher supporting `--tier 16gb|32gb-5090|32gb-pro4500|96gb|spark`, `--mode dflash2|mtp|plain`, `--context`, `--max-running`, and `--dry-run`.

## Quick Example

```bash
# Preview the exact resolved launch command without starting the server
./tools/start.sh --tier 32gb-5090 \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dry-run
```

Pack handling: `start.sh` identifies the pack by exact size (override with `--pack-kind bundled|legacy|custom`). With the bundled-DF2 pack `85d2c8607e` on the `32gb-5090`, `32gb-pro4500` and `96gb` tiers it omits `--dflash2`, because the pinned engine auto-selects `dflash2-nvfp4` (RC3 `63b439c9` on the RTX 5090, Unified RC2 `d3ddafb4` on the other cards). `start.sh` runs the binary you pass; `scripts/install.sh` builds the engine pinned for your card. On `--tier 16gb` (pinned `6278d542`, no auto-default) `--mode dflash2` stops with an error unless you pass `--dflash2 <dir>` (or `QWEN4_DFLASH2`); the default MTP mode needs no drafter. With the legacy `4c3f4dbf3b` pack it reuses the pack (zero 46 GB re-download), finds `RadixArk--Qwen4-35B-A3B-Dflash2` next to the pack or in the HF cache, and passes `--dflash2 <dir>`. `--tier spark` (`8554b537`) always uses an external `--dflash2` directory. `--mode mtp` passes `--drafter mtp` explicitly on `sm_120`, so a bundled pack does not switch MTP recipes to a DFlash2 drafter.

For OpenAI-compatible HTTP serving via Basalt's `serve.server`, always pass `--answer-room 0` when benchmarking 400-token reasoning completions so `--answer-room auto` does not trigger a mid-stream re-prefill.
