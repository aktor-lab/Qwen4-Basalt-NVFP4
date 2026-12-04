# Launcher & Verification Tools

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- [`start.sh`](start.sh) — Clean per-tier launcher supporting `--tier 16gb|32gb-5090|32gb-pro4500|96gb|spark`, `--mode dflash2|mtp|plain`, `--context`, `--max-running`, and `--dry-run`.

## Quick Example

```bash
# Preview the exact resolved launch command without starting the server
./tools/start.sh --tier 32gb-5090 \
  --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --dflash2 /path/to/RadixArk--Qwen4-35B-A3B-Dflash2 \
  --dry-run
```

For OpenAI-compatible HTTP serving via Basalt's `serve.server`, always pass `--answer-room 0` when benchmarking 400-token reasoning completions so `--answer-room auto` does not trigger a mid-stream re-prefill.
