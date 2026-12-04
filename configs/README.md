# Per-Card Basalt NVFP4 Configs

Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) verified the RTX PRO 4500 launch preset. [Workstation results](../receipts/rtx-pro-4500-32gb.md)

Card profiles

- `16gb.toml` — 16 GB consumer Blackwell (`>= 128K` context target)
- `24gb.toml` — 24 GB GPU (`>= 256K` context target)
- `32gb.toml` — 32 GB consumer Blackwell (RTX 5090, `>= 512K` context target)
- [32gb-rtx-pro-4500.sh](32gb-rtx-pro-4500.sh) — 32 GB RTX PRO 4500, 32K default. The 512K tier target remains open.
- `96gb.toml` — 96 GB RTX PRO 6000 (`>= 512K` context target)
- `spark.toml` — DGX Spark `sm_121` Arm64 preset
- [rtxpro6000-96gb-rc1-unified-4e74c440.toml](rtxpro6000-96gb-rc1-unified-4e74c440.toml) — RTX PRO 6000 96 GB, Qwen4 RC1 Unified `4e74c440` (Tier-3 qualified on official `#1263` pack, by Lasse `Maxrio9` / `@lasse_ai` and Niklas Lenz `Nipale-ai` / `@niklaslenz_ai`). [Receipt](../receipts/rtxpro6000-rc1-unified-4e74c440-20261204/RESULTS.md)
