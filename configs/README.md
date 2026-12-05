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
- [rtx5090-32gb-rc2-auto-df2-d3ddafb4.toml](rtx5090-32gb-rc2-auto-df2-d3ddafb4.toml) — RTX 5090 32 GB, Unified RC2 + auto-default `dflash2-nvfp4` `d3ddafb4` on the bundled-DF2 pack `85d2c8607e` (official cold `community-1`: 877.4 tok/s default flags / 901.5 decode-only vs upstream `main` 791.3 / 789.2, `3,840/3,840` bit-exact; by Lasse `Maxrio9` / `@lasse_ai` and Niklas Lenz `Nipale-ai` / `@niklaslenz_ai`). [Item #244](../receipts/rtx5090-item244-rc2-auto-df2-default-vs-main-85d2c860-20261205/RESULTS.md) · [Item #234](../receipts/rtx5090-item234-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)

Pinned-revision configs above record the engine revision and pack they were measured on. Since `d3ddafb4`, every `sm_120` tier also runs on the bundled-DF2 pack `85d2c8607e`: drop `--dflash2 <dir>` there (auto `dflash2-nvfp4`, bit-exact) and keep it for the legacy `4c3f4dbf3b` pack and for DGX Spark GB10 (`817913cb`).
