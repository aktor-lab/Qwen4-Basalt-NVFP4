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
- [rtx5090-32gb-rc3-96d5198d.toml](rtx5090-32gb-rc3-96d5198d.toml) — RTX 5090 32 GB only, RC3 sm_120 stack `96d5198d` (branch `qwen4-nvfp4-rtx5090`) with `tools/start.sh --tier 32gb-5090`, pack `85d2c8607e`, profile `2a49b086`, power limit 450 W (default 600 W). Against `d3ddafb4`, with drafts: `+2.0` to `+3.0%` at one request and `+6.3` to `+8.7%` per stream at eight requests (prose / code / conv / structured reported separately); plain unchanged. By Lasse `Maxrio9` / `@lasse_ai` and Niklas Lenz `Nipale-ai` / `@niklaslenz_ai`; Callita pair by CallitaCrushes (MIT). [receipt](../receipts/sm120-rc3-stack-on-d3ddafb4-96d5198d-20261205/RESULTS.md)
- [rtx5090-32gb-rc2-auto-df2-d3ddafb4.toml](rtx5090-32gb-rc2-auto-df2-d3ddafb4.toml) — RTX 5090 32 GB, Unified RC2 + auto-default `dflash2-nvfp4` `d3ddafb4` on the bundled-DF2 pack `85d2c8607e` (`basalt-bench --community`, cold `community-1`, engine args `--gpu 0 --max-context 66661 --kv int8`, stock clocks, power limit 450 W (default 600 W): prose 454.2 / conv 531.2 / struct 1,190.9 tok/s vs upstream `main` 407.6 / 502.1 / 1,035.4 with default flags; struct-weighted composite 877.4 vs 791.3, not a headline and not the `--tier 32gb-5090` launch; `3,840/3,840` bit-exact; by Lasse `Maxrio9` / `@lasse_ai` and Niklas Lenz `Nipale-ai` / `@niklaslenz_ai`). [receipt](../receipts/rtx5090-rc2-auto-df2-default-vs-main-85d2c860-20261205/RESULTS.md) · [receipt](../receipts/rtx5090-community1-rc2-vs-main-85d2c860-20261205/RESULTS.md)

Pinned-revision configs above record the engine revision and pack they were measured on. Current pins (`27d7d9038` on PRO 4000–5000, RC5 `a012d6df` on PRO 6000, RC3 `63b439c9` on RTX 5090, RC4 `7847797f0` on DGX Spark GB10) run on bundled-DF2 Pack B-Q6K or `85d2c8607e` without `--dflash2 <dir>` (`tools/start.sh --tier spark` passes explicit `--drafter dflash2-nvfp4`); keep `--dflash2 <dir>` for the legacy `4c3f4dbf3b` pack and 16 GB (`ea100a1e`) `--mode dflash2`.
