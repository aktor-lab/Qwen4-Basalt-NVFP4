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

Pinned-revision configs above record the engine revision and pack they were measured on. Current pins (`27d7d9038` on PRO 4000–5000, RC5 `a012d6df` on PRO 6000, RC3 `63b439c9` on RTX 5090, `95ece74e7` on DGX Spark GB10 — RC5 `48f559942` + Windows `fseek64` fix `a230e1794` + opt-in B2 `--exp gdn_state_dtype=fp16_scaled` for `c>=8` only, verified by Lasse `Maxrio9` and Niklas Lenz `Nipale-ai`) run on bundled-DF2 Pack B-Q6K or `85d2c8607e` without `--dflash2 <dir>` (`tools/start.sh --tier spark` stays exact FP32 by default and passes explicit `--drafter dflash2-nvfp4`; keep `--dflash2 <dir>` for the legacy `4c3f4dbf3b` pack and 16 GB (`ea100a1e`) `--mode dflash2`).

### Optional Flagged Fast (Measured KL) — DGX Spark GB10 (`--exp gdn_state_dtype=fp16_scaled`, `c>=8` Only)

On `qwen4-nvfp4-gb10` (`95ece74e7a1b17334ee373559fd5447961a04a38`), the default `tools/start.sh --tier spark` path stays 100% exact FP32 (`638/638` bit-exact vs RC5 `48f559942`, `128.2 / 107.5 tok/s` prose/code `c=1`). For **`c>=8` batched serving only**, appending `-- --exp gdn_state_dtype=fp16_scaled` enables opt-in B2 scaled-FP16 GDN state (qualified at a **`2,200 MHz` GPU clock limit** via `nvidia-smi -lgc 300,2200`, active-median `2,177.0 MHz`, not stock clocks; [receipt](../receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)):

- **Speed (`c=8` 8K stream):** `prose +5.27%`, `code +8.17%`, `conv +11.43%`, `structured +10.29%` (E2E `+1.97%`).
- **Speed (`c=64` 2K stream):** `prose +21.76%`, `code +23.66%`, `conv +23.90%`, `structured +21.94%` (E2E `+4.77%`, `151.7–155.7 tok/s`).
- **Measured B2 KL & stability:** primary `mean KL 0.0160 / upper95 0.0212 <= 0.03`, `PPL 1.0110 / upper95 1.0204 <= 1.05`, worst slices `prose KL up95 0.0279` / `conv PPL up95 1.0316`, `structured 0.00007` B1 (`100%` top-1); `12/12` 32K/128K retrieval and `111/111` 900 s `c=8` 32K soak (`333/333` needles, `+2.42%` drift).
- **`c=1` caveat:** regresses `c=1` DF2 `code` by **`-5.96%`** — strictly opt-in for `c>=8` batched serving only, never default.
