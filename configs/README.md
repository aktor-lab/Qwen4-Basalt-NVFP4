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

Pinned-revision configs above record the engine revision and pack they were measured on. Current pins (`b0f65f3f` on PRO 4000–5000, `39f8290b` on PRO 6000, `e5b12041` on RTX 5090, `81ec9cc45` on DGX Spark GB10 — adding selectively ported upstream `jesdga95/basalt` `631600e4`/`9e0ab9b1`/`641cb6f0` opt-in `--kv nvfp4` TC `verify_attn` + 1-exchange FWHT-256 + early Q-proj on top of `1ed0b204` load-time PEFT `--lora` support, default `--kv int8` and `--kv q4_0` 100% bit-exact `KL = 0.0`, [NVFP4 `verify_attn` receipt](../receipts/gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md), [LoRA receipt](../receipts/blackwell-basalt-load-time-lora-20261211/README.md), while preserving `5095a549d` opt-in Tier-B1 prefill flags, `278683867` Q6_K dequant + `gdn_prompt(sm_121)` 3-CTA tiling + hybrid suffix drafter ON by default, RC5 `48f559942` + Windows `fseek64` + opt-in `fp16_scaled`/`fp8_scaled`, verified by Lasse `Maxrio9` and Niklas Lenz `Nipale-ai`) run on bundled-DF2 Pack B-Q6K or `85d2c8607e` without `--dflash2 <dir>` (`tools/start.sh --tier spark` stays exact FP32 `OFF=0` with `--kv int8` by default and passes explicit `--drafter dflash2-nvfp4`; keep `--dflash2 <dir>` for the legacy `4c3f4dbf3b` pack and 16 GB (`b1221a49`) `--mode dflash2`).

### Optional Flagged Fast (Measured KL) — DGX Spark GB10 (Prefill B1 & GDN State B2/B2_EXT, Never Default)

On `qwen4-nvfp4-gb10` (`81ec9cc458bffc592c6214ceb98129dfc5473ea0`, atop `1ed0b204991c2f5a1d1fc5d48c487e6f830e6ea5` / `5095a549dcfc5fe48dca1007cbb0fe7689bc7b4e`), the default `tools/start.sh --tier spark` path stays 100% exact FP32 `OFF=0` with `--kv int8` (`KL = 0.0` vs previous pins, `+0.82%` ABBA vs `1ed0b204`, `128.2 / 107.5 tok/s` prose/code `c=1` on RC5 `48f559942`). All opt-in flags below were qualified at a **`2,200 MHz` GPU clock limit** (`nvidia-smi -lgc 300,2200`, **not stock clocks**):

- **Opt-in NVFP4 KV Tensor-Core `verify_attn` (`--kv nvfp4`, single-slot `c=1` only):** selectively ported from `jesdga95/basalt` (`631600e4`, `9e0ab9b1`, `641cb6f0`), delivering `code +3.01%`, `conv +20.50%`, and `structured +27.48%` at `2,200 MHz` cap with NIAH (`4,216` tok) & soak (`256/256`) PASS and paired quality vs `--kv fp16` matching or improving on `1ed0b204`. Known limitation: use default `--kv int8` for `c=8`/`c=64` multi-slot batch windows ([receipt](../receipts/gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md)).

- **`-- --exp prefill_p2=1` (Tier-B1 fast-lossy prefill, default `OFF=0`, refused under `--deterministic-parity` with `rc=2`, [receipt](../receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)):**
  - **Speed (cold prefill vs `278683867`):** `4K` `3,365.2 -> 4,500.4 tok/s` (**`+33.73%`**), `8K` `3,763.2 -> 4,900.9 tok/s` (**`+30.23%`**), `32K` `3,902.0 -> 4,484.5 tok/s` (**`+14.93%`**).
  - **Measured B1 KL:** full-vocab `upper95_kl = 0.000020 nats` (`<= 0.01`), `PPL = 1.00001` (`<= 1.015`), `100.00%` top-1 match.
- **`-- --exp prefill_l2_strip=1` (Tier-B1 `Tc=128` L2-resident HC strip prefill, default `OFF=0`, refused under `--deterministic-parity` with `rc=2`, [receipt](../receipts/gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)):**
  - **Speed (cold prefill vs `278683867`):** `4K` `3,365.2 -> 3,466.2 tok/s` (**`+3.00%`**), `8K` `3,763.2 -> 3,836.7 tok/s` (**`+1.95%`**).
  - **Measured B1 KL:** full-vocab `max_kl = 0.005784 <= 0.01`, `max_ppl = 1.001027 <= 1.015`, `100.00%` top-1 match.

- **`-- --exp gdn_state_dtype=fp16_scaled` (B2, `c>=8` batched serving only; active-median `2,177.0 MHz`, [receipt](../receipts/gb10-fp16-scaled-gdn-optin-20261207/RESULTS.md)):**
  - **Speed (`c=8` 8K stream):** `prose +5.27%`, `code +8.17%`, `conv +11.43%`, `structured +10.29%` (E2E `+1.97%`).
  - **Speed (`c=64` 2K stream):** `prose +21.76%`, `code +23.66%`, `conv +23.90%`, `structured +21.94%` (E2E `+4.77%`, `151.7–155.7 tok/s`).
  - **Measured B2 KL & stability:** primary `mean KL 0.0160 / upper95 0.0212 <= 0.03`, `PPL 1.0110 / upper95 1.0204 <= 1.05`, worst slices `prose KL up95 0.0279` / `conv PPL up95 1.0316`, `structured 0.00007` B1 (`100%` top-1); `12/12` 32K/128K retrieval and `111/111` 900 s `c=8` 32K soak (`333/333` needles, `+2.42%` drift).
  - **`c=1` caveat:** regresses `c=1` DF2 `code` by **`-5.96%`** — strictly opt-in for `c>=8` batched serving only, never default.
- **`-- --exp gdn_state_dtype=fp8_scaled` (B2_EXT, high-concurrency `c>=64` fast-lossy only; active-median `2,171.0–2,177.0 MHz`, [receipt](../receipts/gb10-fp8-scaled-gdn-optin-20261208/RESULTS.md)):**
  - **Speed (`c=64` 2K stream, target regime):** `prose +31.73%`, `code +33.71%`, `conv +33.20%`, `structured +31.83%` (`+32.88%` `pcc` mean; E2E `+7.60%`, `153.8–157.9` vs `142.6–146.7 tok/s`; vs `fp16_scaled`: `+7.91%` stream / `+2.39%` E2E / `-900 MiB`). Context `c=32` 2K: `+26.58%` stream / `+7.30%` E2E.
  - **Measured B2_EXT KL & stability:** primary `mean KL 0.026234 / upper95 0.036774 <= 0.05`, `PPL 1.030196 / upper95 1.045043 <= 1.05` (`95.70%` top-1); `conv` (`upper95 PPL 1.049255`), `code` (`upper95 PPL 1.005653`), and `structured` (`100.00%` top-1) PASS; **`prose_long` caveat: `prose_long` stream PPL is `1.0580` (`upper95 PPL 1.057969 > 1.05`)**. `12/12` 32K/128K retrieval and `384/384` 300 s `c=64` 2K soak (`1,152/1,152` needles, `+1.54%` drift).
  - **`c>=64` scope caveat:** trails `fp16_scaled` at `c=8` (`-0.84%`) and regresses `c=1` `prose` by **`-20.84%`** vs `fp32` — strictly opt-in for `c>=64` only, never default.
