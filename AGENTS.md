# Qwen4 NVFP4 Recipes (Basalt) — Agent Instructions

## Mandatory Equal Collaborator Attribution

**Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)** are equal co-authors and collaborators on all Qwen4 NVFP4 recipes, receipts, release notes, and Basalt engine work.

### Rules for All Future Edits, Receipts, and Releases

1. **Equal credit in all artifacts:** Credit both **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)** equally in `README.md`, recipe/model cards, benchmark receipts/tables (`RESULTS.md`), PR descriptions, release notes, and X milestone drafts.
2. **Symmetric `Co-authored-by:` commit trailers:**
   - Commits authored on Lasse's behalf must include:
     `Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>`
   - Commits authored on Niklas's behalf must include:
     `Co-authored-by: Maxrio9 <70799635+Maxrio9@users.noreply.github.com>`
3. **Clean-release separation:** Keep private quantization internals and calibration corpora out of this repository; only reproducible configs, checksums, pinned public engine references, and independently verified server receipts belong here.

## Autonomous Unattended Operation

- **Direct execution and push:** Agents must execute, commit (with the required `Co-authored-by:` trailer), and push directly to our four Qwen4 repos (`Maxrio9/basalt` `qwen4-nvfp4`, `Maxrio9/qwen4-nvfp4-recipes` `main`, `Maxrio9/TensorFold` `qwen4-fitq`, `Maxrio9/qwen4-fitq-recipes` `main`) and `nas:/home/lasse/qwen4-control.git` (`origin/master`) without pausing for Lasse's approval.
- **Strict GPU lane split:**
  - `thinkstation` + `spark1` → Track 1 (Basalt NVFP4)
  - `spark2` → Track 2 (FITQ / Trellis / TensorFold)
  - Niklas's 6 boxes → assigned per fleet schedule once onboarded
  - Never cross-touch GPUs belonging to another lane.
- **Hold only irreversible public actions:** Pause for explicit human approval only before genuinely irreversible public actions (e.g., publishing public X posts or flipping private recipe repos to public).

## Current Release Pins & Pack Rule (zero-redownload upgrade)

- **Engine:** every `sm_120` branch (`qwen4-nvfp4`, `qwen4-nvfp4-pro6000`, `qwen4-nvfp4-opt-candidates`) is pinned to Unified RC2 + auto-default DFlash2 `d3ddafb4cd75557d9fc17e2e5bcd7a6ae67aae3c`; `qwen4-nvfp4-gb10` stays on `817913cbee4736e5e64ea0e86ae0a529c504a163` until the GB10 Tier-3 `--profile qualify` finishes. `ENGINE_PIN.json` is the source of truth.
- **Fresh installs:** download only `jesdga/Qwen4-35B-A3B-Basalt@85d2c8607e` (SHA-256 `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9`, `46,176,601,478` B; DFlash2 bundled, auto-selected on `sm_120`). GB10 uses the legacy pack + external `RadixArk/Qwen4-35B-A3B-Dflash2`.
- **Existing installs:** never re-download an existing `Qwen4-35B-A3B-NVFP4.basalt`. A legacy `4c3f4dbf3b` pack (`45,373,384,493` B, SHA-256 `1352133c16477d26e690421ec57fecb3e5a9423b1348fe4e3b1a36448e41d625`) is reused with `--dflash2 <RadixArk--Qwen4-35B-A3B-Dflash2>` (bit-exact). `scripts/install.sh` and `tools/start.sh` implement this rule; keep them in sync with `ENGINE_PIN.json` (`weights.prebuilt_pack`, `weights.legacy_pack`).
