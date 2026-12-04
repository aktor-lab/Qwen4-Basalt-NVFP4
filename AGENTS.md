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
