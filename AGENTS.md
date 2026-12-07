# Qwen4-Basalt-NVFP4 — Instructions for Coding Agents

These steps are for an agent (or a person) who wants to set up, run and verify the
Qwen4-35B-A3B NVFP4 recipes from this repository on their own NVIDIA Blackwell GPU.
`README.md` has the full commands and per-card numbers; this file is the short checklist.

Recipes by **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**, equal co-authors.

## 1. Check the machine first

- Find the GPU with `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`.
  Pick the tier from the hardware table in `README.md` (`16gb`, `32gb-5090`, `32gb-pro4500`, `96gb`, `spark`).
- Make sure there is at least 48 GB of free disk for the prebuilt `.basalt` pack
  (about 90 GB if you convert from safetensors). Stop and ask the user if there is not.
- Reuse weights that are already on disk. `scripts/install.sh` looks in the usual Hugging Face
  cache and model folders and never downloads an existing pack again.

## 2. Build the pinned engine

- `ENGINE_PIN.json` is the source of truth for the engine branch and the exact 40-character commit per card.
- Clone the engine branch named there, check out the pinned commit, and confirm
  `git rev-parse HEAD` matches it. Stop if it does not.
- Build with the CUDA architecture from `README.md` (`120` for `sm_120` cards, `121` for DGX Spark GB10)
  and check that `bin/basalt --help` exits 0. `scripts/install.sh` does all of this for you.

## 3. Get the weights

- Prefer the default prebuilt pack named in `ENGINE_PIN.json` (`weights.default_pack`, Pack B-Q6K; documented alternative `weights.prebuilt_pack` `85d2c8607e`), and check its size and SHA-256.
- A legacy pack (`weights.legacy_pack`) still works: run it with the external DFlash2 drafter as `README.md` describes.

## 4. Run

- Preview the launch first: `tools/start.sh --tier <tier> --basalt-bin <basalt> --model <pack> --dry-run`.
- Then run the same command without `--dry-run`. The server listens on `127.0.0.1:8080` by default.
- Smoke test: `curl -s http://127.0.0.1:8080/v1/models`, then one short `/v1/chat/completions` request.

## 5. Verify

- Run `aktor-verify` while the server is still up. `./Qwen4-Basalt-NVFP4` is this repository's clone and
  `./models/Qwen4-35B-A3B-NVFP4.basalt` the pack the server loaded; adjust both paths:

  ```sh
  uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify --url http://127.0.0.1:8080/v1 --recipe ./Qwen4-Basalt-NVFP4/aktor.json --weights ./models/Qwen4-35B-A3B-NVFP4.basalt --engine-version "$(git -C ./basalt rev-parse --short=8 HEAD)" --yes
  ```

  `./basalt` is the Basalt checkout you built; `--engine-version` passes its commit because the server reports only `basalt 0.6.2`. `aktor.json` accepts all three official packs (default Pack B-Q6K `abb82cb5`, alternative bundled-DFlash2 `85d2c8607e`, and legacy `4c3f4dbf3b`). It needs uv and Python 3.9+,
  runs locally and uploads nothing (without uv: `pipx run --spec git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify ...`).
- Exit `0`: report success and show the path to `receipt.png`. Exit `2` (sanity failed) or `3` (below the recipe's
  expected range): do not report success; show the receipt and the failing check. Exit `1`: tool error; show it.
- Never edit `receipt.json` afterwards; `aktor-verify --check <receipt-dir>` would report it as modified.
- Compare your tok/s with the per-card tables in `README.md` and the receipts under `receipts/`.
  Measure at stock clocks, pass `--answer-room 0` for HTTP benchmarks, and do not run with
  profiling flags on timed runs.

## 6. Report

- Report the GPU, tier, engine commit, pack revision, the `aktor-verify` result and your numbers.
- Do not publish numbers that did not pass verification.
