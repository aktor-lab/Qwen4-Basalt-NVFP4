# DGX Spark GB10 (`sm_121`) Fresh-Clone Public Verification Receipt (`847e23039` / `81ec9cc45`)

**Equal collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

## Hardware & Clock Disclosure

- **System:** NVIDIA DGX Spark (GB10, `sm_121`, `121 GiB` unified memory)
- **Clock / Power Disclosure:** `stock: false` — active clock behavior during verification was `2,177–2,184 MHz`, `10.40–42.86 W`, `52–61 C`, `P0` (idle: `305 MHz / 5.08 W / P8`).

## Fresh Clone & Build

- Cloned public `aktor-lab/Qwen4-Basalt-NVFP4` (`847e23039`) with `HF_TOKEN` unset.
- Ran `./scripts/install.sh`, reusing local Pack B-Q6K (`abb82cb584`, `46,176,596,756 B`) with zero re-download.
- Built pinned `basalt` engine `qwen4-nvfp4-gb10 @ 81ec9cc45` in `5m 29.3s`.

## Live Verification Results

### Test B — Opt-In `--kv nvfp4 --max-running 1` (PASS)

- **Command:** `./tools/start.sh --tier spark --basalt-bin <basalt> --model <pack> --kv nvfp4 --max-running 1`
- **Server configuration:** `kv=nvfp4 0.1/1.0 GiB cuda0 elastic slots=1`, `ctx=131072`, `drafter=dflash2-nvfp4`
- **Observed live output:** `158.8 tok/s`, `acc=57%`, `dl=3.7`, `ttft=0.2s` (`2,177 MHz / 20.43 W`, `57 C`)

### Test C — Opt-In Tier-B1 Fast-Lossy Prefill `-- --exp prefill_p2=1` (PASS)

- **Cold prefill (`--bench --context 16384`, `prompt-cache=0`, `2,177–2,184 MHz / 42.83–42.86 W`):**
  - `5,543` prompt tokens: `3,602 -> 5,178 tok/s` (`+43.8%`), TTFT `1.6 -> 1.1 s`
  - `11,054` prompt tokens: `4,306 -> 5,362 tok/s` (`+24.5%`), TTFT `2.6 -> 2.1 s`
- **Non-bench server passthrough:** `208.9 tok/s`, `acc=86%`, `dl=4.8` (`2,184 MHz / 10.40 W`)
- **Disclosure:** Prior to this commit, passing `-- --exp prefill_p2=1` replaced the tier default `--exp q80p_2048=1` in `tools/start.sh`. This commit fixes `tools/start.sh` to merge passthrough `--exp` entries cleanly with tier defaults (preserving insertion order and allowing explicit key overrides).

### Test A — Opt-In Load-Time PEFT `--lora omp` & `--lora hermes` (Uncached Bug Disclosed & Fixed; Cached PASS)

- **Disclosure:** The initial uncached `--lora` launch hit a first-run `hf download` stdout leak in `tools/lora_resolve.py` (ANSI checkmark, hint text, and local path printed to stdout broke `eval` in `tools/start.sh`). This commit fixes `tools/lora_resolve.py` by redirecting `hf` / `huggingface_hub` download stdout to `stderr` so `--shell` mode emits only valid shell assignments.
- **Cached live server launches (`HF_TOKEN` unset, `ctx=131072`, `kv=int8 0.6/12.7 GiB slots=8`, `drafter=dflash2-nvfp4`):**
  - `--lora omp`: `165.3 tok/s`, `acc=86%`, `dl=4.0`, `ttft=0.2s` (`2,177 MHz / 11.74 W`)
  - `--lora hermes`: `204.8 tok/s`, `acc=86%`, `dl=4.8`, `ttft=0.2s` (`2,177 MHz / 14.19 W`)

## Related Speed & Parity Receipts

- [DGX Spark GB10 (`sm_121a`) NVFP4 Tensor-Core `verify_attn` Qualification (`81ec9cc45`)](../gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md)
- [DGX Spark GB10 Basalt RC `5095a549d` (`qwen4-nvfp4-gb10`) — Opt-In Tier-B1 Prefill](../gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md)
- [Blackwell `sm_120a` & `sm_121a` Load-Time PEFT `--lora` Empirical Gate](../blackwell-basalt-load-time-lora-20261211/README.md)
- [RTX PRO 6000 Blackwell (`sm_120`) Matched-Harness `oh-my-pi` (`omp`) LoRA Evaluation Summary](../rtxpro6000-basalt-lora-omp-eval-summary-20261211/README.md)
