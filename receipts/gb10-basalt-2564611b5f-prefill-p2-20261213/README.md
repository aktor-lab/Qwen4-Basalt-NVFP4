# DGX Spark (GB10) Fresh-Clone Opt-In `--exp prefill_p2=1` Verification — Basalt `2564611b5f`

**Authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) — equal co-authors.
**Date:** 2026-12-13
**Verdict:** **PASS**

## Summary

End-to-end fresh-clone verification of the opt-in Tier-B1 fast-lossy prefill path (`-- --exp prefill_p2=1`) in the public `aktor-lab/Qwen4-Basalt-NVFP4` recipe on an NVIDIA DGX Spark (GB10, 121 GiB unified memory, `sm_121`) with `HF_TOKEN` unset. The installer cloned and built `aktor-lab/basalt` pinned to `qwen4-nvfp4-gb10` (`2564611b5fa9e4c3aecd01e406f494932b97f44e`), reused local Pack B-Q6K (`abb82cb584`) with its bundled `dflash2-nvfp4` drafter, passed `tools/check_engine.py` (`rc=0`) under both default OFF and opt-in ON, preserved the tier default `--exp q80p_2048=1` alongside `prefill_p2=1`, refused `--deterministic-parity --exp prefill_p2=1` with `rc=2`, and delivered **`+44.4%` (`5,598` tok)** and **`+24.3%` (`11,056` tok)** cold server prefill speedup under `--bench --context 16384` ABBA (`+38.3%` and `+23.1%` under default `131,072`-context live server passthrough).

## Public Repository & Artifact Provenance

| Artifact | Value |
| --- | --- |
| Public recipe repo | `https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git` |
| Recipe `HEAD` commit | `6f169b48880a80392316d73df2b983c196d3c13c` |
| `ENGINE_PIN.json` pin (`qwen4-nvfp4-gb10`) | `2564611b5fa9e4c3aecd01e406f494932b97f44e` |
| Built `basalt` binary SHA-256 | `693d92afdeaef1a71114e20fa79d2920d7954c8c9e95ce03543a87e21cce895f` |
| Model pack | Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`, `46,176,596,756` B, bundled `dflash2-nvfp4`) |
| Pack SHA-256 | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Toolchain | GCC `13.3.0`, CUDA `13.0.88` (`sm_121`) |

## Fresh Clone, Pin Check & `--exp` Passthrough Merge

### 1. Fresh Clone & Install (`HF_TOKEN` unset)

```bash
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
git clone https://github.com/aktor-lab/Qwen4-Basalt-NVFP4.git
cd Qwen4-Basalt-NVFP4
./scripts/install.sh --tier spark --weights-dir <weights-dir>
```

- **Exit code:** `0`
- **Wall time:** `351s` (5m 51s, full CMake/CUDA build + Python venv setup)
- **Weight reuse:** Detected local Pack B-Q6K (`46,176,596,756` B, SHA-256 verified) and bundled `dflash2-nvfp4` drafter; no external drafter download required.

### 2. Engine Pin Check (`tools/check_engine.py`, Post-Lazy-Load)

Verified on both default OFF and opt-in ON (`-- --exp prefill_p2=1`) after lazy weight load:

```bash
# Default OFF
./tools/start.sh --tier spark --basalt-bin <basalt> --model <pack> --port 18142
python3 tools/check_engine.py --port 18142 qwen4-nvfp4-gb10
# rc=0
# Active engine 0.6.2, commit 2564611b5f matches qwen4-nvfp4-gb10 (2564611b5fa9e4c3aecd01e406f494932b97f44e).

# Opt-in ON
./tools/start.sh --tier spark --basalt-bin <basalt> --model <pack> --port 18142 -- --exp prefill_p2=1
python3 tools/check_engine.py --port 18142 qwen4-nvfp4-gb10
# rc=0
# Active engine 0.6.2, commit 2564611b5f matches qwen4-nvfp4-gb10 (2564611b5fa9e4c3aecd01e406f494932b97f44e).
```

### 3. `--exp` Passthrough Merge Proof

Inspecting the live spawned process table (`ps -ef`) confirmed that `tools/start.sh` merges passthrough `--exp prefill_p2=1` with the Spark tier default `q80p_2048=1` rather than clobbering it, forwarding the merged value through both `serve.server` and the `basalt --serve` engine subprocess:

```text
# Default OFF (spawned engine subprocess)
<basalt> --serve --model <pack> --kv int8 --ple-io mapped --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --max-context 131072 --expert-profile <repo>/configs/profiles/qwen4exp-40x256.prof --spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1 --max-running 8 --gpu 0 --grammar on

# Opt-in ON (spawned engine subprocess)
<basalt> --serve --model <pack> --kv int8 --ple-io mapped --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --max-context 131072 --expert-profile <repo>/configs/profiles/qwen4exp-40x256.prof --spec 8 --drafter dflash2-nvfp4 --exp q80p_2048=1,prefill_p2=1 --max-running 8 --gpu 0 --grammar on
```

## Live Clock, Power & Thermal Telemetry

Sampled continuously via `nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,pstate,utilization.gpu --format=csv,noheader,nounits -lms 500` throughout all inference runs (`613` total samples; `160` active samples with `utilization.gpu >= 10%`):

- **`stock`: `false`** (live SM clock capped at ~`2,184–2,190` MHz vs `3,003` MHz rated max; not stock clocks)
- **SM clock:** `2,184` MHz min / `2,184` MHz median / `2,190` MHz max
- **Board power:** `34.22` W median / `44.20` W max
- **GPU temperature:** `66` °C max
- **P-state:** `P0`

## Matched Cold Benchmarks

Two deterministic cold technical prose+code prompts were calibrated to **`5,598`** tokens (target ~5.5K) and **`11,056`** tokens (target ~11K), run at `c=1`, `temperature=0.0`, `max_tokens=256`, `stream=true`, with verified `cached_tokens=0` (`pp=5598/0c`, `pp=11056/0c`) on every request.

### Part A — `--bench --context 16384` (Interleaved ABBA: `OFF1 -> ON1 -> ON2 -> OFF2`)

`tools/start.sh --tier spark --bench --context 16384` sets `--max-context 16384 --prompt-cache 0 --answer-room 0` on both arms; the only difference between OFF and ON is `-- --exp prefill_p2=1`.

| Prompt | Arm (ABBA Mean, n=2) | Prompt Tok | Server Prefill (tok/s) | Client Prefill (tok/s) | TTFT (s) | Server Decode (tok/s) | Client Decode (tok/s) | Draft Acc | Avg Draft Len (`dl`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ~5.5K cold | Default OFF (`q80p_2048=1`) | 5,598 | 3,597.5 *(3,622 / 3,573)* | 3,535.7 | 1.583 *(1.574 / 1.592)* | 137.5 *(136.1 / 138.9)* | 138.4 | 60% / 61% | 2.8 / 2.9 |
| ~5.5K cold | Opt-in ON (`+prefill_p2=1`) | 5,598 | **5,195.0** *(5,168 / 5,222)* | **5,069.7** | **1.104** *(1.109 / 1.099)* | 141.9 *(142.6 / 141.2)* | 142.9 | 63% / 62% | 3.0 / 3.0 |
| ~5.5K cold | **Delta (ON vs OFF)** | — | **`+44.4%`** | **`+43.4%`** | **`-30.3%`** | `+3.2%` | `+3.2%` | — | — |
| ~11K cold | Default OFF (`q80p_2048=1`) | 11,056 | 4,374.5 *(4,365 / 4,384)* | 4,325.0 | 2.556 *(2.561 / 2.551)* | 132.6 *(133.3 / 131.9)* | 133.4 | 52% / 53% | 2.8 / 2.8 |
| ~11K cold | Opt-in ON (`+prefill_p2=1`) | 11,056 | **5,439.5** *(5,455 / 5,424)* | **5,365.8** | **2.060** *(2.055 / 2.066)* | 113.9 *(112.8 / 115.1)* | 114.5 | 48% / 48% | 2.3 / 2.3 |
| ~11K cold | **Delta (ON vs OFF)** | — | **`+24.3%`** | **`+24.1%`** | **`-19.4%`** | `-14.1%`\* | `-14.2%`\* | — | — |

*\*Decode kernels are untouched by `prefill_p2=1`. On the ~11K greedy run, OFF and ON diverged at word 9 into distinct reasoning trajectories with different DFlash2 acceptance (`acc=52–53%, dl=2.8` vs `acc=48%, dl=2.3`), accounting for the decode rate difference; on ~5.5K, ON had slightly higher acceptance (`62–63%, dl=3.0` vs `60–61%, dl=2.8–2.9`) and `+3.2%` faster decode.*

### Part B — Live Server Passthrough (`--tier spark`, Default `ctx=131072`)

Fresh OFF and ON servers launched with default `./tools/start.sh --tier spark` (`--max-context 131072`, `--max-running 8`), run sequentially on distinct cold prompts (`cached_tokens=0` verified in both API `usage` and server logs).

| Prompt | Arm | Prompt Tok | Gen Tok | TTFT (s) | Server Prefill (tok/s) | Client Prefill (tok/s) | Server Decode (tok/s) | Client Decode (tok/s) | Draft Acc | Avg Draft Len (`dl`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | Default OFF | 47 | 256 | 0.190 | — | 247.2 | 107.1 | 111.8 | 37% | 2.4 |
| Short | Opt-in ON (`+prefill_p2=1`) | 47 | 256 | 0.190 (`-0.3%`) | — | 248.1 (`+0.3%`) | 106.3 (`-0.7%`) | 111.0 (`-0.7%`) | 41% | 2.3 |
| ~5.5K cold | Default OFF | 5,598 | 256 | 1.749 | 3,241 | 3,201.5 | 134.4 | 139.3 | 43% | 3.1 |
| ~5.5K cold | Opt-in ON (`+prefill_p2=1`) | 5,598 | 256 | **1.272 (`-27.3%`)** | **4,481 (`+38.3%`)** | **4,402.2 (`+37.5%`)** | 126.5 (`-5.9%`) | 131.3 (`-5.7%`) | 49% | 2.9 |
| ~11K cold | Default OFF | 11,056 | 256 | 2.903 | 3,838 | 3,808.6 | 102.1 | 106.4 | 49% | 2.3 |
| ~11K cold | Opt-in ON (`+prefill_p2=1`) | 11,056 | 256 | **2.364 (`-18.6%`)** | **4,724 (`+23.1%`)** | **4,677.3 (`+22.8%`)** | 99.6 (`-2.4%`) | 104.0 (`-2.3%`) | 47% | 2.3 |

## Greedy Output-Parity, Coherence & `--deterministic-parity` Refusal

### 1. Tier-B1 Disclosure & Greedy Output Comparison (`temperature=0.0`, `max_tokens=256`)

`--exp prefill_p2=1` is a **strictly opt-in Tier-B1 fast-lossy** prefill mode (qualified on `5095a549d` at full-vocab `upper95_kl = 0.000020 nats`, `PPL = 1.00001`). Because this fresh-clone verification compares streamed greedy text rather than full-vocabulary logits, **no `KL = 0` claim is made here**; minor greedy trajectory divergence from FP8/INT8 prefill rounding is expected.

Comparison method: exact character-level and whitespace-delimited word-level prefix match over the concatenated `reasoning_content` + `content` 256-token greedy stream (token IDs are not emitted in SSE responses):

| Mode & Prompt | Matching Prefix | First Divergence (Char Index) | Excerpt at Divergence (OFF vs ON) | Coherence Assessment |
| --- | --- | ---: | --- | --- |
| Live serve ~5.5K (`5,598` tok) | `71` chars / `12` words | `71` | OFF: `"...analyze the data and the code."` / ON: `"...analyze the code and traces."` | Both coherent, structured, technically accurate Rust/Raft compaction summaries |
| Live serve ~11K (`11,056` tok) | `50` chars / `9` words | `50` | OFF: `"...Let me be accurate about Blackwell specifics."` / ON: `"...Let me address each point with technical accuracy."` | Both coherent, technically accurate CUDA shared-memory swizzle analyses |
| `--bench` ~5.5K (`off_1` vs `on_1`) | `84` chars / `15` words | `84` | OFF: `"...analyze the data and the Rust code."` / ON: `"...analyze the data and the code."` | Both coherent; ON accurately retained `Result<u64, &'static str>` |
| `--bench` ~11K (`off_1` vs `on_1`) | `50` chars / `9` words | `50` | OFF: `"...Let me be accurate about Blackwell specifics."` / ON: `"...Let me address each point with accurate technical detail."` | Both coherent, technically accurate GPU register/swizzle analyses |

### 2. `--deterministic-parity` Refusal Check

Confirmed that `basalt` actively refuses `--exp prefill_p2=1` whenever exact parity mode is requested:

```bash
<basalt> --model <pack> --tokens "1,2,3" --deterministic-parity --exp prefill_p2=1
# rc=2
# basalt generate: error: --exp prefill_p2=1 is incompatible with exact parity modes
```
