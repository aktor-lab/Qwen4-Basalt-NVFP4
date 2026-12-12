# RTX 5090 vs DGX Spark GB10 — Qwen4-35B-A3B Basalt NVFP4 32K & 128K Cold Prompt-Reading Race (2026-12-12)

**Co-authors:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)

Like-for-like cold prompt-reading race on **Qwen4-35B-A3B Basalt NVFP4** (default Pack B-Q6K, `abb82cb584`) comparing **NVIDIA GeForce RTX 5090 (32 GB, sm_120a)** against **NVIDIA DGX Spark GB10 (121 GiB unified memory, sm_121a)** on public `aktor-lab/basalt` builds using the exact same deterministic harness, identical prompts, identical lossless flags, and 3 cold runs per depth.

## Headline Medians (3 Cold Runs Each)

| Depth | Metric | RTX 5090 (450 W cap) | DGX Spark GB10 (2,200 MHz cap) | Ratio (5090 / GB10) |
| :--- | :--- | ---: | ---: | ---: |
| **32K** (30,786 tok) | **TTFT (wall)** | **1.631 s** | **6.900 s** | **4.23× faster** |
| **32K** (30,786 tok) | **Server Prefill** | **18,980.3 tok/s** | **4,494.2 tok/s** | **4.22×** |
| **32K** (30,786 tok) | **Wall Prefill** | **18,875.3 tok/s** | **4,461.6 tok/s** | **4.23×** |
| **32K** (30,786 tok) | **Plain Decode (server)** | **352.0 tok/s** | **68.8 tok/s** | **5.12×** |
| **32K** (30,786 tok) | **Plain Decode (wall)** | **349.3 tok/s** | **68.3 tok/s** | **5.11×** |
| **128K** (120,284 tok) | **TTFT (wall)** | **6.615 s** | **28.617 s** | **4.33× faster** |
| **128K** (120,284 tok) | **Server Prefill** | **18,242.3 tok/s** | **4,218.9 tok/s** | **4.32×** |
| **128K** (120,284 tok) | **Wall Prefill** | **18,184.3 tok/s** | **4,203.2 tok/s** | **4.33×** |
| **128K** (120,284 tok) | **Plain Decode (server)** | **340.0 tok/s** | **66.4 tok/s** | **5.12×** |
| **128K** (120,284 tok) | **Plain Decode (wall)** | **337.3 tok/s** | **66.1 tok/s** | **5.11×** |

## Like-for-Like Verification & Disclosures

- **Identical Model Pack:** Pack B-Q6K `Qwen4-35B-A3B-NVFP4.basalt` (`46,176,596,756` B, SHA-256 `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`).
- **Identical Expert Profile:** `qwen4exp-40x256.prof` (`40,980` B, SHA-256 `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`).
- **Identical Deterministic Prompts:**
  - 32K prompt (`30,786` tokens): SHA-256 `bff994c38de374555cdcbb5bebc8eae9987443f32e1a673dc086263144f974b1`
  - 128K prompt (`120,284` tokens, fits inside `--max-context 131072` with 128 output tokens): SHA-256 `01e671584491556aa4e681036e29fe05cafc6972fe8b9eb1aaf89880cd311286`
- **Identical Request & Lossless Settings:** Single-stream (`--max-running 1`), cold (`--prompt-cache 0 --answer-room 0`), `--max-context 131072`, `--kv int8`, `--spec 0` (plain decode after prompt), greedy `temperature=0.0`, `top_p=1.0`, `max_tokens=128`, `enable_thinking=false`, zero lossy flags (no `prefill_p2`).
- **Per-Arm Determinism:** Each arm produced 3/3 bit-identical greedy outputs across its three cold runs (32K `e126f8253a1a` and 128K `40b938ae4652` on RTX 5090 `sm_120a`; 32K `aa9dfa236970` and 128K `fa6792463101` on DGX Spark `sm_121a`). Cross-architecture output SHA-256 prefixes differ across `sm_120a` (`0c1d4d027b`) and `sm_121a` (`2564611b5f`) kernel paths; no cross-arm logit KL was measured.
- **Matched Public Tier Flags (from `aktor-lab/Qwen4-Basalt-NVFP4` `tools/start.sh --mode plain`, where `--ple-io auto` resolves to `--ple-io ram` on `>= 64 GiB` host RAM for `32gb-5090` and `--ple-io mapped` for `spark`, plus `--prompt-cache 0 --answer-room 0` on both arms for cold prefill isolation):**
  - **Arm A (RTX 5090, `--tier 32gb-5090`):** `aktor-lab/basalt` `qwen4-nvfp4-rtx5090` @ `0c1d4d027ba449efb225eff4cdb0f7bdd11a0983` (binary SHA-256 `3b676871ff70d61ff7434e9e9f3159d1220e220830fd786db9463dcd6f361ed4`), `--ple-io ram --resident-experts --kv-resident 0 --kv int8 --max-context 131072 --max-running 1 --prompt-cache 0 --answer-room 0 --spec 0 --expert-profile qwen4exp-40x256.prof`.
  - **Arm B (DGX Spark GB10, `--tier spark`):** `aktor-lab/basalt` `qwen4-nvfp4-gb10` @ `2564611b5fa9e4c3aecd01e406f494932b97f44e` (binary SHA-256 `d4967a478dc37d0e512906f40e7bc8f35dfc3168718e59c116311c1f597569db`), `--ple-io mapped --expert-cache 10240 --adapt-swaps 0 --peer-adapt-swaps 0 --kv int8 --max-context 131072 --max-running 1 --prompt-cache 0 --answer-room 0 --spec 0 --expert-profile qwen4exp-40x256.prof`.
- **Hardware Clock / Power Disclosures:**
  - **Arm A (RTX 5090):** `stock: false` — 450.00 W power limit active/untouched (below 575/600 W stock board limit). Observed live clocks: 2,595–2,677 MHz median (2,880–2,887 MHz peak), 426–450 W median (456 W peak), 20.6–21.6 GiB VRAM, 45–55 °C.
  - **Arm B (DGX Spark GB10):** `stock: false` — 2,200 MHz GPU clock cap active/untouched. Observed live clocks: 2,171–2,177 MHz median (2,184 MHz peak), 41.9–46.8 W median (48.4 W peak), unified memory, 53–73 °C.

## Per-Run Measurements

### Arm A — RTX 5090 (32 GB, 450.00 W cap, `0c1d4d027b`)

#### 32K Cold (30,786 prompt tokens, 128 output tokens)

| Run | TTFT (s) | Wall Prefill (tok/s) | Server Prefill (tok/s) | Wall Decode (tok/s) | Server Decode (tok/s) | Output SHA-256 (prefix) | Median Clock / Power / VRAM / Temp |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| 1 | 2.1253 | 14,485.39 | 18,423.7 | 349.95 | 352.4 | `e126f8253a1a` | 2,580 MHz / 219.1 W (pk 456.3 W) / 20,558 MiB / 45 °C |
| 2 | 1.6310 | 18,875.34 | 18,980.3 | 348.51 | 351.4 | `e126f8253a1a` | 2,677 MHz / 426.4 W (pk 451.7 W) / 20,562 MiB / 47.5 °C |
| 3 | 1.6240 | 18,957.23 | 19,059.0 | 349.27 | 352.0 | `e126f8253a1a` | 2,677 MHz / 428.5 W (pk 455.6 W) / 20,562 MiB / 48 °C |
| **Median** | **1.6310** | **18,875.34** | **18,980.3** | **349.27** | **352.0** | **3/3 identical** | — |

#### 128K Cold (120,284 prompt tokens, 128 output tokens)

| Run | TTFT (s) | Wall Prefill (tok/s) | Server Prefill (tok/s) | Wall Decode (tok/s) | Server Decode (tok/s) | Output SHA-256 (prefix) | Median Clock / Power / VRAM / Temp |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| 1 | 6.6027 | 18,217.43 | 18,296.1 | 336.09 | 338.9 | `40b938ae4652` | 2,617 MHz / 449.8 W (pk 452.4 W) / 21,608 MiB / 49.5 °C |
| 2 | 6.6147 | 18,184.26 | 18,242.3 | 337.44 | 340.2 | `40b938ae4652` | 2,602 MHz / 449.6 W (pk 454.6 W) / 21,608 MiB / 52 °C |
| 3 | 6.6392 | 18,117.26 | 18,174.7 | 337.27 | 340.0 | `40b938ae4652` | 2,595 MHz / 449.7 W (pk 454.0 W) / 21,608 MiB / 54 °C |
| **Median** | **6.6147** | **18,184.26** | **18,242.3** | **337.27** | **340.0** | **3/3 identical** | — |

### Arm B — DGX Spark GB10 (121 GiB, 2,200 MHz cap, `2564611b5f`)

#### 32K Cold (30,786 prompt tokens, 128 output tokens)

| Run | TTFT (s) | Wall Prefill (tok/s) | Server Prefill (tok/s) | Wall Decode (tok/s) | Server Decode (tok/s) | Output SHA-256 (prefix) | Median Clock / Power / Temp |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| 1 | 7.5457 | 4,079.93 | 4,395.3 | 68.20 | 68.7 | `aa9dfa236970` | 2,177 MHz / 41.9 W (pk 44.9 W) / 53 °C |
| 2 | 6.8841 | 4,472.04 | 4,506.3 | 68.33 | 68.8 | `aa9dfa236970` | 2,177 MHz / 42.7 W (pk 45.6 W) / 55 °C |
| 3 | 6.9003 | 4,461.56 | 4,494.2 | 68.54 | 69.1 | `aa9dfa236970` | 2,177 MHz / 42.7 W (pk 45.7 W) / 56 °C |
| **Median** | **6.9003** | **4,461.56** | **4,494.2** | **68.33** | **68.8** | **3/3 identical** | — |

#### 128K Cold (120,284 prompt tokens, 128 output tokens)

| Run | TTFT (s) | Wall Prefill (tok/s) | Server Prefill (tok/s) | Wall Decode (tok/s) | Server Decode (tok/s) | Output SHA-256 (prefix) | Median Clock / Power / Temp |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| 1 | 28.5398 | 4,214.61 | 4,229.3 | 66.06 | 66.5 | `fa6792463101` | 2,177 MHz / 45.1 W (pk 47.4 W) / 61 °C |
| 2 | 28.6174 | 4,203.18 | 4,218.9 | 65.80 | 66.3 | `fa6792463101` | 2,171 MHz / 46.0 W (pk 47.9 W) / 65 °C |
| 3 | 28.6680 | 4,195.76 | 4,215.0 | 66.55 | 66.4 | `fa6792463101` | 2,171 MHz / 46.8 W (pk 48.4 W) / 67 °C |
| **Median** | **28.6174** | **4,203.18** | **4,218.9** | **66.06** | **66.4** | **3/3 identical** | — |
