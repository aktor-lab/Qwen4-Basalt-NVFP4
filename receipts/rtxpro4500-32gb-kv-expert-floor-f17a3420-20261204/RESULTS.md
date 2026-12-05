# RTX PRO 4500 Blackwell 32 GB (`sm_120`): Elastic-KV Full-Residency Expert Floor (`f17a3420` vs RC1 `4e74c440`) — internal run

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

## Summary

- **Verdict:** **PASS / KEEP** (exact greedy parity, zero CUDA kernel edits, eliminates the 32 GB oversubscribed 8K `c=64` CPU-expert doorbell cliff).
- **Candidate:** `private lab engine` branch `opt/qwen4-rc1-32gb-kv-expert-floor` commit `f17a3420f4aafdd00a03ed52a05616f6c0d22eb2` (parent RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`), binary SHA-256 `78456927137e9fafe97a770c38d38c0c4320a034f69119c832343bcc78fc5436`.
- **Baseline:** RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, binary SHA-256 `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`.
- **Change:** Enforce an elastic-KV expert-cache residency floor (`elastic_kv_cache_floor` in `include/basalt/core/elastic_kv.hpp`, wired into `src/models/qwen4exp/serve/kv.cpp`, `src/models/qwen4exp/load/sessions.cpp`, `src/models/qwen4exp/load/cache_size.cpp`, and `src/models/qwen4exp/serve/verify.cpp`) and expose `--kv-expert-floor N|auto|full` (default `auto`: preserves all `n_layers * n_expert` resident slots when `--resident-experts` achieves full residency; `0` restores prompt-chunk floor only; partial-residency 16 GB setups remain untouched under `auto`). When VRAM cannot back another concurrent slot without evicting resident experts, `kv_fit` refuses with `Status::Refused` (`KV budget: ...`) so the server queues/preempts excess slots instead of flipping decode onto the host-doorbell CPU-expert path.

## Gate Results

### 1. Tier-0 Static Resources & Host CTest
- **CUDA kernel files modified:** `0` (`tier0-delta.json`: `4,047/4,047` functions checked vs RC1 `parent-ptxas.log`, `max_static_smem = 48,128 B <= 101,376 B`, `0` new register spills, `0` stack growth, `passed: true`).
- **Host CTest (`image_loan_test`):** `all passed` (11 new assertions covering full-residency auto floor, `--kv-expert-floor 0`, explicit partial floor, clamped `full`, 16 GB partial residency unchanged, non-resident mode unchanged, dense model, and `kv_cache_spare_granules == 0` at full residency).
- **CLI & layering tests:** `tools/check_model_layering.sh` PASS; `tools/test_bench_flags.py` + `serve/tests/test_config.py` `72 tests OK`.

### 2. Exact Greedy Token-ID Parity (`fast_gate.py --quality-mode exact --parity-first`)
Evaluated on RTX PRO 4500 32 GB (`--kv int8 --expert-cache 10240 --resident-experts --exp df2_max_t=8,a3b_down_stream_min=65 --deterministic-parity`) against the pinned RC1 `4e74c440` `spec_0` oracle (`gate_pass.json`):

| Mode | Solo `c=1` (10 prompts incl. 2× 32K) | Batched `c=4` (real `BGEN`, 2 rounds) | Total exact IDs | Active drafts (`c=1`) | Status |
|---|---:|---:|---:|---:|---|
| Plain (`--spec 0`) | `1,280 / 1,280` | `1,024 / 1,024` | `2,304 / 2,304` | `0 / 0` | **PASS** |
| External NVFP4 DFlash2 (`--spec 8 --dflash2`) | `1,280 / 1,280` | `1,024 / 1,024` | `2,304 / 2,304` | verified (`77/350` on `conv`) | **PASS** |
| **Total** | **`2,560 / 2,560`** | **`2,048 / 2,048`** | **`4,608 / 4,608`** | | **100% BIT-EXACT** |

### 3. Matched `A1 -> B -> A2` Oversubscribed Steady-Decode Sweep (`8K`, `max_tokens=1024`, `c=32,64`)
Single workload (`code`, calibrated `8,136–8,138` prompt tokens, `--max-context 12288 --max-running 64 --kv int8 --expert-cache 10240 --resident-experts --exp df2_max_t=8,a3b_down_stream_min=65`, `parsed_1024_telemetry.json`):

| Mode | c | Metric | RC1 A1 (`4e74c440`) | Candidate B (`f17a3420`) | RC1 A2 (`4e74c440`) | Delta (`B` vs faster control) |
|---|---:|---|---:|---:|---:|---:|
| **Plain** | 32 | Agg E2E tok/s | 533.84 | **526.77** | 525.48 | inside A1..A2 (`-1.32%` vs A1, `+0.25%` vs A2) |
| **Plain** | 32 | Steady agg decode (256-win) | 902.9–921.1 | **893.6–916.6** | 890.9–903.1 | unchanged (`0.00` CPU exp/L) |
| **Plain** | **64** | **Min expert slots** | 8,725 | **10,240** | 8,743 | **0 evictions (100% resident)** |
| **Plain** | **64** | **Max CPU experts / layer** | 20.06 | **0.00** | 20.03 | **-100% (0 CPU misses)** |
| **Plain** | **64** | **Steady agg decode (256-win)** | 457.5–465.2 (mean 461.9) | **939.4–950.0 (mean 944.0)** | 544.7–567.9 (mean 559.1) | **`+68.8%` vs A2 (`+104.4%` vs A1)** |
| **Plain** | **64** | **Agg E2E tok/s** | 362.21 | **515.22** | 408.41 | **`+26.15%` vs A2 (`+42.24%` vs A1)** |
| **Plain** | **64** | **Median per-user decode tok/s** | 7.99 | **17.53** | 9.48 | **`+84.9%` vs A2 (`+119.4%` vs A1)** |
| **Plain** | **64** | **Window ms (steady)** | 134.4–135.8 ms (63 slots) | **52.8–53.6 ms (51.5–52.0 slots)** | 108.5–114.5 ms (62–63 slots) | **`-53%` to `-61%` window latency** |
| **DFlash2** | 32 | Agg E2E tok/s | 535.25 | **532.67** | 527.61 | inside A1..A2 (`-0.48%` vs A1, `+0.96%` vs A2) |
| **DFlash2** | 32 | Steady agg decode (256-win) | 902.2–976.3 | **897.3–971.8** | 900.0–966.6 | unchanged (`0.00` CPU exp/L) |
| **DFlash2** | **64** | **Min expert slots** | 7,171 | **10,240** | 7,176 | **0 evictions (100% resident)** |
| **DFlash2** | **64** | **Max CPU experts / layer** | 39.80 | **0.00** | 40.08 | **-100% (0 CPU misses)** |
| **DFlash2** | **64** | **Steady agg decode (256-win)** | 394.5–411.9 (mean 403.7) | **888.6–934.5 (mean 918.5)** | 380.3–410.3 (mean 395.4) | **`+127.5%` vs A1 (`+132.3%` vs A2)** |
| **DFlash2** | **64** | **Agg E2E tok/s** | 318.12 | **519.83** | 313.02 | **`+63.41%` vs A1 (`+66.07%` vs A2)** |
| **DFlash2** | **64** | **Median per-user decode tok/s** | 6.64 | **24.34** | 6.53 | **`+266.6%` vs A1 (3.67×)** |
| **DFlash2** | **64** | **Window ms (steady)** | 155.2–162.0 ms (64 slots) | **55.2–55.6 ms (38.7–40.0 slots)** | 155.8–168.1 ms (64 slots) | **`-65%` window latency** |

All 64/64 offered requests completed cleanly in every arm (`0` HTTP errors). On Candidate B, excess slots beyond full-residency VRAM capacity queued/preempted (`12` swap preemptions Plain, `27` DFlash2) and resumed as slots finished (`ttft_p95` `95.4 s` DFlash2 vs `51.9–52.6 s` RC1), trading tail queue wait for a `+69%` to `+128%` steady-decode aggregate throughput win and `0` CPU expert misses.

### 4. Full Protected-Range `A1 -> B -> A2` Sweep (`8K`, `max_tokens=256`, `c=1,8,16,32,64`)
2 workloads (`code`, `structured`; 2 reps at `c=1,8,16`, 1 rep at `c=32,64`; `plain_aba_summary.json`, `df2_aba_summary.json`):

| Mode | c | A1 E2E | B E2E | A2 E2E | E2E delta (`B/maxA`) | A1 per-user | B per-user | A2 per-user | Per-user delta | RC1 miss reqs (`A1`/`A2`) | B miss reqs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | 1 | 119.71 | 117.99 | 117.75 | -1.43% | 193.31 | 198.83 | 198.88 | -0.02% | 0 / 0 | **0** |
| Plain | 8 | 217.07 | 218.23 | 219.20 | -0.44% | 87.08 | 86.61 | 87.77 | -1.32% | 0 / 0 | **0** |
| Plain | 16 | 227.64 | 230.90 | 230.49 | +0.18% | 51.76 | 52.38 | 52.20 | +0.35% | 0 / 0 | **0** |
| Plain | 32 | 236.23 | 238.88 | 238.78 | +0.04% | 29.89 | 29.88 | 29.94 | -0.17% | 0 / 0 | **0** |
| Plain | **64** | 223.41 | **235.46** | 223.51 | **+5.34%** | 11.75 | **17.03** | 11.81 | **+44.20%** | 128 / 128 (`87.5%`) | **0 (`100.0%`)** |
| DFlash2 | 1 | 175.06 | 168.79 | 164.89 | -3.58% (1st rep cold) | 401.43 | 416.66 | 393.15 | +3.80% | 0 / 0 | **0** |
| DFlash2 | 8 | 218.69 | 218.09 | 217.95 | -0.28% | 91.65 | 90.53 | 91.95 | -1.54% | 0 / 0 | **0** |
| DFlash2 | 16 | 230.68 | 230.75 | 231.35 | -0.26% | 55.11 | 54.91 | 55.96 | -1.87% | 0 / 0 | **0** |
| DFlash2 | 32 | 238.08 | 238.03 | 237.56 | -0.02% | 30.77 | 30.62 | 30.45 | -0.46% | 0 / 0 | **0** |
| DFlash2 | **64** | 191.20 | **230.25** | 191.29 | **+20.37%** | 7.68 | **26.09** | 7.69 | **+239.49%** | 128 / 128 (`73.5%`) | **0 (`100.0%`)** |

## Reproduction

- **Hardware:** NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120a`), CUDA 13.0.88, GCC 13.3.0 / 16.2.1.
- **Model:** `Qwen4-35B-A3B-NVFP4.basalt` (`qwen4exp-40x256.prof`), external NVFP4 DFlash2 drafter (`RadixArk--Qwen4-35B-A3B-Dflash2`).
- **Engine flags:** `--max-context 12288 --max-running 64 --kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --suffix-draft 0 --expert-cache 10240 --resident-experts --adapt-swaps 0 --peer-adapt-swaps 0 --pool-workers 4 --prefill-cpu-share 0 --ram-reserve-mib 4096 --vram-reserve-mib 1024 --checkpoint-pool-mib 0 --exp df2_max_t=8,a3b_down_stream_min=65` (plain: `--spec 0`; DFlash2: `--spec 8 --dflash2 <dir>`).
- **Promotion:** Promoted on `basalt-sm120` for RTX 5090 32 GB (`RTX 5090 box`) and 16 GB partial-residency regression check (`RTX 5060 Ti box`).
