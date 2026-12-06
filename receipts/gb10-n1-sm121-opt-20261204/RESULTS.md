# Qwen4-35B-A3B NVFP4 on DGX Spark #1 GB10

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).

At 10,240 expert slots, pinned Basalt 9e738488 reproduced all 384 greedy fixture tokens across two cold plain launches and two cold MTP launches. Plain and MTP also matched each other. The fixtures each produced 128 tokens at temperature zero.

The inherited c8c7d063 binary diverged from that reference on token zero of both conversation and prose. The structured fixture matched. The mismatches occurred in both plain and DFlash2 spec 8. This rejects the inherited binary as a lossless candidate. Its target includes earlier HC and GDN changes.

| Engine and mode | Minimum host MemAvailable (GiB) | SM clocks (MHz) | Peak power (W) |
|---|---:|---|---:|
| Pinned 9e738488 plain A/A | 56.548 | 208–2190 | 28.87 |
| Pinned 9e738488 MTP A/A | 54.395 | 2190 | 33.04 |
| c8c7d063 plain | 54.987 | 208–2190 | 27.98 |
| c8c7d063 DFlash2 spec 8 | 53.698 | 2190 | 32.06 |

All four runs used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`), RAM PLE, zero adaptive swaps and the 2.5/4s/1.0 GiB memory watchdog. Per-run raw token arrays and sampled telemetry accompany [the parity receipt](parity.json).

## Pinned control speed and context fit

One cold server per mode, 8192 uncached input tokens per request, 128 generated tokens, one batch per cell. c1 reports stream decode rate after the first token. c4 and c8 report aggregate tokens per wall second including prefill. The CPU build was suspended throughout these measurements.

| Mode | Workload | c1 decode tok/s | c4 agg tok/s | c8 agg tok/s |
|---|---|---:|---:|---:|
| Plain | code | 61.88 | 43.41 | 47.53 |
| Plain | prose | 62.29 | 43.29 | 48.52 |
| Plain | structured | 61.81 | 43.54 | 48.28 |
| MTP 8 | code | 74.26 | 42.29 | 46.76 |
| MTP 8 | prose | 82.39 | 43.13 | 48.44 |
| MTP 8 | structured | 81.33 | 43.37 | 47.86 |

At 32,768 and 131,072 actual input tokens, plain decode generated 32 tokens at 61.78 and 59.11 tok/s. TTFT was 8.203 and 35.572 s. Minimum host MemAvailable was 65.398 and 57.766 GiB. Both exceeded the required 24 GiB. The fit probes used one prose request each.

### Pinned control stage timings and batched parity

The 8K single-stream diagnostic reports 128-window intervals during 800 generated tokens. These rates include profiling overhead. In the last plain interval the target took 17.78 ms/window. HC read 0 took 1.65 ms across GDN and QSA layers, HC read 1 plus router 1.97 ms, resident expert hits 2.94 ms, shared plus quantization 1.17 ms and the head 2.33 ms. The Q8_0 head reads 540,344,320 weight bytes, or about 232 GB/s at this timing. In the final MTP interval the target took 19.90 ms/window, resident expert hits 4.36 ms and the draft GPU 6.154 ms. The verify-to-draft and draft-to-verify gaps measured 0.026 and 0.105 ms. The first interval's uninitialized run-entry counter is excluded.

At c4 and c8 the rebuilt control reproduced all 512 and 1,024 expected greedy IDs respectively. The raw protocol captures include the first token emitted during admission.

## Champion qualification (`sm121/gb10-champion`, `b1081500`)

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai`)**.

- **Champion branch / commit:** `private lab engine` `sm121/gb10-champion` (`b10815003999117488029d7f9f5785df9ef976a9`)
- **Champion binary SHA-256:** `eb3159b645aaf614123dbb55ab142cb47836ba088574ece4230caf753481d9c4`
- **Pinned control commit / SHA-256:** `9e73848824f1dee1f1fdd4bbc0feed39036e488d` / `1ab69ab4cf6fb62e54e1504f0812ceed054e9a09bf9c94ef10f568c3e2e2738b`
- **Model pack / profile SHA-256:** `3e69f13e7853647f0cd6b7a2cda55ea4b106762eb58b506a038472568197af11` / `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a`
- **Compiler & clocks:** CUDA `13.0.88` (`/usr/local/cuda/bin/nvcc`), `-DCMAKE_CUDA_ARCHITECTURES=121`, a 2,200 MHz GB10 GPU clock limit via `nvidia-smi -lgc` (`208–2197 MHz` SM, `44.29 W` max across all runs), `memguard.sh` (`2.5 GiB` soft / `4s` hold / `1.0 GiB` hard), zero competing CPU builds during all quiet screens and qualification legs.

### Stack components (all lossless, bit-exact greedy parity)

1. `lane3/dflash2-opt2-clean` (`57008b75`): Parity-clean DFlash2 verification + single-slot tap projection/KV commit CUDA graph + parity-repaired A3B GDN/QSA (`a9e11097`).
2. `wave4/deterministic-parity-gate` (`0fd2eba9`) & `wave4/opt2c-draft-copy-clean` (`514b6d67`).
3. `sm121/ple-table-mapped` (`ce548b77`): GB10 unified-memory zero-copy GPU Q8 PLE table gather (`--ple-io mapped`).
4. `sm121/dflash2-full-graph` (`91febd5a`): Device-side `min_pos_dev` and sliding-window `row_base(r)` in `gqa_attn.cu`, capturing all 5 DFlash2 layers, 5 sliding-window attentions, draft head, and D2H copy in one CUDA graph launch (`+1.25%` isolated `c=1` gain).
5. `sm121/gb10-champion` (`b1081500`): GB10 default `df2_busy_slots=8,df2_busy_window=1` + skipping `df2_batch.commit_kept` in busy plain rounds, eliminating the `-5.6%` to `-7.5%` unguarded `c=8` regression while keeping full DFlash2 speed at `c=1` and `c=4`.

Rejected on GB10 (excluded from champion): `wave4/opt1-hc-fused-fast` (`a4325592`, `-0.98%` quiet GB10 plain), `sm121/gb10-expert-tiles` (`2ef4fe6c`, `-0.86%` c1 / `-1.29%` c8 vs `hits`), `gb10_q80_mma_min_t={2,3,4}` (`53699eee`, `-0.93%` to `-1.75%`), and `--exp df2_fixed_win=1` (`K=4,6,8` regressed to `62–75 tok/s`).

### Exact greedy parity (`b1081500`, `--ple-io mapped`)

| Gate | Config | Result | Min MemAvailable (GiB) | Peak W |
|---|---|---|---:|---:|
| `champ2-s0` | 10,240 slots, plain `c=1` | PASS (`384/384` exact vs `9e738488`) | 57.51 | 28.09 |
| `champ2-s8-df` | 10,240 slots, DFlash2 `c=1` | PASS (`384/384` exact vs `9e738488`) | 54.98 | 32.62 |
| `champ2-batch-4` | 10,240 slots, DFlash2 `c=4` | PASS (`512/512` exact vs `9e738488`) | 69.28 | 36.18 |
| `champ2-batch-8` | 10,240 slots, DFlash2 `c=8` | PASS (`1,024/1,024` exact vs `9e738488`) | 68.56 | 35.28 |
| `champ2-det-128-0` | 128 slots, `--deterministic-parity` | PASS (`384/384` GREEDY IDENTICAL vs `0fd2eba9`) | 72.06 | 22.62 |
| `champ2-det-256-0` | 256 slots, `--deterministic-parity` | PASS (`384/384` GREEDY IDENTICAL vs `0fd2eba9`) | 71.91 | 22.94 |

### Cold matched `A1 -> B1 -> B2 -> A2` bracket (`8192` exact input, `cap=400`, `reps=3` per leg = 6 samples/cell/arm, `--max-running 8`)

`A` = pinned control `9e738488` MTP (`--spec 8 --ple-io ram`); `B` = champion `b1081500` DFlash2 (`--spec 8 --ple-io mapped`). Matched quiet `9e738488` plain (`qual-ctrl-plain-400`, same shape) shown alongside.

| Workload | Concurrency | Metric | Plain `9e738488` | Control `A` (`A1 / A2`) | Champion `B` (`B1 / B2`) | `B` mean vs `max(A1,A2)` | `B` mean vs Plain |
|---|---|---|---:|---:|---:|---:|---:|
| `code` | `c=1` | stream tok/s | 62.11 | 73.35 / 73.27 | **82.15 / 82.25** (82.20) | **+12.1%** | **+32.3%** |
| `prose` | `c=1` | stream tok/s | 62.15 | 73.71 / 73.64 | **82.96 / 82.61** (82.79) | **+12.3%** | **+33.2%** |
| `structured` | `c=1` | stream tok/s | 62.14 | 72.92 / 73.87 | **87.96 / 88.03** (88.00) | **+19.1%** | **+41.6%** |
| `code` | `c=4` | agg tok/s | 85.30 | 84.32 / 84.25 | **85.43 / 83.32** (84.38) | +0.1% | -1.1% |
| `prose` | `c=4` | agg tok/s | 85.55 | 84.57 / 84.98 | **85.07 / 85.95** (85.51) | +0.6% | -0.0% |
| `structured` | `c=4` | agg tok/s | 85.55 | 84.57 / 87.56 | **85.76 / 88.12** (86.94) | -0.7% (+1.0% vs A mean) | **+1.6%** |
| `code` | `c=8` | agg tok/s | 99.75 | 99.69 / 99.90 | **100.23 / 100.26** (100.25) | **+0.35%** | **+0.5%** |
| `prose` | `c=8` | agg tok/s | 101.21 | 100.40 / 100.00 | **100.14 / 100.94** (100.54) | **+0.14%** | -0.7% |
| `structured` | `c=8` | agg tok/s | 101.05 | 99.74 / 100.09 | **99.23 / 100.65** (99.94) | -0.15% (+0.02% vs A mean) | -1.1% |

- **Solo interactive mode (`--max-running 1`, `gb10champ-final-draftlog`, `8192` exact input, `cap=400`, `--ple-io mapped`):** `86.44` code / `91.75` prose / `85.58` structured tok/s (**`87.92` mean**, **`+41.5%`** over plain, **`+19.7%`** over MTP; `avg_v = 19.98–21.31 ms`, `avg_d = 4.51–4.53 ms`, `avg_emit = 2.12–2.37`).
- **Telemetry across ABBA legs:** `min MemAvailable` `67.41–68.66 GiB`, SM clocks `208–2190 MHz`, peak power `40.80–41.80 W`.

### Long-context unified-memory fit & decode (`b1081500`, `--ple-io mapped`, `--dflash2`, `cap=128`)

| Context (exact input tokens) | Workload | Plain control `9e738488` decode tok/s | Champion `b1081500` decode tok/s | Speedup vs Plain | TTFT (s) | Min MemAvailable (GiB) | Peak W |
|---:|---|---:|---:|---:|---:|---:|---:|
| 32,768 | `code` | 61.78 (`prose`) | **91.77** | **+48.5%** | 8.287 (3,954 t/s) | **64.89** (>=24 GiB) | 42.75 |
| 131,072 | `code` | 59.11 (`prose`) | **79.89** | **+35.2%** | 36.269 (3,614 t/s) | **57.14** (>=24 GiB) | 44.29 |

### Remaining `sm_121` headroom noted for follow-up

1. In `--max-running 8` servers, single-active-slot (`c=1`) rounds currently fall into eager `df2_batch.commit_kept` whenever `rt.df2_batch.on()` is true instead of reusing the captured `hooks[0]->commit_seq` CUDA graph (`qfn_session.cpp:142`). Routing `n == 1` to `hooks[0]->commit_seq` is expected to recover the `+4–9 tok/s` gap between `--max-running 8` (`82.2/82.8/88.0`) and `--max-running 1` (`86.4/91.8/85.6`).
2. Dense Q8_0 projections still show a `~+1.2 ms` step jump between `W=3` (`20.1 ms`, `native_small_q80_kernel` preloaded) and `W=4` (`23.5 ms`, un-preloaded `native_mmvq_multi_kernel`); extending `native_small_q80_kernel` (rather than 8-col MMA) to `NCOLS=4..6` on `sm_121` is a promising future lossless probe.

[Qualification receipt](qualification.json) · [Champion config](../../configs/gb10-n1-sm121-champion.toml)

Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>
