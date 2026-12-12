# Basalt `Prefill::Run` Cancel-Path Stream-Synchronization Fix (2026-12-12)

- **Date:** 2026-12-12
- **Equal Collaborators:** Lasse (`Maxrio9` / `@lasse_ai`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)
- **Repository:** `aktor-lab/basalt` (all 5 active branches, linear `+1` atop the prior public heads)
- **Verdict:** **PASS** — 0 `.cu`/`.cuh` diffs, 0 new `ptxas` spills / 0 B new stack on `sm_120a` and `sm_121a`, `prefill_cancel_sync_test` PASS on both architectures, 16 GB reserve-emulated loan-and-cancel serve cycles PASS with clean post-cancel follow-up generation (`0/64` post-cancel token-ID diffs), exact greedy token-ID identity (`0/192` token-ID diffs across 3 deterministic greedy 64-token prompts) on `--spec 0`, `--spec 8 --drafter dflash2-nvfp4`, and MTP / 16 GB MTP, and 0 extra stream syncs on the normal path.

## Scope & Non-Overclaim Statement

This patch fixes the confirmed `Prefill::Run::execute()` cancel/error early-return CUDA stream-synchronization bug in our `0.6.2`-based Basalt fork (`src/models/qwen4exp/prefill/run.cpp`), where early returns on `owner.should_stop()`, `!chunk.execute()`, or `flow < 0` bypassed `Run::finish()` and returned to `QfnRead::finish() -> refill()` while `m.cs` (which already had `mmq::iota(...)` enqueued into borrowed cache slots), `m.copy`, and `m.cpu_s` could still be active.

This receipt **does not** claim to fix the separate Windows 11 16 GB 195 s wall-clock duration reported on upstream `v0.7.2` in issue `#4`.

---

## 1. Public `aktor-lab/basalt` Branches

All 5 public `aktor-lab/basalt` branches are linear `+1` commits atop their prior public heads with identical 3-file diffs (`CMakeLists.txt`, `src/models/qwen4exp/prefill/run.cpp`, `tests/models/qwen4exp/prefill/prefill_cancel_sync_test.cpp`; **0 `.cu`/`.cuh` diffs**) and equal `Co-authored-by: Niklas Lenz <236170788+Nipale-ai@users.noreply.github.com>` trailers:

| Public Branch (`aktor-lab/basalt`) | Previous Public SHA | New Public SHA | Short SHA |
|---|---|---|---|
| `qwen4-nvfp4` | `b0f65f3fc4237e49a6235b083ebeea40e2ff47d2` | `5a3210f2c159cf1814d07ddfcd6aa14bf731cf70` | `5a3210f2c1` |
| `qwen4-nvfp4-rtx5090` | `e5b12041023bf725a956c4157eacf5cb49c5b543` | `0c1d4d027ba449efb225eff4cdb0f7bdd11a0983` | `0c1d4d027b` |
| `qwen4-nvfp4-pro6000` | `789312cb4fe8b5784a1284a30b5e51a9060a4cb7` | `fd3d2da611b51adc68006ad2843ef64c93c68353` | `fd3d2da611` |
| `qwen4-nvfp4-gb10` | `81ec9cc458bffc592c6214ceb98129dfc5473ea0` | `642ef8f63ec817258c530940e37c7729fa8e7b0f` | `642ef8f63e` |
| `qwen4-nvfp4-opt-candidates` | `c941b79d2e4666046d76eb0245566baf13952cc4` | `2d37ba0277aa0c52ea6f52e8678771d45a6b1cf8` | `2d37ba0277` |

---

## 2. Root Cause & Fix Summary

- **Root cause (`src/models/qwen4exp/prefill/run.cpp`):** `Prefill::Run::execute()` enqueued `mmq::iota(m.ids_identity, m.T * K, m.cs)` into borrowed expert-cache slots before the chunk loop, and then returned `false` directly on `owner.should_stop()`, `!chunk.execute()`, or `flow < 0`, skipping `Run::finish()` (the only synchronization of `m.cs` and `m.copy`). Upon return, `QfnRead::finish()` immediately called `refill(e)` into those borrowed slots.
- **Fix:** Declared a `Run::execute()`-scoped `StreamDrain` RAII guard before `mmq::iota(...)` and the chunk loop. On any early exit (cancel or error), `Chunk` is destroyed first (`~IssuerJoin()`, `~RouteSnapshot()`, `~StagerDone()`), and then `~StreamDrain()` synchronizes `m.cs`, `m.copy`, and `m.cpu_s` (matching `lifecycle.cpp`) while `Run::on_device` is still active. Once `finish()` succeeds on the normal path, `drain.active = false` disarms the guard (**0 extra stream syncs on the normal path**).

---

## 3. Build, `ptxas`, and Artifact Provenance (SHA-256)

- **Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`, `46,176,596,756` B):** `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48`
- **Expert Profile (`data/profiles/qwen4exp-40x256.prof`):** `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b`
- **`sm_120a` build (`nvcc 13.1.115`, GCC 15.2.0, `-DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -Xptxas=-v`):**
  - Patched `basalt` (`2d37ba0277`): `2a190d0cd2a0bca95fcf1f837f90d7b3779c69baa5c791265ce5779ef03c7408`
  - Base `basalt` (`c941b79d2`): `8884160590b997aed36f9670d76bffcb531bf2acf40959675fb8cd0e4dab7ed2`
  - `prefill_cancel_sync_test`: `f35ea0d28473af8d23c5f38e97815c3fff764f18d837135f02b09ab74548e097`
  - **`.cu`/`.cuh` diffs:** `0` (`0` new `ptxas` spills / `0 B` new stack).
- **`sm_121a` build (`nvcc 13.0.88`, GCC 13.3.0, `-DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON -Xptxas=-v`):**
  - Patched `basalt` (`642ef8f63e`): `f4b2990b89778820502db1257ad5e7437e2e37c6004195024f11a1b78a7a9420`
  - Base `basalt` (`81ec9cc45`): `6ee4f41a27157199a8f492475c4d886f527001df2fe682df0a770af94677680e`
  - `prefill_cancel_sync_test`: `5bb7fca1a40aa5de225467d1af00f31a85cc264eeef78e4f083ec29bc4f0016f`
  - **`.cu`/`.cuh` diffs:** `0` (`0` new `ptxas` spills / `0 B` new stack).

---

## 4. Verification Results

### 4.1 Unit Test (`prefill_cancel_sync_test`)

Enqueues a 50 ms `cudaLaunchHostFunc` delay on `m.cs` before `Prefill::run()` over a borrowed device buffer, then verifies `cudaStreamQuery(cs) == cudaSuccess` and callback completion immediately upon `Prefill::run()` returning `false`:

| Architecture / GPU | `cancel_should_stop` | `abort_chunk_execute` |
|---|---|---|
| `sm_120` (RTX PRO 6000 Blackwell 96 GB) | **PASS** (`err='cancelled'`, stream idle immediately on return) | **PASS** (`err='token_embd.weight is missing'`, stream idle immediately on return) |
| `sm_121` (NVIDIA GB10 DGX Spark 121 GiB) | **PASS** (`err='cancelled'`, stream idle immediately on return) | **PASS** (`err='token_embd.weight is missing'`, stream idle immediately on return) |

### 4.2 Exact Greedy Token-ID Identity, Normal-Path Speed, and Live Telemetry

All runs evaluated 3 deterministic greedy (`temperature=0`, 64 tokens each = 192 tokens total) prompts against pinned Pack B-Q6K (`abb82cb584`) and `qwen4exp-40x256.prof` (`ac2ea854`):

| Arch / GPU (Clock State) | Mode | Base (`tok/s`) | Patched (`tok/s`) | Speed Delta | Exact Greedy Token-ID Identity (`vs spec0` / `vs base`) | Live SM Clock & Power |
|---|---|---:|---:|---:|---|---|
| `sm_120` RTX PRO 6000 96 GB (`stock: true`, `600 W` power limit) | `--spec 0` | `249.46` | `249.61` | `+0.06%` | `0/192` / `0/192` token-ID diffs | `2,610 MHz`, `119.28 W` |
| `sm_120` RTX PRO 6000 96 GB (`stock: true`, `600 W` power limit) | `--spec 8 --drafter dflash2-nvfp4` | `772.72` | `768.52` | `-0.54%` | `0/192` / `0/192` token-ID diffs | `2,610 MHz`, `91.71 W` |
| `sm_120` RTX PRO 6000 96 GB (16 GB reserve-emulated: `--vram-reserve-mib 80000 --expert-cache 6800 --kv k8v5`, 15,364 MiB VRAM) | `--spec 8 --drafter mtp` | `460.02` | `457.16` | `-0.62%` | `0/192` / `0/192` token-ID diffs | `2,617 MHz`, `102.41 W` |
| `sm_121` DGX Spark GB10 121 GiB (**`2,200 MHz` SM clock limit, `stock: false`**) | `--spec 0` | — | `53.68` | — | `0/192` token-ID diffs | `2,184 MHz`, `22.75 W` |
| `sm_121` DGX Spark GB10 121 GiB (**`2,200 MHz` SM clock limit, `stock: false`**) | `--spec 8 --drafter dflash2-nvfp4` | — | `182.98` | — | `0/192` token-ID diffs | `2,184 MHz`, `16.09 W` |
| `sm_121` DGX Spark GB10 121 GiB (**`2,200 MHz` SM clock limit, `stock: false`**) | `--spec 8 --drafter mtp` | — | `158.81` | — | `0/192` token-ID diffs | `2,184 MHz`, `16.51 W` |

> **Clock disclosure:** RTX PRO 6000 (`sm_120`) ran at stock clocks (`600 W` power limit, live `2,610–2,617 MHz`). All DGX Spark GB10 (`sm_121`) measurements ran under a `2,200 MHz` SM clock limit (`stock: false`, live `2,184 MHz`, max `3,003 MHz`).

### 4.3 Live Loan-and-Cancel Serve Test + Post-Cancel Follow-Up Parity

Both `sm_120` (16 GB reserve-emulated on `qwen4-nvfp4-opt-candidates` `2d37ba0277`: `--vram-reserve-mib 80000 --expert-cache 6800 --kv k8v5 --drafter mtp --spec 8 --max-running 1 --max-context 40960`, borrowing **4,486 CUDA0 cache slots / 7.39 GiB**) and `sm_121` (`qwen4-nvfp4-gb10` `642ef8f63e`, borrowing **4,854 CUDA0 cache slots / 8.00 GiB**) executed two consecutive cycles of:
1. Issuing a 32,776-token prompt (`GEN 1 temperature=0 ...`) and sending `STOP` mid-prefill (`DONE ... cancel`), triggering borrowed-slot refill.
2. Immediately issuing a 64-token greedy follow-up generation (`GEN 64 temperature=0 ...`) on the same live server and comparing token IDs bit-for-bit against the uncancelled `--spec 0` reference.

- **`sm_120` (16 GB reserve-emulated, stock clocks `600 W` / `2,610–2,617 MHz`):** Cycle 1 `finish=cancel` -> follow-up `0/64` post-cancel token-ID diffs (exact greedy token-ID identity); Cycle 2 `finish=cancel` -> follow-up `0/64` post-cancel token-ID diffs (exact greedy token-ID identity).
- **`sm_121` (DGX Spark GB10, `2,200 MHz` SM clock limit, `stock: false`, live `2,184 MHz` / max `3,003 MHz`):** Cycle 1 `finish=cancel` -> follow-up `0/64` post-cancel token-ID diffs (exact greedy token-ID identity); Cycle 2 `finish=cancel` -> follow-up `0/64` post-cancel token-ID diffs (exact greedy token-ID identity).
