# Internal run: GB10 sm_121a cross-arch gate, c05ea5b2 (RC2-rebased DF2 2-bit screen + tile tail_lse) — REJECT at Tier-0

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

Equal collaborators: Lasse (`Maxrio9`) & Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

- Host: DGX Spark #2 (NVIDIA GB10 DGX Spark, 121 GiB unified, sm_121a)
- Candidate: `private lab engine @ c05ea5b2` (`opt/qwen4-rc2-df2-2bit-screen-tail-lse`): Internal run KEEP 4c32380d + 02399f7b rebased onto RC2 `6278d542` (84a9e50b), plus the single-buffered Q80Row64 sm_120a 0-spill fix in `q4df2_screen_top16_kernel`
- Parent: RC2 `6278d542`
- Toolchain: nvcc 13.0.88, GNU 13.3.0, `-DBASALT_MODELS=qwen4exp`, `CMAKE_CUDA_ARCHITECTURES=121a-real`, built via `tools/basalt_build.sh` (no `--allow-zero-kernels`)

## Verdict: REJECT (Tier-0 ptxas gate, new-kernel spill on sm_121a)

| Kernel (sm_121a) | regs | stack | spill st / ld | smem |
|---|---|---|---|---|
| `q4df2_screen_top16_kernel<false>` (c05ea5b2, single-buffered) | 39 | **8 B** | **8 B / 48 B** | 6,808 B |
| `q4df2_screen_top16_kernel<true>` (c05ea5b2) | 40 | 0 | 0 / 0 | 6,808 B |
| `q4df2_screen_score_cols_kernel<8>` | 114 | 0 | 0 / 0 | 20,480 B |
| `q4df2_screen_score_cols_kernel<16>` | 116 | 0 | 0 / 0 | 40,960 B |
| ref: `q4df2_screen_top16_kernel<false>` 4c32380d (double-buffered) | 61 | 0 | 0 / 0 | — |

Whole binary: 8,213 kernels, total spill stores 37,044 B / loads 83,176 B / stack 20,480 B against the long-standing
RC1/02399f7b/4c32380d baseline of 37,036 / 83,128 / 20,472. The delta (+8 / +48 / +8) is exactly the one
`q4df2_screen_top16_kernel<false>` instantiation. That kernel does not exist in RC2 6278d542, so this is a spill in a new kernel.
It reproduces in a standalone `nvcc` compile of `dflash2_q4.cu` with the canonical wrapper flags
(`--threads 4 -gencode arch=compute_121a,code=sm_121a`), so it is not a CMake cache/flag artifact.

The sm_120a fix (streaming a single Q80Row64 per warp iteration) removed the `<true>` spill on sm_120a (CUDA 13.4),
but on sm_121a (CUDA 13.0.88) ptxas now spills the `<false>` (non-q80p) path, which the earlier run's double-buffered variant compiled spill-free.

Per the internal run lane rules (no kernel edits on this item), the run stopped after Tier-0: no fast_gate, parity or ABBA ran, and no GPU time was spent.
RC2 6278d542 was not built because the gate failed before that step.

## Follow-up (needs a kernel change, i.e. a new internal run)

Make `q4df2_screen_top16_kernel` spill-free on **both** sm_120a and sm_121a. One option is to select double- vs single-buffered Q80Row64
per `PLANES` template / `__CUDA_ARCH__`. Re-gate Tier-0 on both arches before any GB10 ABBA. The internal run GB10 result
(+3.02% c=1, flat c=8, -124 MiB drafter on 4c32380d) has **not** been re-validated on RC2. Any merge or promotion claim also needs a later independent diff audit.

Files: `tier0_c05ea5b2_sm121.json`, `ptxas_q4df2_screen_sm121a.txt`, `harness/build_both.sh`.
