# Internal run | RTX 5090 A3B HC fusion

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

Lasse (`Maxrio9` / `@lasse_ai`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`) are equal collaborators.

**REJECT at Tier 0.** The full-engine `sm_120a` compiler log violated the required zero-stack and zero-spill gate. The isolated changed HC CUDA translation unit passed the same resource thresholds. No parity or throughput result was measured on the RTX 5090.

## Comparison

| Role | Basalt lab revision |
|---|---|
| Candidate | `lane1/dflash2-wave8-hcfused-a3b` at `200a872b5d77788e0c572282785b3673910e8c68` |
| Direct parent | `aa57fa5036611b13edc4e8779e77af8eaabcc7a8` |

The candidate instantiates the persistent TMA and `mma.f16` HC fused kernel for the Qwen4-35B-A3B shape. This trial was assigned to `RTX 5090 box` (RTX 5090 32 GB, `sm_120`). GPU preflight read a 450 W power limit.

The RTX PRO 6000 box CPU build used CUDA 13.0.88, `sm_120a`, `BASALT_MODELS=qwen4exp`, a four-job build, and the shared `/scratch/ccache`. The two exact revisions were absent from the valid CAS entries at intake. The source bundle verified the direct-parent relation.

## Tier-0 compiler results

| Scope | `check-ptxas` | Compiler rows | Stack B | Spill store B | Spill load B | Max static SMEM B |
|---|---:|---:|---:|---:|---:|---:|
| Candidate Basalt, early full-build log snapshot | 1 | 2,070 | 11,376 | 1,480 | 1,684 | 44,800 |
| Candidate `hc_fused.cu`, isolated object build | 0 | 102 | 0 | 0 | 0 | 512 |

The full-build snapshot produced 262 violation messages. The `native_q6_k_staged_kernel<8, 7>` entry reported **272 B stack, 368 B spill stores and 448 B spill loads**. The BF16 `dequant_kernel<14, float, true>` entry reported **128 B stack**. Both translation units are unchanged from the direct parent. The report totals sum compiler rows in the snapshot. The build was stopped after the definitive gate failure, so those totals are lower bounds for the full build.

The isolated HC object compiled successfully. The kernel requests 100,352 B of dynamic shared memory. Adding the translation unit's maximum 512 B static allocation gives a conservative upper bound of **100,864 B**, below the 101,376 B ceiling. The 102 resource rows include both function-property and register-use lines. The maximum register count was 252.

| Evidence on RTX PRO 6000 box under `/scratch/work/hcfused/` | SHA-256 |
|---|---|
| `candidate-basalt.early.ptxas.log` | `af736880b65ef28cd5aa1084f2174d67128cadd1d992512aa2ad14ea8f5eacad` |
| `candidate-hc-only.log` | `f0a592cbfd495e1039efd40bd40dcd8544d94ba1d87d007ea541c962fb19299c` |

Both logs were evaluated with `compile_stage.py check-ptxas --max-smem 101375` to enforce the strict less-than limit. The strict engine gate failed before any qualifying CAS stage or transfer. The early stop left the parent build and parity executable unbuilt.

## GPU gates and breakthrough status

The RTX 5090 remained idle. The isolated `hc_fused_parity --a3b` run, integer-token parity in `spec 0` and DFlash2, and the 8192-token cold ABBA all remained gated on a qualifying build. Source inspection also found no `--deterministic-parity` option in either pinned revision. The queue card's `--ple-io vram` mode is absent from both pins' Qwen4 option validators. A retry of the stated protocol needs qualifying pinned artifacts that expose the required parity option and a supported, matched PLE mode. No parity-clean breakthrough or new card champion was established.
