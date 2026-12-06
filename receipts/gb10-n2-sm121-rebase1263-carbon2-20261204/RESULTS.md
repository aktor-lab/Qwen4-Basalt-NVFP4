# Internal run, Spark 2 Carbon #2 WHILE and DDTree

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong.

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai) are equal collaborators.

**REJECT at Tier 0.** The candidate compiled on Spark 2 (GB10) with CUDA 13.0.88, `sm_121a`, `BASALT_MODELS=qwen4exp`, and the repository build wrapper. The wrapper required an initial CMake cache that set the model list. ccache was unavailable. The wrapper searched the build directory for the linked executable. CMake placed it under the source tree, and the static checker was run directly on the captured compiler log.

| Static gate metric | Result | Requirement |
| --- | ---: | ---: |
| Spill-bearing ptxas rows | 266 | 0 |
| Spill stores across ptxas rows | 37,036 B | 0 B |
| Spill loads across ptxas rows | 83,128 B | 0 B |
| Stack across ptxas rows | 20,472 B | 0 B |
| Maximum static shared memory | 48,128 B | ≤ 101,376 B |

Candidate `60b5cf6c73c79376f404d514e1f64e85408dc11c`. The binary SHA-256 was `5b7a44e1ae170e8cda8efacabb54d6a273a3088377f61e7a7074a61aa3d983d1`. The [prior Spark 1 receipt](../gb10-n1-sm121-rebase-1263-20261204/RESULTS.md) also reported full-build spills for parent `40b560297b` and upstream reference `af7153c7`. That historical receipt used a different audit scope for its pass. The full-build gate here establishes a resource violation and does not attribute spill changes to the candidate.

The Tier-1/2 GPU arms were gated. Exact greedy parity against `af7153c7` is unmeasured, as are before and after 8K tok/s for WHILE at c=1/4/8 and DDTree at c=1. The verdict applies to the submitted binary under the zero-spill requirement.
