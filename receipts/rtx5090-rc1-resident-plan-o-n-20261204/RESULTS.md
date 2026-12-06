# RTX 5090 RC1 resident expert planner qualification

> **Power note (added after the clock audit):** This RTX 5090 run used stock clocks with a power limit 450 W (default 600 W).

**Internal run · 2026-12-04 · Tier-2 HOLD.** Exact matched-build greedy parity passed. The required cross-width and slot check failed on both builds, so the trial stopped at parity.

Equal collaborators are Lasse (Maxrio9) and Niklas Lenz (Nipale-ai / @niklaslenz_ai).

| Requested concurrency | Greedy spec 0 IDs matched | Decode ABBA tok/s, baseline → candidate |
| ---: | ---: | --- |
| 1 | 128 / 128 | Unmeasured |
| 8 | 1,024 / 1,024 | Unmeasured |
| 16 | 2,048 / 2,048 | Unmeasured |
| 32 | 4,096 / 4,096 | Unmeasured |
| 64 | 8,192 / 8,192 | Unmeasured |
| 8, reversed slots | 1,024 / 1,024 | Unmeasured |

Every generated integer ID and every per-slot SHA-256 matched within the same schedule. Baseline A/A and candidate A/A each matched 16,512 of 16,512 IDs. Matched DFlash2 at c=1 and c=8, including reversed c=8 slots, matched 2,176 of 2,176 IDs, with 1,341 of 2,225 drafts accepted per build. In the c=8 slot-0 fixture, DFlash2 and plain diverged from index 1 on both builds.

Fixture 0 generated first token ID **760** at c=8 in slot 0 and **32** at c=1 and at c=8 in reversed slot 7. The outputs differ at 125 of 128 positions. The same first-token change appeared with both binaries, both plain launches and DFlash2. The 125-of-128 difference applies to the cross-width and permutation check against the plain c=1 output. The slot 0 first token was emitted at admission in those c=8 rounds. Prior round history and slot placement were coupled in the fixture, so the exact cause of the shared divergence is unresolved.

## Configuration and evidence

- RTX 5090 32 GB, sm_120. Baseline `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`, candidate `849ba39e3b38aebdbfbe1bee58a76fe0f71f112a`. The two executable digests matched their staged CAS pins.
- Qwen4-35B-A3B NVFP4. All requests reported 8,192 input tokens, zero reused, and 128 generated. Temperature 0, seed 42, INT8 KV, direct PLE, prompt cache 0, static expert placement, deterministic BGEN grouping. The native token-ID protocol passes the full prompt and exact completion budget directly, with no Python serving-layer answer reservation.
- Plain used 64 configured slots and DFlash2 used eight. Every parity round admitted all requested slots before the first completion with zero slot waits. The engine captured a 64-row batch window in the c=64 plain parity cell. The parity admission count does not measure continuous decode overlap.
- Both builds reported 10,240 expert slots and 100% VRAM expert placement during parity. Maximum device memory sampled was 30,846 MiB with at least 1,305 MiB free. Timed c=64 residency and direct resident planner dispatch remain unverified.
- ABBA, ms/window comparisons, spread and Nsight Systems attribution were skipped at the parity stop. Nsight Systems was available and Nsight Compute was blocked on this device. The +5% breakthrough threshold remains unevaluated.

[Parity audit](parity.json) · [Generated IDs and slot digests](token-ids.json) · [Binary hashes](binaries.sha256)
