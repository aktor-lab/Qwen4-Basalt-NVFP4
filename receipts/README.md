# Benchmark & Planner Receipts

Store only verified receipts with disclosed clock and power settings here. All DGX Spark runs used a 2,200 MHz GPU clock limit (nvidia-smi -lgc). RTX 5090 runs used a 450 W power limit (default 600 W). The other RTX cards had no clock or power limit configured.

Receipt types:

- Planner receipts (`basalt-plan`) verifying VRAM, KV pool, GDN state, and expert cache budgets per tier
- End-to-end server speed receipts (`code`, `prose`, `structured`, plain + drafted)
- KL / greedy-parity verification records against the full-precision reference

Recent indexed receipts:

- [DGX Spark GB10 (`sm_121a`) NVFP4 Tensor-Core `verify_attn` Qualification (`81ec9cc45`)](gb10-basalt-nvfp4-verify-attn-81ec9cc45-20261211/README.md) — `qwen4-nvfp4-gb10` (`81ec9cc45` atop `1ed0b204`, selectively ported from `jesdga95/basalt` `631600e4`/`9e0ab9b1`/`641cb6f0`): `0` `ptxas` spills/stack across 20 kernels; default `--kv int8` and `--kv q4_0` 100% bit-exact (`KL = 0.0`, `62/62` exact, `+0.82%` ABBA); strictly opt-in `--kv nvfp4` at `c=1` gains `code +3.01%`, `conv +20.50%`, `structured +27.48%` at `2,200 MHz` GPU clock limit (`-lgc 300,2200`), NIAH (`4,216` tok) & soak (`256/256`) PASS, paired quality vs `--kv fp16` matching/improving on `1ed0b204` (`--kv int8` required for `c=8`/`c=64` multi-slot batch windows).
- [Blackwell `sm_120a` & `sm_121a` Load-Time PEFT `--lora` Empirical Gate (`1ed0b204`, `39f8290b`, `e5b12041`, `b0f65f3f`, `b1221a49`)](blackwell-basalt-load-time-lora-20261211/README.md) — All 5 public `aktor-lab/basalt` branches (`0` `.cu`/`.cuh` diffs, `0` `ptxas` property diffs), default-OFF `KL = 0.0` (`555` rows) & `384` tok `GREEDY IDENTICAL` (`--spec 0/8`), ABBA `+0.011%` (`sm_120a` stock `600.00 W`) / `-0.19%` (`sm_121a` stock `3,003 MHz` max, optional `2,200 MHz` lock inactive), live `--lora omp` (`250` tensors) & `--lora hermes` (`40` tensors) `GREEDY IDENTICAL (288 tokens)` `--spec 0` vs `--spec 8` with `71.26%–72.67%` DFlash2 acceptance.
- [DGX Spark GB10 Basalt RC `5095a549d` (`qwen4-nvfp4-gb10`)](gb10-basalt-rc-5095a549d-optin-b1-prefill-20261210/README.md) — Default exact `OFF=0` (`8/8` cells `256/256` bit-exact `KL = 0.0`, `4/4` 8K/16K soak+retrieval PASS, `--deterministic-parity` refusal `rc=2`) + strictly opt-in Tier-B1 fast-lossy prefill `--exp prefill_p2=1` (`4K +33.73%`, `8K +30.23%`, `32K +14.93%`, `upper95_kl = 0.000020`, `100.00%` top-1) and `--exp prefill_l2_strip=1` (`4K +3.00%`, `8K +1.95%`, `max_kl = 0.005784`, `100.00%` top-1), `2,200 MHz` GPU clock limit disclosed.
- [DGX Spark GB10 Basalt RC `278683867` (`qwen4-nvfp4-gb10`, previous pin)](gb10-basalt-rc-278683867-20261209/README.md) — Q6_K warp-cooperative dequant, `gdn_prompt(sm_121)` 3-CTA tiling, hybrid suffix drafter ON by default (`--suffix-draft 3`, explicit `--suffix-draft 0` opt-out), `736/736` `KL = 0.0`, 4K `+2.181%` / 8K `+0.896%` prefill ABBA, NIAH `3/3`, soak `12/12`, `2,200 MHz` GPU clock limit disclosed.

Unverified probes or runs without independent checks must not be committed here.
