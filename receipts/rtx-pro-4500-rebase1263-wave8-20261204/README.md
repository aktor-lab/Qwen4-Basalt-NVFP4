# RTX PRO 4500 (`sm_120`) — Basalt `#1263` + Wave-8 (`6bd4e414`) Receipt Bundle

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

See [`RESULTS.md`](RESULTS.md) for the complete verification report, [`STAGE_PROFILE.md`](STAGE_PROFILE.md) for the `--profile` stage breakdown, and [`TELEMETRY.md`](TELEMETRY.md) for per-trial NVML telemetry.

## Key Numbers (`wave8-6bd4e414`, `sm_120`, RTX PRO 4500 32 GB)

- **8K `c=1` (`df2_max_t=8,df2_solo_policy=0,q80p_2048=1`):** **`358.30 tok/s`** peak (`354.73` pooled across r1+r2; vs `3f500648`: `+29.09%` via `40b56029`, then `+0.65%` pooled / `+1.68%` r2 via `6bd4e414`)
- **8K `c=4` (`df2_max_t=8,df2_solo_policy=0,q80p_2048=1`):** **`523.00 tok/s`** aggregate decode / **`110.48 tok/s`** total (`0.34%` drift, `+0.78%` vs `40b56029`)
- **32K `c=1` (`df2_max_t=8,df2_solo_policy=0,q80p_2048=1`):** **`356.69 tok/s`** peak (`355.54` pooled, **`+2.95%`** pooled over `40b56029`)
- **32K `c=4` (`df2_max_t=8,df2_solo_policy=0`, `q80p_2048=0`, `--vram-reserve-mib 5600`):** **`491.33 tok/s`** peak aggregate decode (`480.60` pooled / `35.43` total, **`+2.16%`** pooled over `40b56029`)
- **Engine health:** `3/3` unit tests PASS (`0 stuck reads`), `209 -> 129` PDLs (`-80` router launches/step), `10,240/10,240` resident expert slots, `<=26,573.62 MiB` on `6bd4e414` (`<=26,616.38 MiB` across all `w8-vs40` brackets, `<27 GiB` cap), and `--deterministic-parity` multi-request `zero_slot` Request #2 race verified fixed (`512/512`).
