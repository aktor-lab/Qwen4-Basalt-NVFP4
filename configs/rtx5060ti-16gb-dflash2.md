# RTX 5060 Ti 16 GB DFlash2 (`86e1b56d`) — Experimental Hold

Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)

> [!WARNING]
> **Do NOT promote to public.** These argument sets capture the non-crashing 16 GB DFlash2 configurations tested at 8K (`147.9 tok/s` `c=4`), 32K (`156.0 tok/s` `c=1`), and 128K (`121.2 tok/s` `c=1`). They remain on `experimental_hold` until (1) 16 GB partial-residency greedy parity divergence (`e128`, `e6300`, `c=4 e5600`) and solo A/A repeatability are resolved, and (2) the `c=4 df2_max_t=16` CPU-expert `SIGSEGV` in `verify batch` is fixed.

All runs require `--ple-io direct` (`--ple-io ram` exceeds the 15 GiB RAM cap loading the 20.3 GiB n-gram table).

[DFlash2 16 GB receipts and crash traces](../receipts/rtx5060ti-16gb-dflash2-20261204/RESULTS.md) · [Verified 8K/32K plain+MTP presets](rtx5060ti-16gb-8k-32k.md)
