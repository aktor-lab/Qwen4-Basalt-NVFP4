# RTX 5060 Ti 16 GB DFlash2 (`fix/16gb-partial-residency-dflash2`, `6b8c080c`) — Verified

Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai`, `@niklaslenz_ai`)

> [!NOTE]
> **Graduated off `experimental_hold`.** `private lab engine` branch `fix/16gb-partial-residency-dflash2` (`6b8c080ce18bec4c1b0c9e0bc128169798a28b38`, binary `sha256` `8d66157a1e70cce87abaec6dc3b07269eb6622892d4d39a0155d5b7b0d74c3e1`, based on Wave-5 `388803c702`) fixed the `geometry::H` (`2560`) vs `n_embd` (`2048`) verify-buffer stride overrun and PCIe staging cap in `expert_dispatch.cpp`. Both solo `384/384` (`e128`, `e6300`) and batched `512/512` (`e5600`, `e6000`) same-residency greedy parity pass `100%` (18/18 comparisons) with zero `c=4 df2_max_t=16` crashes across `e4200`–`e6200`, and all cold 400-token runs passed `100%` cold A/A token identity.

- Mandatory flags for 16 GB / 15 GiB container hosts: `--ple-io direct --kv int8 --mmap-experts --exp df2_max_t={8|16},df2_solo_policy=0`.
- `--kv int8` frees ~1.2 GiB at 128K `c=1` and ~1.6+ GiB at 32K `c=4`, expanding non-preempted `--expert-cache` headroom (`5800` slots at `128K c=1` peaking at `99.98 tok/s`; `6100` slots at `32K c=1` peaking at `117.74 tok/s`; `6500` slots at `8K c=1` peaking at `117.94 tok/s`; `6200` slots at `8K c=4` peaking at `142.39 tok/s`).

[Verified DFlash2 + KV INT8 receipts](../receipts/rtx5060ti-16gb-kvint8-wave5-df2fix-20261204/RESULTS.md) · [Historical internal run hold trace](../receipts/rtx5060ti-16gb-dflash2-20261204/RESULTS.md) · [Plain and MTP 8K/32K/128K presets](rtx5060ti-16gb-8k-32k.md)
