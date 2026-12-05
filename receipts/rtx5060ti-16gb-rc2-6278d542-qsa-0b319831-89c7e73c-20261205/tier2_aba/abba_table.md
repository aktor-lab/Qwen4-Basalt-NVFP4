# Internal run ABBA/BAAB Table — RTX 5060 Ti 16 GB (`RTX 5060 Ti box`, `sm_120`)

- **Arm A (Baseline)**: Unified RC2 `6278d54247f6` (CAS `58785f8d`, CUDA 13.4.92 + `g++-15`)
- **Arm B (Candidate)**: `neon/rc2-6278d542-qsa-0b319831` `89c7e73cfc27` (CAS `7f2b1242`, CUDA 13.4.92 + `g++-15`)
- **Recipe**: `--kv int8 --kv-resident 0 --expert-cache 128|256 --ple-io direct --mmap-experts --ram-reserve-mib 6144 --vram-reserve-mib 1024 --spec 8 --dflash2 --exp a3b_down_stream_min=65,host_moe_plan=0,df2_max_t=16,df2_solo_policy=0`, 2K calibrated ctx + 128 new @ `--max-context 8192`
- **Orders**: ABBA (`base,cand,cand,base`) on all 6 cells; reverse-order BAAB (`cand,base,base,cand`) added on `S256 c=1,4` to separate ZFS ARC jitter (`n=4` per arm on `S256 c=1,4`, `n=2` per arm on others; 32 launches total).

| Slots | c | Metric | n/arm | A mean (med) | B mean (med) | Mean delta | Med delta | Separated >2% reg | IDs match | Stalls (A/B) | Min free VRAM (MiB) |
|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---|
| S128 | 1 | warm_agg_decode | 2 | 64.51 (64.51) | 74.06 (74.06) | +14.81% | +14.81% | no | exact | [0, 0]/[0, 0] | 11495 |
| S128 | 1 | h0_agg_decode | 2 | 53.22 (53.22) | 63.65 (63.65) | +19.60% | +19.60% | no | exact | [0, 0]/[0, 0] | 11495 |
| S128 | 1 | warm_e2e | 2 | 24.39 (24.39) | 26.29 (26.29) | +7.82% | +7.82% | no | exact | [0, 0]/[0, 0] | 11495 |
| S128 | 4 | warm_agg_decode | 2 | 34.49 (34.49) | 34.87 (34.87) | +1.10% | +1.10% | no | exact | [0, 0]/[0, 0] | 11023 |
| S128 | 4 | h0_agg_decode | 2 | 34.36 (34.36) | 34.90 (34.90) | +1.59% | +1.59% | no | exact | [0, 0]/[0, 0] | 11023 |
| S128 | 4 | warm_e2e | 2 | 28.65 (28.65) | 28.93 (28.93) | +0.97% | +0.97% | no | exact | [0, 0]/[0, 0] | 11023 |
| S128 | 8 | warm_agg_decode | 2 | 34.43 (34.43) | 34.50 (34.50) | +0.21% | +0.21% | no | exact | [0, 0]/[0, 0] | 10387 |
| S128 | 8 | h0_agg_decode | 2 | 32.94 (32.94) | 32.92 (32.92) | -0.05% | -0.05% | no | exact | [0, 0]/[0, 0] | 10387 |
| S128 | 8 | warm_e2e | 2 | 31.40 (31.40) | 31.47 (31.47) | +0.22% | +0.22% | no | exact | [0, 0]/[0, 0] | 10387 |
| S256 | 1 | warm_agg_decode | 4 | 82.52 (83.27) | 76.49 (77.79) | -7.30% | -6.58% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 11279 |
| S256 | 1 | h0_agg_decode | 4 | 75.54 (75.58) | 75.50 (75.68) | -0.04% | +0.13% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 11279 |
| S256 | 1 | warm_e2e | 4 | 27.72 (27.77) | 26.87 (27.17) | -3.06% | -2.16% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 11279 |
| S256 | 4 | warm_agg_decode | 4 | 34.14 (34.57) | 35.06 (35.11) | +2.67% | +1.57% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 10807 |
| S256 | 4 | h0_agg_decode | 4 | 34.86 (35.14) | 34.79 (35.18) | -0.21% | +0.11% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 10807 |
| S256 | 4 | warm_e2e | 4 | 28.35 (28.74) | 29.06 (29.15) | +2.49% | +1.41% | no | exact | [0, 0, 0, 0]/[0, 0, 0, 0] | 10807 |
| S256 | 8 | warm_agg_decode | 2 | 34.02 (34.02) | 34.79 (34.79) | +2.26% | +2.26% | no | exact | [0, 0]/[0, 0] | 10159 |
| S256 | 8 | h0_agg_decode | 2 | 34.93 (34.93) | 35.10 (35.10) | +0.49% | +0.49% | no | exact | [0, 0]/[0, 0] | 10159 |
| S256 | 8 | warm_e2e | 2 | 31.03 (31.03) | 31.74 (31.74) | +2.29% | +2.29% | no | exact | [0, 0]/[0, 0] | 10159 |
