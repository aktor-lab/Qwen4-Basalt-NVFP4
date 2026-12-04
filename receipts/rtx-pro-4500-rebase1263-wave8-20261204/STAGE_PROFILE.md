# `#1263` + Wave-8 GPU Stage Profile (`--profile --decode-timing`) on RTX PRO 4500

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

- **Command Flags:** `--spec 8 --kv int8 --ple-io direct --expert-cache 10240 --max-running 4 --exp df2_max_t=8,df2_solo_policy=0,q80p_2048=1 --decode-timing --profile`
- **Instrumentation Caveat:** Enabling `--profile` inserts stage-boundary GPU timing events inside CUDA graph capture, which forces `0 programmatic dependent launches` (vs `209` unprofiled on `40b56029` and `129` unprofiled on `6bd4e414`) and reduces solo decode rate (`297.30` / `306.93 tok/s` profiled vs `357.82 tok/s` unprofiled in `stage-profile-1263-8k-c1`). Single-GPU `Verifier::profile_report()` emits `basalt solo GPU stages (ms/window)` once `128` solo windows complete (`8k-c1`); on 4-request `8k-c4` (79 batch steps, `< 128`), `basalt batch GPU stages (ms/window)` did not trigger, while profiled aggregate `8k-c4` improved from **`477.13` (`40b56029`) to `484.23 tok/s` (`6bd4e414`, `+1.49%`)**.

## 1. Run Summary (`--profile` vs Unprofiled `--decode-timing`)

| Run Key | Binary | Flags | Cell | Mean / Agg Decode (tok/s) | Total tok/s | PDLs | Peak MiB | Stage Total (ms/window) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `stage-gpu-40b56029-8k-c1` | `40b56029` | `--profile --decode-timing` | `8k-c1` | 297.30 | — | 0 | 24,829.19 | **7.66** (128 win) |
| `stage-gpu-6bd4e414-8k-c1` | `6bd4e414` | `--profile --decode-timing` | `8k-c1` | 306.93 (`+3.24%`) | — | 0 | 24,827.19 | **7.50** (`-0.16` ms, `-2.09%`) |
| `stage-gpu-40b56029-8k-c4` | `40b56029` | `--profile --decode-timing` | `8k-c4` | 477.13 | 107.29 | 0 | 25,512.38 | — (79 steps) |
| `stage-gpu-6bd4e414-8k-c4` | `6bd4e414` | `--profile --decode-timing` | `8k-c4` | 484.23 (`+1.49%`) | 108.05 | 0 | 25,440.38 | — (79 steps) |
| `stage-profile-1263-8k-c1` | `6bd4e414` | `--decode-timing` only (unprofiled) | `8k-c1` | 357.82 | — | 129 | 24,792.19 | uninstrumented |
| `stage-profile-1263-8k-c4` | `6bd4e414` | `--decode-timing` only (unprofiled) | `8k-c4` | 520.62 | 108.60 | 129 | 25,284.19 | uninstrumented |

## 2. Side-by-Side Solo GPU Stages (`8k-c1`, 128 windows, ms/window)

| Group | Stage | `40b56029` (ms/win) | `6bd4e414` (ms/win) | Delta (ms) | Delta (%) |
|---|---|---:|---:|---:|---:|
| GDN layers | `hc-read0` | 0.65 | 0.66 | +0.01 | +1.5% |
| GDN layers | `q8+qkv/q-idx gemv` | 0.91 | 0.90 | -0.01 | -1.1% |
| GDN layers | `conv` | 0.02 | 0.02 | +0.00 | +0.0% |
| GDN layers | `ab` | 0.02 | 0.02 | +0.00 | +0.0% |
| GDN layers | `z` | 0.02 | 0.02 | +0.00 | +0.0% |
| GDN layers | `rec` | 0.37 | 0.37 | +0.00 | +0.0% |
| GDN layers | `out-proj` | 0.36 | 0.34 | -0.02 | -5.6% |
| GDN layers | `hc-read1+router` | 0.68 | 0.67 | -0.01 | -1.5% |
| GDN layers | `shared+quant` | 0.50 | 0.49 | -0.01 | -2.0% |
| GDN layers | `waitA` | 0.02 | 0.02 | +0.00 | +0.0% |
| GDN layers | `VRAM hits` | 1.53 | 1.44 | -0.09 | -5.9% |
| GDN layers | `copy+combine` | 0.06 | 0.06 | +0.00 | +0.0% |
| GDN layers | `(gap)` | 0.02 | 0.02 | +0.00 | +0.0% |
| GDN layers | `head` | 0.70 | 0.69 | -0.01 | -1.4% |
| QSA layers | `hc-read0` | 0.14 | 0.14 | +0.00 | +0.0% |
| QSA layers | `q8+kv-idx` | 0.29 | 0.29 | +0.00 | +0.0% |
| QSA layers | `k/v+norm-rope` | 0.01 | 0.01 | +0.00 | +0.0% |
| QSA layers | `kv+idx append` | 0.01 | 0.01 | +0.00 | +0.0% |
| QSA layers | `q+q-idx` | 0.02 | 0.02 | +0.00 | +0.0% |
| QSA layers | `scores+topk` | 0.12 | 0.12 | +0.00 | +0.0% |
| QSA layers | `kv-resolve` | 0.01 | 0.01 | +0.00 | +0.0% |
| QSA layers | `attention` | 0.20 | 0.19 | -0.01 | -5.0% |
| QSA layers | `gate` | 0.00 | 0.01 | +0.01 | — |
| QSA layers | `out-proj` | 0.12 | 0.11 | -0.01 | -8.3% |
| QSA layers | `hc-read1+router` | 0.23 | 0.23 | +0.00 | +0.0% |
| QSA layers | `shared+quant` | 0.16 | 0.16 | +0.00 | +0.0% |
| QSA layers | `waitA` | 0.01 | 0.01 | +0.00 | +0.0% |
| QSA layers | `VRAM hits` | 0.48 | 0.47 | -0.01 | -2.1% |
| QSA layers | `copy+combine` | 0.02 | 0.02 | +0.00 | +0.0% |
| QSA layers | `(gap)` | 0.00 | 0.00 | +0.00 | — |
| Summary | **Total GPU window (`128` win)** | **7.66** | **7.50** | **-0.16** | **-2.09%** |
| Graph | `graph launch` (GPU side) | 0.012 | 0.010 | -0.002 | -16.7% |
| Host | `stage+ple` | 0.096 | 0.072 | -0.024 | -25.0% |
| Host | `commit` | 0.067 | 0.065 | -0.002 | -3.0% |
| Host | `profile read` | 0.015 | 0.014 | -0.001 | -6.7% |
| Host | `graph launch` (host side) | 0.014 | 0.012 | -0.002 | -14.3% |
| Graph | `graph start->layer0` | 0.011 | 0.011 | +0.000 | +0.0% |

## 3. Verbatim Engine Profile & Timing Lines

### `stage-gpu-40b56029-8k-c1`
```
basalt serve: prompt chunk auto: 8448 tokens, a 256-slot ring
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 1136 ms (7213.0 tok/s), 128 generated in 542 ms (236.2 tok/s), drafts accepted 74 of 128, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 831 ms (9860.3 tok/s), 128 generated in 496 ms (257.8 tok/s), drafts accepted 73 of 146, 0 checkpoints
basalt solo GPU stages (ms/window): GDN layers: hc-read0 0.65 q8+qkv/q-idx gemv 0.91 conv 0.02 ab 0.02 z 0.02 rec 0.37 out-proj 0.36 hc-read1+router 0.68 shared+quant 0.50 waitA 0.02 VRAM hits 1.53 copy+combine 0.06 (gap) 0.02 head 0.70 | QSA layers: hc-read0 0.14 q8+kv-idx 0.29 k/v+norm-rope 0.01 kv+idx append 0.01 q+q-idx 0.02 scores+topk 0.12 kv-resolve 0.01 attention 0.20 gate 0.00 out-proj 0.12 hc-read1+router 0.23 shared+quant 0.16 waitA 0.01 VRAM hits 0.48 copy+combine 0.02 (gap) 0.00 | total 7.66 ms/window over 128 windows | graph launch 0.012 ms/window | host ms/window: peer/copy sync 0.002 profile read 0.015 host sample 0.000 run tail 0.000 commit 0.067 emit 0.000 draft stage 0.000 draft launch 0.000 draft wait 0.000 draft sync 0.000 draft prof read 0.000 run entry 1770387.603 stage+ple 0.096 dm_sync 0.000 peer launch 0.000 graph launch 0.014 adapt join 0.000 observe 0.000 apply_pending 0.000 window/penalty 0.000 adapt thread 0.000 commit GPU 0.000 commit>draft 0.000 verify>commit 0.000 | graph start->layer0 0.011 ms
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 837 ms (9793.0 tok/s), 128 generated in 322 ms (397.9 tok/s), drafts accepted 96 of 139, 0 checkpoints
```

### `stage-gpu-6bd4e414-8k-c1`
```
basalt serve: prompt chunk auto: 8448 tokens, a 256-slot ring
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 1128 ms (7260.5 tok/s), 128 generated in 527 ms (242.8 tok/s), drafts accepted 74 of 134, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 833 ms (9840.2 tok/s), 128 generated in 479 ms (267.2 tok/s), drafts accepted 72 of 128, 0 checkpoints
basalt solo GPU stages (ms/window): GDN layers: hc-read0 0.66 q8+qkv/q-idx gemv 0.90 conv 0.02 ab 0.02 z 0.02 rec 0.37 out-proj 0.34 hc-read1+router 0.67 shared+quant 0.49 waitA 0.02 VRAM hits 1.44 copy+combine 0.06 (gap) 0.02 head 0.69 | QSA layers: hc-read0 0.14 q8+kv-idx 0.29 k/v+norm-rope 0.01 kv+idx append 0.01 q+q-idx 0.02 scores+topk 0.12 kv-resolve 0.01 attention 0.19 gate 0.01 out-proj 0.11 hc-read1+router 0.23 shared+quant 0.16 waitA 0.01 VRAM hits 0.47 copy+combine 0.02 (gap) 0.00 | total 7.50 ms/window over 128 windows | graph launch 0.010 ms/window | host ms/window: peer/copy sync 0.001 profile read 0.014 host sample 0.000 run tail 0.000 commit 0.065 emit 0.000 draft stage 0.000 draft launch 0.000 draft wait 0.000 draft sync 0.000 draft prof read 0.000 run entry 1770561.845 stage+ple 0.072 dm_sync 0.000 peer launch 0.000 graph launch 0.012 adapt join 0.000 observe 0.000 apply_pending 0.000 window/penalty 0.000 adapt thread 0.000 commit GPU 0.000 commit>draft 0.000 verify>commit 0.000 | graph start->layer0 0.011 ms
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 834 ms (9825.0 tok/s), 128 generated in 312 ms (410.8 tok/s), drafts accepted 95 of 127, 0 checkpoints
```

### `stage-gpu-40b56029-8k-c4`
```
basalt serve: prompt chunk auto: 8448 tokens, a 256-slot ring
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt batch: slot 0 takes 8192 tokens (copied in 0.5 ms)
basalt batch: slot 1 takes 8191 tokens (copied in 0.5 ms)
basalt batch: slot 2 takes 8191 tokens (copied in 0.4 ms)
basalt batch: slot 3 takes 8191 tokens (copied in 0.5 ms)
basalt verify: captured the batch window for 4 rows (6.0 MiB)
basalt verify: captured the batch window for 8 rows (4.0 MiB)
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 836 ms (9796.4 tok/s), 128 generated in 1802 ms (71.0 tok/s), drafts accepted 59 of 68, 0 checkpoints
basalt verify: captured the batch window for 6 rows (4.0 MiB)
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 1138 ms (7196.5 tok/s), 128 generated in 3605 ms (35.5 tok/s), drafts accepted 53 of 77, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 828 ms (9898.7 tok/s), 128 generated in 2718 ms (47.1 tok/s), drafts accepted 54 of 77, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 828 ms (9895.2 tok/s), 128 generated in 1073 ms (119.3 tok/s), drafts accepted 57 of 79, 0 checkpoints
```

### `stage-gpu-6bd4e414-8k-c4`
```
basalt serve: prompt chunk auto: 8448 tokens, a 256-slot ring
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 1-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 0 programmatic dependent launches
basalt batch: slot 0 takes 8192 tokens (copied in 0.5 ms)
basalt batch: slot 1 takes 8191 tokens (copied in 0.5 ms)
basalt batch: slot 2 takes 8191 tokens (copied in 0.4 ms)
basalt batch: slot 3 takes 8191 tokens (copied in 0.7 ms)
basalt verify: captured the batch window for 4 rows (8.0 MiB)
basalt verify: captured the batch window for 8 rows (4.0 MiB)
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 829 ms (9880.4 tok/s), 128 generated in 1793 ms (71.4 tok/s), drafts accepted 59 of 68, 0 checkpoints
basalt verify: captured the batch window for 6 rows (8.0 MiB)
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 1125 ms (7281.1 tok/s), 128 generated in 3587 ms (35.7 tok/s), drafts accepted 53 of 77, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 832 ms (9847.1 tok/s), 128 generated in 2700 ms (47.4 tok/s), drafts accepted 54 of 77, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 831 ms (9853.3 tok/s), 128 generated in 1057 ms (121.1 tok/s), drafts accepted 57 of 79, 0 checkpoints
```

### `stage-profile-1263-8k-c1`
```
basalt serve: prompt chunk auto: 8448 tokens, a 256-slot ring
basalt verify: captured the 1-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 1-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 1114 ms (7355.8 tok/s), 128 generated in 373 ms (343.6 tok/s), drafts accepted 86 of 121, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 836 ms (9800.9 tok/s), 128 generated in 448 ms (285.6 tok/s), drafts accepted 69 of 134, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 838 ms (9776.4 tok/s), 128 generated in 288 ms (444.3 tok/s), drafts accepted 95 of 131, 0 checkpoints
```

### `stage-profile-1263-8k-c4`
```
basalt serve: prompt chunk auto: 8448 tokens, a 256-slot ring
basalt verify: captured the 1-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 1-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 2-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 3-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 4-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 5-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 6-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 7-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt verify: captured the 8-token window (upload no error, sync no error), 129 programmatic dependent launches
basalt batch: slot 0 takes 8192 tokens (copied in 0.5 ms)
basalt batch: slot 1 takes 8191 tokens (copied in 0.4 ms)
basalt batch: slot 2 takes 8191 tokens (copied in 0.5 ms)
basalt batch: slot 3 takes 8191 tokens (copied in 0.5 ms)
basalt verify: captured the batch window for 4 rows (2.0 MiB)
basalt verify: captured the batch window for 8 rows (4.0 MiB)
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 833 ms (9838.6 tok/s), 128 generated in 1753 ms (73.0 tok/s), drafts accepted 59 of 68, 0 checkpoints
basalt verify: captured the batch window for 6 rows (2.0 MiB)
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 1186 ms (6909.7 tok/s), 128 generated in 3477 ms (36.8 tok/s), drafts accepted 58 of 69, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 833 ms (9837.2 tok/s), 128 generated in 2653 ms (48.2 tok/s), drafts accepted 54 of 77, 0 checkpoints
basalt serve: prompt 8192 tokens = 0 reused + 8192 read in 833 ms (9829.2 tok/s), 128 generated in 983 ms (130.2 tok/s), drafts accepted 57 of 83, 0 checkpoints
```

