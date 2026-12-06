# Internal run: GB10 `--ple-io` direct (pread) vs mapped vs ram on RC2 6278d542 (DGX Spark #4, sm_121a)

> **Clock note (added after the clock audit):** This DGX Spark run used a 2,200 MHz GPU clock limit (`nvidia-smi -lgc`, set by a systemd unit). Any "stock clocks" wording in this folder predates the lock check and is wrong. The `"clocks": "stock"` / `stock_clocks` / `clock_policy` fields in this folder's JSON also predate the lock check and are wrong; the raw files are left unedited.

**Equal collaborators:** Lasse (`Maxrio9`) and Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`).

**Verdict: KEEP `--ple-io mapped` as the GB10 (>=96 GiB unified) PLE default.** `ram` is equivalent to within noise.
REJECT `direct` (pread) as the >=96 GiB default: it is 2–4% slower on decode, separated, across DFlash2 and Plain. Keep it only
as the low-memory fallback, because it frees about 19.5 GiB of MemAvailable.

## Setup
- One binary, no code changes, no compiles: Unified RC2 `private lab engine @ 6278d542`, CAS `717907b3b6c5…f54` (pre-built sm_121a on DGX Spark #4).
  The serve layer is a detached git worktree at 6278d542. Nothing was built.
- Arms differ ONLY in `--ple-io`: **A = direct** (pread, 4 KiB SSD reads; the RC2 binary names this mode `direct`), **B = mapped** (Q8_0 table in
  zero-copy mapped host memory, gathered by the GPU), **C = ram** (mmap with the whole table locked in RAM). 6278d542 supports `ram`.
- Common flags: `--kv int8 --prompt-cache 0 --answer-room 0 --max-running 8 --max-context 8848 --expert-cache 10240 --suffix-draft 0
  --exp a3b_down_stream_min=65,q80p_2048=1,df2_busy_slots=8,df2_busy_window=1,df2_max_t=40`. DFlash2 = `--spec 8 --dflash2`, Plain = `--spec 0`.
- Cold palindromic ABBA, A1 B1 C1 C2 B2 A2, per mode. Each leg is a fresh server. `bench/speed_receipt.py --profile iterate` at calibrated 8K
  (cal-cache hit for all 4 workloads), c=1,4,8, reps=2, 200 tok, temperature 0, prefill skipped. Every leg ran under memguard 2.5 GiB / 4 s / 1.0 GiB,
  with no competing CPU builds and no foreign GPU apps (checked before each leg). Run through `the internal benchmark runner`.

## Exact greedy parity (fast_gate Tier-1 `--quality-mode exact --parity-first`): PASS
- spec0: mapped 1,920/1,920 and ram 1,920/1,920 vs direct (c=1 x3 prompts, c=4 BGEN, c=8 BGEN; 128 tok/stream)
- spec8 (DFlash2): mapped 1,920/1,920 and ram 1,920/1,920 vs direct
- **7,680/7,680 candidate tokens bit-exact.** Cross-mode direct spec8 == spec0: 1,920/1,920.

## Per-workload results (per-stream decode tok/s, arm means; delta = candidate vs direct; `*` = separated better, `!` = separated worse)
Full table with E2E agg and ms/win: `per_workload_table.txt`. Raw data: `abba_summary.json`.

### DFlash2 (`--spec 8 --dflash2`)
| c | workload | direct | mapped | ram | mapped vs direct | ram vs direct | ram vs mapped |
|---|---|---|---|---|---|---|---|
| 1 | prose | 109.29 | 114.04 | 113.89 | +4.34%* | +4.21%* | -0.13% |
| 1 | code | 126.97 | 131.50 | 130.19 | +3.56%* | +2.53%* | -1.00% |
| 1 | conv | 141.03 | 146.40 | 146.69 | +3.80%* | +4.01%* | +0.20% |
| 1 | structured | 129.50 | 133.25 | 132.73 | +2.90%* | +2.50%* | -0.39% |
| 4 | prose | 43.77 | 45.29 | 48.19 | +3.47%* | +10.10%* | +6.40% |
| 4 | code | 47.81 | 55.64 | 49.81 | +16.38%* | +4.19% | -10.47% |
| 4 | conv | 59.91 | 60.79 | 57.17 | +1.47%* | -4.57% | -5.96%! |
| 4 | structured | 57.42 | 58.79 | 57.43 | +2.39%* | +0.03% | -2.31% |
| 8 | prose | 28.79 | 29.32 | 29.18 | +1.82%* | +1.35%* | -0.46% |
| 8 | code | 29.80 | 30.21 | 30.43 | +1.36%* | +2.11%* | +0.74% |
| 8 | conv | 28.86 | 29.85 | 29.42 | +3.43%* | +1.96%* | -1.42% |
| 8 | structured | 29.56 | 29.25 | 29.49 | -1.07%! | -0.25% | +0.82% |

Primary (unweighted prose+code+conv; structured excluded) DFlash2:
- c=1: stream mapped +3.88%* / ram +3.57%*; E2E +1.90%* / +1.67%*; ms/win -3.69%* / -2.99%*
- c=4: stream +6.75%* / +2.43%; E2E +1.03%* / +0.98%*; ms/win -0.84%* / -0.85%
- c=8: stream +2.20%* / +1.81%*; E2E +0.63%* / +0.88%*; ms/win -1.04%* / -1.25%*

### Plain (`--spec 0`)
| c | workload | direct | mapped | ram | mapped vs direct | ram vs direct | ram vs mapped |
|---|---|---|---|---|---|---|---|
| 1 | prose | 67.93 | 69.56 | 69.63 | +2.41%* | +2.51%* | +0.10% |
| 1 | code | 67.23 | 68.84 | 69.60 | +2.40%* | +3.53%* | +1.10%* |
| 1 | conv | 68.56 | 69.37 | 69.38 | +1.19%* | +1.20%* | +0.01% |
| 1 | structured | 68.49 | 69.09 | 69.52 | +0.88%* | +1.51%* | +0.63%* |
| 4 | prose | 32.75 | 37.60 | 35.11 | +14.81%* | +7.21% | -6.62%! |
| 4 | code | 38.29 | 40.76 | 40.73 | +6.44%* | +6.36%* | -0.07% |
| 4 | conv | 38.52 | 37.34 | 40.26 | -3.08%! | +4.52%* | +7.83%* |
| 4 | structured | 38.16 | 39.18 | 39.55 | +2.67%* | +3.63%* | +0.93% |
| 8 | prose | 27.25 | 27.76 | 27.86 | +1.87%* | +2.26%* | +0.38% |
| 8 | code | 28.73 | 29.45 | 29.56 | +2.51%* | +2.89%* | +0.37% |
| 8 | conv | 27.84 | 28.50 | 28.28 | +2.35%* | +1.58%* | -0.75% |
| 8 | structured | 28.47 | 28.94 | 28.94 | +1.63%* | +1.63% | +0.00% |

Primary Plain:
- c=1: stream mapped +2.00%* / ram +2.41%*; E2E +1.12%* / +1.25%*; ms/win -1.95%* / -2.34%*
- c=4: stream +5.60%* / +5.97%*; E2E +1.94%* / +2.05%*; ms/win -3.11%* / -2.95%*
- c=8: stream +2.25%* / +2.25%*; E2E +0.68%* / +0.66%*; ms/win -1.08%* / -1.29%*

c=4 per-stream medians are bimodal on GB10: per-workload swings of ±6–16% are scheduling noise, as the much smaller E2E agg and ms/win
deltas show. Judge c=4 on E2E and ms/win. On those, mapped and ram are both ahead of direct (+1.0–2.1% E2E) and tie with each other (|Δ| <= 0.16%).

## Memory (memguard: 0 kills, 0 pswpout, 12/12 valid cells and 104/104 parsed rows on every leg)
| arm | peak RSS (MiB) | min MemAvailable (MiB) |
|---|---|---|
| direct | 6,230–6,412 | 86,654–88,120 |
| mapped | 31,864–35,300 | 66,961–68,520 |
| ram | 25,238–25,433 | 67,398–68,787 |

mapped and ram hold the same real footprint: min MemAvailable is within about 0.3 GiB. RSS differs only because of how pinned versus locked pages
are counted. direct leaves about 19.5 GiB more MemAvailable.

## Recommendation: optimal GB10 >=96 GiB PLE default
`--ple-io mapped`, which is the current canonical RC2 flag and stays unchanged. It has the best DFlash2 c=1 primary result (+3.88% stream, -3.69% ms/win vs direct)
and ties ram everywhere on E2E. `ram` is an equivalent alternative. Use `direct` only when unified memory is tight (<96 GiB, or 128K-context headroom
is needed beyond about 67 GiB free).

Harness: `harness/` (run_all288.sh -> run_parity_gate288.sh -> abba288.sh -> analyze288.py).
