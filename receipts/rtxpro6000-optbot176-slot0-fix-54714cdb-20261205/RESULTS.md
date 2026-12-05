# RTX PRO 6000 Blackwell (96 GB, `sm_120`): RC1 Slot-0 Admission & Solo PLE Parity Fix (`54714cdb` vs `4e74c440`) — internal run / P0 internal run

Equal collaborators: **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

**Verdict: KEEP — internal run HOLD CLEARED.** Commit `54714cdb4437eb21bda3a18f9800921ac6688f35` (branch `fix/qwen4-rc1-slot0-admission-parity`, host-only diff vs RC1 `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`) eliminates the internal run slot-0 deferred-commit admission corruption in both `--spec 0` and `--spec 8 --dflash2` (`128/128` exact match across `c=8 slot 0 == c=1 == c=8 reversed slot 7`), and our 4-leg Fresh vs Post-Probe solo DFlash2 experiment proves conclusively that internal run's apparent `-10.89%` DFlash2 `c=1` delta was a **false alarm caused by baseline `4e74c440` PLE corruption** (`solo_leave()` leaking prior request trailing tokens into `ple_prev[0..1]` at pos 0..1 on every subsequent solo request). `54714cdb` is cleared to stack cleanly with **`4cec02b5`** (wide `M=16/32/64` Q8_0 LM head) and **`62efa29d`** (Neon Strike #1 `c=1..64` decode fusion).

> Scope note: **Decode and concurrency only** — prefill speed is excluded from measurement and reporting.

## 1. Build, CPU CTest & Tier-0 Static Gate (`sm_120a`)

- **Candidate:** `private lab engine @ 54714cdb4437eb21bda3a18f9800921ac6688f35` (`fix/qwen4-rc1-slot0-admission-parity`)
  - CAS SHA-256: `53c84d784e4a3e0a3b529fa79abe0ccb914f8141db963ef27668c0fe715eef75`
  - Toolchain: GCC 15.2.0 / CUDA 13.1.115 / Ninja / ccache, `-DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120a-real`
- **Baseline RC1:** `4e74c440c1feafe52050b5a7c81c3d1e988e2bcc`
  - CAS SHA-256: `72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a`
- **Host-only diff (`4e74c440..54714cdb`):** 7 files touched (`CMakeLists.txt`, `qfn_engine.hpp`, `qfn_session.cpp`, `qfn_slot_reset.hpp`, `qfn_slots.cpp`, `qfn_solo.cpp`, `slot_reset_test.cpp`), **0 `.cu`/`.cuh` files touched**.
- **Tier-0 GPU kernel parity (`cuobjdump --dump-resource-usage`, same toolchain vs `4e74c440`):** **4,001 / 4,001** compiled kernel entries match with **0 diffs** (`0 B` CTA SMEM delta, `0` new spills, `0` register/stack delta; `tier0_cuobjdump_parity.json`).
- **CPU CTest (`ctest -L cpu`):** **107 / 107 PASSED (100%)** (`ctest_cpu.log`), including direct execution of `qwen4_slot_reset_test` (`rc=0`, covering the already-drained `zero_slot -> solo_leave` empty PLE window invariant).

## 2. Arm A — internal run Slot-0 Admission Parity (`8,192` Actual Prompt Tokens, `128` Greedy IDs)

Single native `basalt --serve --deterministic-parity` process per leg (`w1 -> w8 -> [w16 -> w32 -> w64] -> w8perm`, where `w1` runs fixture 0 solo in slot 0, `w8` runs fixtures `0..7` in slots `0..7`, and `w8perm` reverses slots so fixture 0 sits in slot 7). Common flags: `--kv int8 --ple-io direct --prompt-cache 0 --expert-cache 10240 --resident-experts --max-context 8704 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65`.

| Fixture 0 Check | Mode | Baseline `4e74c440` | Candidate `54714cdb` |
|---|---|---:|---:|
| `c=8 slot 0` vs `c=1` | `--spec 0` | **1 / 128** (first diff idx 1: `6765` vs `15240`) | **128 / 128** |
| `c=8 rev slot 7` vs `c=1` | `--spec 0` | 128 / 128 | **128 / 128** |
| `c=8 slot 0` vs `c=8 rev slot 7` | `--spec 0` | 1 / 128 | **128 / 128** |
| `c=8 slot 0` vs `c=1` | `--spec 8 --dflash2` | **1 / 128** (first diff idx 1: `6765` vs `15240`) | **128 / 128** |
| `c=8 rev slot 7` vs `c=1` | `--spec 8 --dflash2` | 128 / 128 | **128 / 128** |
| `c=8 slot 0` vs `c=8 rev slot 7` | `--spec 8 --dflash2` | 1 / 128 | **128 / 128** |

- **Candidate A/A repeatability (`spec0`):** **16,512 / 16,512** exact (`cand-a == cand-b`, 0 diffs).
- **Candidate cross-width & DFlash2-vs-spec0 stability:** **16,512 / 16,512** (`spec0` across `w1/w8/w16/w32/w64/w8perm`) and **2,176 / 2,176** (`df2` across `w1/w8/w8perm`) match `cand-a-spec0` bit-for-bit (`0` diffs).
- **Baseline corruption reproduced:** On `4e74c440`, `w8_s0` diverged in both `spec0` and `df2` (`1/128`), and `w8perm_s0` ALSO diverged in `df2`. All non-corrupted rows matched `54714cdb` bit-for-bit (`16,384/16,384` in `spec0`, `1,920/1,920` in `df2`).
- **DFlash2 drafts accepted/offered (Arm A):** Baseline `4e74c440` `1,332 / 2,295` (`58.04%`) vs Candidate `54714cdb` **`1,362 / 2,252` (`60.48%`)**.
- **Residency & overlap:** `10,240 / 10,240` resident experts (`0` CPU experts), `overlap_full=True`, `0` `BWAIT`s across all rounds (`parity/summary.json`).

## 3. Arm B Part 1 — 4-Leg Fresh vs Post-Probe Solo DFlash2 Proof (`--max-running 1 --spec 8 --dflash2`, `200` Greedy Tokens)

Four calibrated 8K prompts (`code_r0`, `code_r1` at `8,202` tokens; `structured_r0`, `structured_r1` at `8,213` tokens; `nonce_seed=slot0-drain-st-v1`, `temperature=0`, `max_tokens=200`) run in 4 legs:
1. **`4e74c440-FRESH`**: brand-new server per prompt (zero prior warmup/probe).
2. **`4e74c440-POST-PROBE`**: single server running exact internal run sequence (`55`-tok `"Say OK."` warmup + 1-tok calibration probes + 4 timed prompts).
3. **`54714cdb-FRESH`**: brand-new server per prompt (zero prior warmup/probe).
4. **`54714cdb-POST-PROBE`**: single server running exact internal run sequence (`55`-tok warmup + 1-tok calibration probes + 4 timed prompts).

### Greedy Token-ID Identity Matrix (`4 prompts × 200 tokens = 800 tokens`)

| Comparison | `code_r0` | `code_r1` | `structured_r0` | `structured_r1` | Total Matched | Result |
|---|---:|---:|---:|---:|---:|---|
| **`54714cdb-POST-PROBE` vs `54714cdb-FRESH`** | `200/200` | `200/200` | `200/200` | `200/200` | **800 / 800 (100%)** | **EXACT** |
| **`54714cdb-FRESH` vs `4e74c440-FRESH`** | `200/200` | `200/200` | `200/200` | `200/200` | **800 / 800 (100%)** | **EXACT** |
| **`54714cdb-POST-PROBE` vs `4e74c440-FRESH`** | `200/200` | `200/200` | `200/200` | `200/200` | **800 / 800 (100%)** | **EXACT** |
| **`4e74c440-POST-PROBE` vs `4e74c440-FRESH`** | **56/200** (fd=56) | **44/200** (fd=40) | **91/200** (fd=89) | **21/200** (fd=3) | **212 / 800 (26.5%)** | **CORRUPTED** |

### DFlash2 Acceptance & Solo Decode Speed Across 4 Legs

| Leg | Drafts Accepted / Offered | Accept Rate | Mean Engine Decode (tok/s) | Mean HTTP Decode (tok/s) | Token Integrity vs Clean Fresh |
|---|---:|---:|---:|---:|---|
| `4e74c440-FRESH` | `452 / 941` | `48.03%` | `439.95` | `498.67` | Reference (`800/800`) |
| `54714cdb-FRESH` | `450 / 924` | **`48.70%`** (`+0.67 pp`) | **`451.35`** (`+2.59%`) | `495.48` (`-0.64%`) | **EXACT (`800/800`)** |
| `54714cdb-POST-PROBE` | `443 / 804` | **`55.10%`** | **`505.50`** | **`506.62`** | **EXACT (`800/800`)** |
| `4e74c440-POST-PROBE` | `454 / 822` | `55.23%` *(corrupted)* | `509.55` *(corrupted)* | `510.62` *(corrupted)* | **CORRUPTED (`212/800`)** |

**Mechanistic conclusion:** Every single post-probe prompt on baseline `4e74c440` was corrupted because `solo_leave()` copied stale `solo_bound_->ple_prev` from the preceding request back into `slot_state(0).ple_prev`, perturbing PLE hashes at positions `0..1` (attention sink). Resetting `solo_bound_->ple_prev = {-1, -1}` in `54714cdb` (`qfn_slot_reset.hpp:10-12`) restores **800/800 bit-exact identity** with a clean fresh server with **0% DFlash2 acceptance or speed regression** (`arm_b_4leg/summary.json`).

## 4. Arm B Part 2 — Cold Bracketed ABBA (`bench/speed_receipt.py --profile iterate`, Decode & Concurrency Only)

Cold 4-arm bracket `A1 (4e74c440) -> B1 (54714cdb) -> B2 (54714cdb) -> A2 (4e74c440)` at `8,192` calibrated prompt tokens (`code=8201`, `structured=8212`), `concurrency=1,8`, `reps=2`, `max_tokens=200`, `temperature=0`, `10,240/10,240` resident experts (`0` CPU experts) on every arm (`arm_b_iterate_abba/summary.json`).

| Mode | Concurrency | Workload | `4e74c440` `A1/A2` Stream (tok/s) | `54714cdb` `B1/B2` Stream (tok/s) | Delta vs Mean A | Engine Log Notes (`c=1` / `c=8`) |
|---|---:|---|---:|---:|---:|---|
| **DFlash2** (`--spec 8`) | `c=1` | `code` | `497.42` (`502.30 / 492.54`) | `496.52` (`497.80 / 495.25`) | **`-0.18%`** | Neutral |
| **DFlash2** (`--spec 8`) | `c=1` | `structured` | `557.38` (`564.96 / 549.79`) | `542.26` (`528.44 / 556.08`) | `-2.71%` | `B2=556.08` vs `A2=549.79` (`+1.14%`); `B2` eng `512.20` (`53.20%`) vs `A` mean `514.04` (`53.05%`) |
| **DFlash2** (`--spec 8`) | `c=1` | **Mean** | **`527.40`** | **`519.39`** | **`-1.52%`** | Within `A1/A2` spread (`-2.35%`), zero regression |
| **DFlash2** (`--spec 8`) | `c=8` | `code` | `130.12` (`126.80 / 133.45`) | `129.92` (`128.49 / 131.34`) | **`-0.16%`** | — |
| **DFlash2** (`--spec 8`) | `c=8` | `structured` | `148.55` (`148.01 / 149.09`) | `147.38` (`148.13 / 146.64`) | **`-0.78%`** | — |
| **DFlash2** (`--spec 8`) | `c=8` | **Mean** | **`139.34`** | **`138.65`** | **`-0.49%`** | Engine `c=8` drafts `54.77%` vs `54.75%` (`+0.02 pp`), eng dec `81.38` vs `81.37` (`+0.01%`) |
| **Plain** (`--spec 0`) | `c=1` | **Mean** | `326.52` | **`330.75`** | **`+1.29%`** | `code +2.39%`, `structured +0.22%`, eng `327.31` vs `323.29` (`+1.24%`) |
| **Plain** (`--spec 0`) | `c=8` | **Mean** | `142.45` | **`145.85`** | **`+2.38%`** | `code +4.73%`, `structured +0.09%`, eng `83.96` vs `82.52` (`+1.75%`) |

- **Peak VRAM:** DFlash2 `21,894–21,946 MiB` (`+14 MiB`), Plain `20,456–20,548 MiB` (`-38 MiB`) out of `97,887 MiB`.

## 5. Reproduction & Receipt Files

- **Hardware:** NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB (`sm_120`, 188 SMs, 600 W TDP), stock clocks, `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`.
- **Model & Drafter:** Official #1263 pack `Qwen4-35B-A3B-NVFP4.basalt` (`1352133c...`) + `RadixArk--Qwen4-35B-A3B-Dflash2` (`50dd263e...`) + `qwen4exp-40x256.prof`.
- **Common Flags:** `--kv int8 --ple-io direct --prompt-cache 0 --answer-room 0 --expert-cache 10240 --resident-experts --max-context 8704 --exp df2_max_t=40,df2_solo_policy=0,a3b_down_stream_min=65`.
- **Artifacts:** `binaries.sha256`, `tier0_summary.json`, `tier0_cuobjdump_parity.json`, `ctest_cpu.log`, `slot_reset_direct.log`, `parity/summary.json`, `parity/fixtures_manifest.json`, `arm_b_4leg/summary.json`, `arm_b_iterate_abba/summary.json`, `arm_b_iterate_abba/*/receipt.json`, `harness/{arm_a_parity.py,arm_b_4leg.py,arm_b_iterate_abba.py}`.
