# RTX 5060 Ti 16 GB (`RTX 5060 Ti box`): Internal run, Basalt `--serve` slot-0 restore fix

Equal collaborators: **Lasse (`Maxrio9`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**.

> [!IMPORTANT]
> **Verdict: PASS with two host-side C++ fixes.** No kernel is involved. Both fixes are host-side C++ changes.
>
> - **Gate.** `--deterministic-parity` DF2 vs `--spec 0` is exact for both profiles (`2a49b086`, `ac2ea854`) and in both request orders. The gate covers `c=1` (solo), `bgen4` and `bgen8`, and includes back-to-back `bgen8` rounds. It passes on 6278d542 + fix and on RC3 + fix:
>   - G1: 6,084/6,084 and 6,156/6,156 tokens.
>   - G2: 5,828/5,828 and 5,900/5,900 tokens.
>   - 98/98 streams.
> - **Regression check.** Slot 0's first row equals the fresh-engine value in every round, for both profiles.
> - **Decode ABBA.** Old vs new on the shipped det=0 config is within −0.52%…+1.10% for every workload at `c=1` and `c=8`. That is noise.
> - **Isolation.** There is no content leak. Text, KV and draft state from an earlier request never reach a later one. The effect was a compute-path choice only.

Internal run (from the internal run follow-up). Board: `RTX 5060 Ti box`.

## Root cause

There are two causes, and both sit in the qwen4exp `--serve` host code. Both make slot 0's windows switch between the verifier's **solo windows** and **batch windows**. With partial expert residency (16 GB, `--mmap-experts`, expert cache plus CPU misses), the two kinds of window round differently. On full residency (PRO 6000, GB10) they are bitwise equal, which is why only 16 GB shows the problem.

1. **Stale running-slot count (the history leak, the earlier run's repro).**
   - `QfnEngine::slots_running_` (`src/models/qwen4exp/serve/qfn_engine.hpp:556`) is written only by `round_begin`, in `batch.cpp:49`. It keeps the last batch round's slot count after the round ends.
   - The next request read in slot 0 then fails the `slots_running_ > 1` test in `solo_enter` (`qfn_solo.cpp:16`). So its first window runs as a one-row batch window instead of the solo window that a fresh engine uses.
   - Result: the same prompt answered differently after a batch round than before one, from token 1:
     - `2a49b086`: −0.432898 → −0.351512.
     - `ac2ea854`: −0.373966 → −0.408235.
   - The temporary FNV hash logging (`DBG360`) showed slot 0's GDN, PLE, KV, indexer and R state bitwise identical after the read in both rounds. Only the window path differed.
   - **Fix `a9a12277`:** `slot_read` (`qfn_slots.cpp`) sets `slots_running_ = 1` when it reads a prompt and no other slot is decoding (`!r.others`). That is the fresh-engine state.
2. **Solo-window switch at the end of a batch stream (the `ac2ea854` `bgen4` split at token 245).**
   - The `Others` guard in `slot_read` (`qfn_slots.cpp:350`) clears `read_others_` after every read. Once the other slots finish, `round_begin(1)` sets `slots_running_ = 1`, and `solo_enter` accepts the remaining slot partway through its stream.
   - Under DF2, slot 0 of the `bgen4` round needs 154 windows, against 146–147 for slots 1–3, so it decodes alone for its last ~7 windows. Under `--spec 0`, all four slots take 255–256 windows and finish together.
   - So only the DF2 arm switches paths, at token ~243. That is the split internal run reported, still present after fix 1: 6,145/6,156 and 5,889/5,900 (`gate/a9a12277-gate.json`).
   - **Fix `ea100a1e`:** under `--deterministic-parity` only, a slot whose request has run a batch window stays on batch windows until its next prompt read. The fix adds a per-slot `batch_won_` flag: it is set in `slot_windows`, cleared in `slot_read`, and checked in `solo_enter`. Default mode (no flag) keeps the faster solo windows for a lone slot.
   - The `DBG360` hook fires only at the window right after the read, so it cannot show the late switch directly (`p4-dbg-B-df2`). The evidence is the gate: it goes from FAIL to PASS when the only change is `solo_enter` refusing on that flag.

| Build | Base | Commits | Binary (`sm_120a`) |
|---|---|---|---|
| `slot0-restore-fix` | 6278d542 | `a9a12277`, `ea100a1e` | `8ee1a06a…` (fix 1 only: `6e8c2a51…`) |
| `slot0-restore-fix (RC3)` | RC3 `64e8fc2a` | `cd4b39af`, `30348c81` (cherry-picks) | `3630b9b6…` (fix 1 only: `4a4dfb1e…`) |

## Setup

| Component | SHA-256 |
|---|---|
| Pack `Qwen4-35B-A3B-NVFP4.basalt` @ `85d2c8607e` | `40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9` |
| Profile A `2a49b086` (shipped) | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |
| Profile B `ac2ea854` | `ac2ea85465dc54f66cd829cc1d9bbfb322978048c5c14a6d506136bb38c5a40b` |
| Drafter RadixArk DFlash2 (`--dflash2`) | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| Stock 6278d542 (CAS, repro) | `5ff94f81129f430f66fc1c5dcabb586f1bf0ceb068ec767ceeec31ecc8c74221` |
| 6278d542 rebuilt, same toolchain ("old" arm of the ABBA) | `963a23b8fd3763e5a0d19a31297139f939d8a876a0438abcb0458e94d81c24af` |
| 6278d542 + `a9a12277` | `6e8c2a5110ed353429f93dcfbfd707c9097d7f15b0af571ce619bc73ba9f0b17` |
| 6278d542 + `a9a12277` + `ea100a1e` (**final**) | `8ee1a06abfd9390138e2e8000fed6b303c1a3f40115b36f8622a29120b4b103e` |
| RC3 + `cd4b39af` | `4a4dfb1e0cd24fa595efe7c00b0c41ba46277a069ff899299312310d2075e784` |
| RC3 + `cd4b39af` + `30348c81` (**final RC3**) | `3630b9b6aed86f7931079604e1564ec9a420ab401a3ca5824306ea2fb523ffee` |
| Stock RC3 (CAS) | `52d1c4d6a0aadf0613351e92ffa5daebf80e1e6e46b021b185ad50730bfa36d0` |
| Debug build (`DBG360` hash hooks, not shipped) | `4c8f16c548ec406e05393482d658f9aed1764850a6ccf31ec303f541e76bb10d` |

- **Hardware:** `RTX 5060 Ti box` only (RTX 5060 Ti 16 GB, driver 595.71.05).
  - Each container sees `/dev/nvidia0` and asserts that `/dev/nvidia1` is absent, with `CUDA_VISIBLE_DEVICES=0`. GPU 1, the Vault and `jarvis_modelle.py` were not touched.
  - Root stayed at ≥ 16 GB free; a guard checked it every second.
  - Stock clocks. Read once after the last timed run, read-only: `0, NVIDIA GeForce RTX 5060 Ti, 180.00 W, 180.00 W, 180.00 W, 3090 MHz` (power.limit, default_limit, max_limit, clocks.max.sm).
- **Config:** the internal run shipped 16 GB args. They are `--max-running 8 --expert-cache 5600 --kv int8 --prompt-cache 0 --mmap-experts --exp a3b_down_stream_min=65,df2_max_t=8` plus the rest; see `harness/cfg/`. DF2 arms use `--spec 8 --dflash2`. Reference arms use `--spec 0`.
- **Sandbox:** the same as internal runs (`harness/run360.sh`): rootless Docker, `--read-only --network=none --memory=15g`, glibc 2.44 overlay.
- **Wire:** the native `--serve` wire, exact 8,192-token prompts, greedy, `logprobs=5` on every request (`harness/measure360.py`).

### Deviations

- **Build host.** The task says to build on RTX 5060 Ti box. RTX 5060 Ti box has no CUDA toolchain, and the playbook bans builds on `RTX 5060 Ti box`. All engine binaries were therefore built on **RTX PRO 6000 box** (`sm_120a`, CUDA 13.1, Ninja Release, `BASALT_MODELS=qwen4exp`) and copied to RTX 5060 Ti box with hashes checked. Nothing was built on CPU host.
  - The ABBA compares two binaries from that same toolchain, so the toolchain does not bias it.
  - CUDA 13.1 differs from the stock CAS build (13.4).
- **GB10 scope runs** used the bundled `85d2c8607e` pack, because the legacy `4c3f4dbf3b` pack is not on DGX Spark #1. The det=1 arms ran without `--vram-elastic`, which `--deterministic-parity` refuses.
- **No stock-RC3 repro.** I did not run a separate before-fix repro on stock RC3. The RC3 lane carries the same code (`cd4b39af` and `30348c81` cherry-pick cleanly), and the RC3 gate passes.

## 1. Exact gate (`gate/`, `harness/gate360.sh`, `harness/gatecheck360.py`)

Each launch is one fresh process per (order, profile, arm), with `--deterministic-parity`, 256 greedy tokens and `logprobs=5`.

- **G1** (profiles `2a49b086` then `ac2ea854`): solo W0..W3, `bgen4`, `bgen8`, `bgen8` (back to back), solo W0.
- **G2** (profiles `ac2ea854` then `2a49b086`): `bgen8`, `bgen4`, solo W0..W3, `bgen8`.

| Binary | Order | Profile | Tokens DF2 = spec 0 | Streams exact | Slot-0 W0 row 0 in every round | Verdict |
|---|---|---|---|---|---|---|
| 6278d542 + fix 1 (`6e8c2a51`) | G1 | A `2a49b086` | 6,084/6,084 | 25/25 | −0.432898 = fresh | PASS |
| | G1 | B `ac2ea854` | 6,145/6,156 | 24/25 (`bgen4` s0 @245) | −0.373966 = fresh | **FAIL** |
| | G2 | A | 5,828/5,828 | 24/24 | = fresh | PASS |
| | G2 | B | 5,889/5,900 | 23/24 (`bgen4` s0 @245) | = fresh | **FAIL** |
| **6278d542 + fix 1 + 2 (`8ee1a06a`)** | G1 | A | **6,084/6,084** | 25/25 | = fresh | **PASS** |
| | G1 | B | **6,156/6,156** | 25/25 | = fresh | **PASS** |
| | G2 | A | **5,828/5,828** | 24/24 | = fresh | **PASS** |
| | G2 | B | **5,900/5,900** | 24/24 | = fresh | **PASS** |
| **RC3 + fix 1 + 2 (`3630b9b6`)** | G1 | A | **6,084/6,084** | 25/25 | = fresh | **PASS** |
| | G1 | B | **6,156/6,156** | 25/25 | = fresh | **PASS** |
| | G2 | A | **5,828/5,828** | 24/24 | = fresh | **PASS** |
| | G2 | B | **5,900/5,900** | 24/24 | = fresh | **PASS** |

On stock 6278d542 the same back-to-back check fails, as in internal run. Slot 0's row 0 moves after the first batch round (A −0.432898 → −0.351512, B −0.373966 → −0.408235), and DF2 and `--spec 0` disagree depending on the order (`scope/results/`, `logs/`).

## 2. Decode ABBA, old vs new (`abba/`, `harness/abba2.sh`, `harness/abba360.py`)

- **Arms:** old = 6278d542 rebuilt (`963a23b8`); new = final fix (`8ee1a06a`).
- **Config:** the shipped 16 GB config (profile `2a49b086`, external DF2, no `--deterministic-parity`). `c=1` uses 6,300 slots and `c=8` uses 5,600.
- **Method:** one 32-token warmup, then prose, code, conv and structured × 2 reps, 8,192-token prompts and 256 tokens each, run in A1 B1 B2 A2 order.
- **Metric:** decode tok/s = mean of the A arms vs mean of the B arms.

| c | prose | code | conv | structured |
|---|---|---|---|---|
| 1 | 103.48 → 104.62 (+1.10%) | 100.59 → 100.57 (−0.02%) | 101.63 → 101.17 (−0.45%) | 122.64 → 122.28 (−0.29%) |
| 8 | 193.37 → 193.41 (+0.02%) | 180.93 → 179.99 (−0.52%) | 182.59 → 183.31 (+0.39%) | 199.30 → 200.32 (+0.51%) |

- The A arms are token-identical to each other (A1 = A2), and so are the B arms (B1 = B2), at both `c`. No launch was preempted, and no launch crashed.
- At `c=1`, old and new give the same tokens.
- At `c=8`, old and new differ in stream 0 after the first round, as intended: the fix returns slot 0 to the fresh-engine path.
- An earlier ABBA with fix 1 only (`abba/abba-a9a12277.json`) was also flat, at −0.28%…+0.91%.

## 3. Scope and isolation (from the first report)

- **Affected:** 16 GB partial residency only.
- **Not affected:** RTX PRO 6000 (public 96gb preset on d3ddafb4 `9bb44325`) and GB10 DGX Spark #1 (public preset on cea5baa9 `c891d264`, profile `2a49b086`, RadixArk drafter). On both, DF2 and `--spec 0` at det 0 and det 1 are bitwise history-independent, and DF2 = `--spec 0` on 2,601/2,601 tokens each (`scope/`).
- **Isolation (marker test, 16 GB, both profiles, det=1, DF2 and spec 0).**
  - Setup: an 8,192-token prompt repeating the made-up word "Vexmortlund" (ids 629 325 89417 81809), run in slot 0, and in another round in all 8 slots.
  - The request that follows in slot 0 is bitwise identical, ids and top-5 logprobs, to the same request after a round of ordinary prompts. It contains 0 marker tokens in its picks or top-5.
  - Only *whether* a batch round ran mattered, never *what* it contained.
- **Public numbers.**
  - 16 GB `c=4`/`c=8` rows: slot 0's first row took the batch-window path in 11 of 12 rounds per launch.
  - The published 3,938/3,938 det gate is order-dependent on stock.
  - Unaffected: `c=1` rows (`--max-running 1`), aktor-verify rows, and all full-residency cards.

## Files

- `harness/`: launch and analysis scripts and every config used.
- `gate/`: the per-binary gate verdicts.
- `abba/`: the ABBA summaries.
- `logs/rtx5060ti-logs.tar.gz` (not published): every RTX 5060 Ti box launch (JSON rows with ids and logprobs, wire, engine stderr, GPU samples).
- `scope/`: the PRO 6000 and GB10 logs, results and hashes.
- `hashes-rtx5060ti.txt`: the RTX 5060 Ti box hashes.
- `provenance.json`: the machine-readable provenance.
