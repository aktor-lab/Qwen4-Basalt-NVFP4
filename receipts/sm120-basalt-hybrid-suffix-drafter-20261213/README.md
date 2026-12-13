# Blackwell `sm_120` Basalt Hybrid Suffix Drafter Qualification (`fa5665091`, `eee32b19b`, `7b4773dbe`, `33fbafcc4`)

**Equal Collaborators:** **Lasse (`Maxrio9` / `@lasse_ai`)** and **Niklas Lenz (`Nipale-ai` / `@niklaslenz_ai`)**

## Summary

All four `sm_120` public [`aktor-lab/basalt`](https://github.com/aktor-lab/basalt) branches now ship the host-only **Hybrid Suffix Drafter** (`--suffix-draft 3` ON by default alongside DFlash2 in `basalt --serve` and `basalt-bench`, explicit `--suffix-draft 0` opt-out; `9` host C++ files `+263/-68`, `0` `.cu`/`.cuh` files):

| Public `aktor-lab/basalt` Branch | Previous Pin | Promoted Pin | Short |
|---|---|---|---|
| `qwen4-nvfp4` | `6c202cb5c00e8676658b1584f62673922410bf6c` | `fa56650912f6119ae3171df6fd87f5fc66e8c8f4` | `fa5665091` |
| `qwen4-nvfp4-rtx5090` | `9b6605badf642efe6375aea2ffdf31ec83ecae5d` | `eee32b19b11c135a3a3687c8ab41937014dd3650` | `eee32b19b` |
| `qwen4-nvfp4-pro6000` | `aea81cd946b49815072d89de038425ed4e150eee` | `7b4773dbe46fd244e8a080c5e345c351f8b22711` | `7b4773dbe` |
| `qwen4-nvfp4-opt-candidates` | `794160923ca0e5f7c57ede54980cdfcaaae14b7c` | `33fbafcc47b419dd5ea040cf99401f1a10eee284` | `33fbafcc4` |

*(Note: `qwen4-nvfp4-gb10` already carries `--suffix-draft 3` ON by default and remains pinned at `fe4aa1ed818998f41a5008480da34a49374e6ce2`.)*

---

## CPU Unit Tests & Repository Checks (`sm_120a` atop `7b4773dbe`)

- `spec_tests`: **PASS** (`choose_over_window`, `suffix_skip_drafter`, `suffix_allow_override`, `hybrid_suffix_splice`)
- `program_header_tests`: **PASS** (`4 passed`)
- `check_stderr_logging.sh`: **PASS**
- `check_cu_includes.sh`: **PASS**

---

## Verified SHA-256 Digests

| Artifact | SHA-256 |
|---|---|
| Pack B-Q6K (`Qwen4-35B-A3B-NVFP4.basalt`) | `abb82cb584a0fa8f3a1233e935f22ba8b20c82a6f254a64573e5338733a4ed48` |
| Expert Profile (`qwen4exp-40x256.prof`) | `2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a` |
| Base `basalt` (`aea81cd94`) | `b8ecadefd335246d7fc7e965760a4197312dcae4402399b38bd3931a3fd06896` |
| Candidate `basalt` (`7b4773dbe`) | `f350591d00f76b0f3232349b7deaddc6d087f08de2b1985757ab8ef71fe5f238` |

---

## Part 1 — Batched Gate (`src/program/serve/batch_round.cpp`, NVIDIA RTX PRO 4500 Blackwell 32 GB)

- **Hardware & telemetry:** NVIDIA RTX PRO 4500 Blackwell 32 GB (`sm_120`), stock `200 W` power limit; live `nvidia-smi` `1,005–2,797 MHz`, `37.4–133.0 W`, `35–63 °C`.
- **Launch configuration:** `--kv int8 --ple-io direct --resident-experts --expert-cache 10240 --vram-reserve-mib 6200 --ram-reserve-mib 4096 --prompt-cache 0 --max-running 8 --max-context 8704 --answer-room 0`.
- **Serve `INFO` verification:** default `--suffix-draft 3` (`lookup=3`, `batch_slots=8`); explicit `--suffix-draft 0` opt-out (`lookup=0`).

### Batched Greedy Parity (`KL = 0.0`)

- `c=1`: **`8/8` exact** (`0` mismatches)
- `c=4`: **`4/4` gate + `4/4` exact suite** (`0` mismatches)
- `c=8`: **`8/8` exact suite** (`0` mismatches across `copy_edit_1`, `copy_edit_2`, `rag_verbatim`, `json_refactor`, `code_exact`, `math_exact`, `list_exact`, `isolation_cold`)
- Post-`c=8` `isolation_cold`: **exact** (`87c1fd2032130f0d`), `0` cross-request leakage.
- *Disclosure:* Open-ended concurrent-arrival `base vs base` dynamic batching exhibits 1–2 FP tie-break flips across waves while all verbatim and suffix-active prompts match 100% bitwise.

### `batch_round.cpp` Suffix Activation

| Arm | Suffix Windows | Accept Rate |
|---|---|---|
| Base (`aea81cd94`) | `5 / 401` (`1.25%`) | `95.86%` |
| Candidate (`7b4773dbe`, default `--suffix-draft 3`) | **`410 / 890` (`46.07%`)** | `95.15%` |
| Candidate (`7b4773dbe`, explicit `--suffix-draft 0`) | `0 / 160` (`0.00%`) | — |

### `c=8` 4-Leg ABBA Non-Regression (`A1 -> B1 -> B2 -> A2`, `speed_receipt.py --profile fast-iterate --concurrency 8`)

| Workload | Base (`aea81cd94`) | Candidate (`7b4773dbe`) | Delta | Separation |
|---|---:|---:|---:|---|
| `prose` | `77.215 tok/s` | `76.700 tok/s` | `-0.667%` | overlap |
| `code` | `81.205 tok/s` | `80.130 tok/s` | `-1.324%` | overlap |
| `conv` | `75.570 tok/s` | `76.170 tok/s` | `+0.794%` | overlap |
| **Unweighted mean** | `77.997 tok/s` | `77.667 tok/s` | **`-0.423%`** | **`3/3` overlap (non-regressing)** |

### Multi-Slot Soak (`64/64` HTTP 200, `0` errors / crashes / hangs)

- **Soak 1:** `32/32` HTTP 200 (`3,416` tokens in `15.28 s`, `462.4–465.9 agg tok/s`, `21.9%` suffix windows).
- **Soak 2:** `32/32` HTTP 200 (`2,800` tokens in `5.87 s`, `473.9–482.4 agg tok/s`, waves 2–4 `24/24` exact).

---

## Part 2 — Solo `c=1` Copy/Edit & `basalt-bench` ABBA (NVIDIA RTX PRO 6000 Blackwell 96 GB)

- **Hardware & provenance:** NVIDIA RTX PRO 6000 Blackwell 96 GB (`sm_120a`), stock `600 W` power limit; pre-Track-B patch `78a2a2a76` vs `5a3210f2c` (identical 9-file host diff).
- **Default & opt-out:** Default-ON in `serve` (`lookup=3`) and `basalt-bench`, explicit `--suffix-draft 0` opt-out (`lookup=0`).
- **Parity & isolation:** Exact `KL = 0.0` across 9 greedy prompts + sampled (`temp=0.7, top_p=0.9, seed=42`) copy/edit prompts (`0` mismatches); `0` cross-request suffix hits on `isolation_cold`.

### `basalt-bench` ABBA (`-t conv,struct,prose --seed 1 -r 1`)

| Workload | Base | Candidate | Delta |
|---|---:|---:|---:|
| `conv` | `533.09 tok/s` | `535.90 tok/s` | `+0.53%` |
| `struct` | `1,251.24 tok/s` | `1,250.55 tok/s` | `-0.06%` |
| `prose` | `466.03 tok/s` | `465.45 tok/s` | `-0.12%` |

### Cold `serve` `c=1` ABBA (both arms default ON)

| Workload | Base | Candidate | Delta |
|---|---:|---:|---:|
| `prose` | `437.05 tok/s` | `435.45 tok/s` | `-0.37%` |
| `code` | `839.20 tok/s` | `838.95 tok/s` | `-0.03%` |
| `conv` | `507.45 tok/s` | `509.05 tok/s` | `+0.32%` |
| `structured` | `714.00 tok/s` | `721.00 tok/s` | `+0.98%` |
| **Unweighted `prose/code/conv` mean** | `594.57 tok/s` | `594.48 tok/s` | **`-0.01%`** |

### Copy/Edit ABBA (`--suffix-draft 0` vs default `--suffix-draft 3`)

| Workload | `--suffix-draft 0` | `--suffix-draft 3` (default) | Delta | Notes |
|---|---:|---:|---:|---|
| `code_edit_short` | `1,335.15 tok/s` | **`1,470.05 tok/s`** | **`+10.10%` (`1.101x`)** | Copy/edit speedup |
| `rag_verbatim` | `1,412.75 tok/s` | **`1,522.00 tok/s`** | **`+7.73%` (`1.077x`)** | `100.0%` accept, `76.5%` suffix windows |
| `json_refactor` | `1,416.40 tok/s` | `1,396.60 tok/s` | `-1.40%` | Within noise |
| `code_edit_long` | `1,390.15 tok/s` | `1,206.15 tok/s` | `-13.24%` | Outlier disclosed: ON1 `1,028.5` vs ON2 `1,383.8` on synthetic numbered repetition |
