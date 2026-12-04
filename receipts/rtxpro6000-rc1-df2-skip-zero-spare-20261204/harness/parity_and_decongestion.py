#!/usr/bin/env python3
"""Item #130 (optbot114): 8K exact greedy parity (c=1,4,8,16,32,64) and c=64->c=1 decongestion + BSTOP + slot reuse.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path("/scratch/work/item130-optbot114-df2-skip-zero-spare")
OUT = ROOT / "parity"
BASE = "/scratch/cas/72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a/basalt"
BASE_SHA = "72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a"
CAND = "/scratch/cas/a3a236670e47c6bfd4991a27a29e6f045b01cd3cf9b98a21b4cc1fc75e98dc85/basalt"
CAND_SHA = "a3a236670e47c6bfd4991a27a29e6f045b01cd3cf9b98a21b4cc1fc75e98dc85"
MODEL = "/scratch/models/jesdga--Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt"
DFLASH2 = "/data/hf/RadixArk--Qwen4-35B-A3B-Dflash2"
PROFILE = "/scratch/work/optbot84/src/data/profiles/qwen4exp-40x256.prof"
FIXTURES = Path("/scratch/work/lane1-pro6000/fixtures")

ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0")
CTX = 8192
GEN = 64
WORKLOADS = ("code", "prose", "structured")

def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def wait_gpu_idle():
    for _ in range(120):
        out = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, env=ENV,
        ).strip()
        if not out:
            return
        time.sleep(0.5)
    raise RuntimeError(f"GPU 0 busy: {out}")

def make_8k_prompt(tag: str, slot: int) -> str:
    wl = WORKLOADS[slot % len(WORKLOADS)]
    raw = (FIXTURES / f"{CTX}-{wl}.ids").read_text().strip().split(",")
    assert len(raw) == CTX, f"Fixture {wl} length {len(raw)} != {CTX}"
    prompt = list(raw)
    nonce = f"item130-parity:{tag}:{slot}"
    prompt[20] = str(1000 + int(hashlib.sha256(nonce.encode()).hexdigest()[:8], 16) % 50000)
    prompt[21] = str(1000 + slot)
    return ",".join(prompt)

def build_cmd(binary: str, max_running: int, spec_mode: str, exp: str):
    cmd = [
        binary, "--serve", "--model", MODEL, "--max-context", "8448",
        "--max-running", str(max_running), "--kv", "int8", "--ple-io", "direct",
        "--expert-cache", "10240", "--expert-profile", PROFILE, "--resident-experts",
        "--adapt-swaps", "0", "--peer-adapt-swaps", "0", "--prompt-cache", "0",
        "--suffix-draft", "0", "--ram-reserve-mib", "4096", "--vram-reserve-mib", "6200",
        "--checkpoint-pool-mib", "0", "--pool-workers", "4", "--prefill-cpu-share", "0",
        "--eos-ids", "2147483647", "--decode-timing", "--deterministic-parity",
        "--exp", exp,
    ]
    if spec_mode == "df2":
        cmd += ["--spec", "8", "--dflash2", DFLASH2]
    else:
        cmd += ["--spec", "0"]
    return cmd

def run_fixed_c(tag: str, binary: str, c: int, spec_mode: str, exp: str, prompts: list, gen: int):
    wait_gpu_idle()
    folder = OUT / "fixed_c" / f"c{c}" / tag
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(binary, c, spec_mode, exp)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        def read():
            line = proc.stdout.readline()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split()
        ids = [[] for _ in range(c)]
        pending = []
        admitted = set()
        done = set()
        prompt_lens = []
        try:
            while read()[:1] != ["READY"]:
                pass
            if c == 1:
                proc.stdin.write(f"GEN {gen} temperature=0 seed=42 {prompts[0]}\n")
            else:
                for slot in range(c):
                    more = " more=1" if slot + 1 < c else ""
                    proc.stdin.write(f"BGEN {slot} {gen} temperature=0 seed=42{more} {prompts[slot]}\n")
            proc.stdin.flush()
            while len(done) < c:
                row = read()
                if not row:
                    continue
                head, *fields = row
                if head == "T":
                    pending.extend(map(int, fields))
                elif head == "BADM":
                    slot = int(fields[0])
                    ids[slot].extend(pending)
                    pending.clear()
                    admitted.add(slot)
                elif head == "BT":
                    ids[int(fields[0])].extend(map(int, fields[1:]))
                elif head == "BDONE":
                    slot, count = map(int, fields[:2])
                    if count != len(ids[slot]):
                        raise RuntimeError(f"BDONE count mismatch slot {slot}: {count} vs {len(ids[slot])}")
                    done.add(slot)
                elif head == "DONE":
                    prompt_lens.append(int(fields[1]))
                    if c == 1:
                        ids[0] = list(pending)
                        pending.clear()
                        done.add(0)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Nonzero exit in {folder}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            wait_gpu_idle()

    facts = (folder / "wire.log").read_text()
    log = (folder / "engine.log").read_text()
    write_json(folder / "ids.json", ids)
    assert all(len(row) == gen for row in ids), f"Short ids in {folder}"
    assert c == 1 or len(admitted) == c, f"Admitted {len(admitted)}/{c} in {folder}"
    assert all(pl == CTX for pl in prompt_lens) and len(prompt_lens) == c, f"Bad prompt lens in {folder}: {prompt_lens[:5]}"
    assert "spill_experts=0 spill_total=10240" in facts, f"Residency spill in {folder}"
    assert "deterministic parity:" in log, f"No deterministic parity in {folder}"
    if spec_mode == "df2":
        assert "drafter: DFlash 2" in log, f"DFlash2 not loaded in {folder}"
    drafts = re.findall(r"drafts accepted (\d+) of (\d+)", log)
    return ids, {
        "seconds": round(time.monotonic() - t0, 2),
        "drafts_accepted": sum(int(a) for a, _ in drafts),
        "drafts_proposed": sum(int(b) for _, b in drafts),
        "captured_widths": sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", log)))),
    }

def compare_ids(ref, cand):
    total = sum(len(r) for r in ref)
    equal = sum(x == y for r, c in zip(ref, cand) for x, y in zip(r, c))
    first_diff = [next((i for i, (x, y) in enumerate(zip(r, c)) if x != y), None) for r, c in zip(ref, cand)]
    return {"equal": equal, "total": total, "all_match": equal == total, "first_diff": first_diff}

def run_decongestion_natural(tag: str, binary: str, exp: str, prompts: list, survivor_gen: int, peer_gen: int):
    wait_gpu_idle()
    folder = OUT / "decongestion_natural" / tag
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(binary, 64, "df2", exp)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        def read():
            line = proc.stdout.readline()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split()
        ids = [[] for _ in range(64)]
        pending = []
        admitted = set()
        done_peers = set()
        survivor_done = False
        survivor_bt_during_sat = []
        survivor_bt_after_decong = []
        try:
            while read()[:1] != ["READY"]:
                pass
            for slot in range(64):
                more = " more=1" if slot < 63 else ""
                nout = survivor_gen if slot == 0 else peer_gen
                proc.stdin.write(f"BGEN {slot} {nout} temperature=0 seed=42{more} {prompts[slot]}\n")
            proc.stdin.flush()
            while not (survivor_done and len(done_peers) == 63):
                row = read()
                if not row:
                    continue
                head, *fields = row
                if head == "T":
                    pending.extend(map(int, fields))
                elif head == "BADM":
                    slot = int(fields[0])
                    ids[slot].extend(pending)
                    pending.clear()
                    admitted.add(slot)
                elif head == "BT":
                    slot = int(fields[0])
                    toks = list(map(int, fields[1:]))
                    ids[slot].extend(toks)
                    if slot == 0:
                        if len(admitted) == 64 and len(done_peers) == 0:
                            survivor_bt_during_sat.append(len(toks))
                        elif len(done_peers) == 63:
                            survivor_bt_after_decong.append(len(toks))
                elif head == "BDONE":
                    slot = int(fields[0])
                    if slot == 0:
                        survivor_done = True
                    else:
                        done_peers.add(slot)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Nonzero exit in {folder}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            wait_gpu_idle()

    log = (folder / "engine.log").read_text()
    facts = (folder / "wire.log").read_text()
    write_json(folder / "ids.json", ids)
    assert len(admitted) == 64, f"Only admitted {len(admitted)}/64"
    assert len(ids[0]) == survivor_gen, f"Survivor len {len(ids[0])} != {survivor_gen}"
    assert all(len(ids[s]) == peer_gen for s in range(1, 64)), "Peer len mismatch"
    assert "spill_experts=0 spill_total=10240" in facts
    # Parse per-request drafts from engine.log (last line is survivor since it finishes last)
    req_drafts = [(int(gen_n), int(a), int(b)) for gen_n, a, b in re.findall(r"(\d+) generated in \d+ ms \([^)]+\), drafts accepted (\d+) of (\d+)", log)]
    survivor_drafts = [x for x in req_drafts if x[0] == survivor_gen]
    peer_drafts = [x for x in req_drafts if x[0] == peer_gen]
    captured_widths = sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", log))))
    return ids[0], {
        "seconds": round(time.monotonic() - t0, 2),
        "captured_widths": captured_widths,
        "saturated_64_captured": 64 in captured_widths,
        "survivor_bt_during_sat_count": len(survivor_bt_during_sat),
        "survivor_bt_during_sat_max_toks": max(survivor_bt_during_sat) if survivor_bt_during_sat else 0,
        "survivor_bt_after_decong": survivor_bt_after_decong,
        "first_post_decong_bt_toks": survivor_bt_after_decong[0] if survivor_bt_after_decong else 0,
        "post_decong_multi_tok_windows": sum(1 for x in survivor_bt_after_decong if x > 1),
        "post_decong_resumed_drafts": any(x > 1 for x in survivor_bt_after_decong),
        "survivor_drafts": survivor_drafts,
        "peer_drafts_proposed_sum": sum(b for _, _, b in peer_drafts),
        "peer_count_logged": len(peer_drafts),
    }

def run_decongestion_cancel_and_reuse(tag: str, binary: str, exp: str, prompts: list, reused_prompt: str, survivor_gen: int, reused_gen: int):
    wait_gpu_idle()
    folder = OUT / "decongestion_cancel_reuse" / tag
    folder.mkdir(parents=True, exist_ok=True)
    cmd = build_cmd(binary, 64, "df2", exp)
    write_json(folder / "command.json", cmd)
    t0 = time.monotonic()
    with (folder / "engine.log").open("w") as stderr, (folder / "wire.log").open("w", buffering=1) as wire:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, env=ENV, bufsize=1)
        def read():
            line = proc.stdout.readline()
            if not line or line.startswith(("ERR", "BWAIT")):
                raise RuntimeError(f"{folder}: {line.strip() or 'engine exited'}")
            wire.write(line)
            return line.split()
        ids = [[] for _ in range(64)]
        reused_ids = []
        pending = []
        admitted = set()
        canceled_sent = False
        done_peers = set()
        reused_sent = False
        reused_admitted = False
        reused_done = False
        survivor_done = False
        survivor_bt_during_sat = []
        survivor_bt_after_cancel = []
        reused_bt_lens = []
        try:
            while read()[:1] != ["READY"]:
                pass
            for slot in range(64):
                more = " more=1" if slot < 63 else ""
                proc.stdin.write(f"BGEN {slot} {survivor_gen} temperature=0 seed=42{more} {prompts[slot]}\n")
            proc.stdin.flush()
            while not (survivor_done and reused_done):
                row = read()
                if not row:
                    continue
                head, *fields = row
                if head == "T":
                    pending.extend(map(int, fields))
                elif head == "BADM":
                    slot = int(fields[0])
                    if reused_sent and slot == 1 and not reused_admitted:
                        reused_ids.extend(pending)
                        pending.clear()
                        reused_admitted = True
                    else:
                        ids[slot].extend(pending)
                        pending.clear()
                        admitted.add(slot)
                elif head == "BT":
                    slot = int(fields[0])
                    toks = list(map(int, fields[1:]))
                    if reused_admitted and slot == 1 and not reused_done:
                        reused_ids.extend(toks)
                        reused_bt_lens.append(len(toks))
                    else:
                        ids[slot].extend(toks)
                        if slot == 0:
                            if len(admitted) == 64 and not canceled_sent:
                                survivor_bt_during_sat.append(len(toks))
                            elif len(done_peers) == 63:
                                survivor_bt_after_cancel.append(len(toks))
                elif head == "BDONE":
                    slot = int(fields[0])
                    if slot == 0:
                        survivor_done = True
                    elif reused_admitted and slot == 1 and not reused_done:
                        reused_done = True
                    else:
                        done_peers.add(slot)
                # Trigger BSTOP 1..63 after saturated plateau of >= 16 tokens on slot 0
                if len(admitted) == 64 and not canceled_sent and len(ids[0]) >= 16:
                    for p in range(1, 64):
                        proc.stdin.write(f"BSTOP {p}\n")
                    proc.stdin.flush()
                    canceled_sent = True
                # After all 63 peers are canceled and survivor has run solo to >= 48 tokens, reuse slot 1!
                if canceled_sent and len(done_peers) == 63 and not reused_sent and len(ids[0]) >= 48:
                    proc.stdin.write(f"BGEN 1 {reused_gen} temperature=0 seed=42 {reused_prompt}\n")
                    proc.stdin.flush()
                    reused_sent = True
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError(f"Nonzero exit in {folder}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            wait_gpu_idle()

    log = (folder / "engine.log").read_text()
    facts = (folder / "wire.log").read_text()
    write_json(folder / "ids.json", {"survivor": ids[0], "reused_slot1": reused_ids})
    assert len(admitted) == 64 and canceled_sent and len(done_peers) == 63
    assert reused_sent and reused_admitted and reused_done and survivor_done
    assert len(ids[0]) == survivor_gen, f"Survivor len {len(ids[0])} != {survivor_gen}"
    assert len(reused_ids) == reused_gen, f"Reused len {len(reused_ids)} != {reused_gen}"
    assert "spill_experts=0 spill_total=10240" in facts
    req_drafts = [(int(gen_n), int(a), int(b)) for gen_n, a, b in re.findall(r"(\d+) generated in \d+ ms \([^)]+\), drafts accepted (\d+) of (\d+)", log)]
    survivor_drafts = [x for x in req_drafts if x[0] == survivor_gen]
    reused_drafts = [x for x in req_drafts if x[0] == reused_gen]
    captured_widths = sorted(set(map(int, re.findall(r"captured the batch window for (\d+) rows", log))))
    return ids[0], reused_ids, {
        "seconds": round(time.monotonic() - t0, 2),
        "captured_widths": captured_widths,
        "saturated_64_captured": 64 in captured_widths,
        "survivor_bt_during_sat_count": len(survivor_bt_during_sat),
        "survivor_bt_after_cancel": survivor_bt_after_cancel,
        "post_cancel_resumed_drafts": any(x > 1 for x in survivor_bt_after_cancel),
        "reused_bt_lens": reused_bt_lens,
        "reused_resumed_drafts": any(x > 1 for x in reused_bt_lens),
        "survivor_drafts": survivor_drafts,
        "reused_drafts": reused_drafts,
    }

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Verifying binary SHA-256...", flush=True)
    assert sha256_file(BASE) == BASE_SHA, "BASE SHA mismatch"
    assert sha256_file(CAND) == CAND_SHA, "CAND SHA mismatch"
    print("SHA-256 verified OK.", flush=True)

    summary = {
        "base_sha256": BASE_SHA,
        "cand_sha256": CAND_SHA,
        "context_tokens": CTX,
        "fixed_c": {},
        "decongestion": {},
    }

    # Part 1: 8K exact per-slot token ID parity at c=1, 4, 8, 16, 32, 64
    for c in (1, 4, 8, 16, 32, 64):
        prompts = [make_8k_prompt(f"c{c}", s) for s in range(c)]
        ids_spec0, m_spec0 = run_fixed_c("rc1_spec0", BASE, c, "plain", "a3b_down_stream_min=65,df2_max_t=40", prompts, GEN)
        ids_rc1_8, m_rc1_8 = run_fixed_c("rc1_spec8", BASE, c, "df2", "a3b_down_stream_min=65,df2_max_t=40", prompts, GEN)
        ids_off, m_off = run_fixed_c("cand_off", CAND, c, "df2", "a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare=0", prompts, GEN)
        ids_on, m_on = run_fixed_c("cand_on", CAND, c, "df2", "a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare=1", prompts, GEN)

        cmp_off_vs_spec0 = compare_ids(ids_spec0, ids_off)
        cmp_on_vs_spec0 = compare_ids(ids_spec0, ids_on)
        cmp_off_vs_rc1_8 = compare_ids(ids_rc1_8, ids_off)
        cell = {
            "c": c,
            "gen": GEN,
            "cand_off_vs_rc1_spec0": cmp_off_vs_spec0,
            "cand_on_vs_rc1_spec0": cmp_on_vs_spec0,
            "cand_off_vs_rc1_spec8": cmp_off_vs_rc1_8,
            "meta": {"rc1_spec0": m_spec0, "rc1_spec8": m_rc1_8, "cand_off": m_off, "cand_on": m_on},
        }
        summary["fixed_c"][f"c{c}"] = cell
        write_json(OUT / "summary.json", summary)
        ok = cmp_off_vs_spec0["all_match"] and cmp_on_vs_spec0["all_match"] and cmp_off_vs_rc1_8["all_match"]
        print(f"[PARITY c={c}] off_vs_s0={cmp_off_vs_spec0['equal']}/{cmp_off_vs_spec0['total']} "
              f"on_vs_s0={cmp_on_vs_spec0['equal']}/{cmp_on_vs_spec0['total']} "
              f"off_vs_rc1s8={cmp_off_vs_rc1_8['equal']}/{cmp_off_vs_rc1_8['total']} "
              f"drafts(off={m_off['drafts_accepted']}/{m_off['drafts_proposed']}, on={m_on['drafts_accepted']}/{m_on['drafts_proposed']})",
              flush=True)
        if not ok:
            print(f"FAIL at c={c}!", flush=True)
            raise SystemExit(1)

    # Part 2: c=64 -> c=1 Decongestion (natural completion + BSTOP cancel + reused slot)
    decong_prompts = [make_8k_prompt("decong", s) for s in range(64)]
    reused_prompt = make_8k_prompt("reused_slot1", 99)
    survivor_ref, _ = run_fixed_c("decong_survivor_ref", BASE, 1, "plain", "a3b_down_stream_min=65,df2_max_t=40", [decong_prompts[0]], 96)
    reused_ref, _ = run_fixed_c("decong_reused_ref", BASE, 1, "plain", "a3b_down_stream_min=65,df2_max_t=40", [reused_prompt], 64)

    nat_off_ids, nat_off_meta = run_decongestion_natural("cand_off", CAND, "a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare=0", decong_prompts, 96, 16)
    nat_on_ids, nat_on_meta = run_decongestion_natural("cand_on", CAND, "a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare=1", decong_prompts, 96, 16)
    cmp_nat_off = compare_ids(survivor_ref, [nat_off_ids])
    cmp_nat_on = compare_ids(survivor_ref, [nat_on_ids])
    cmp_nat_on_vs_off = compare_ids([nat_off_ids], [nat_on_ids])

    can_surv_ids, can_reuse_ids, can_meta = run_decongestion_cancel_and_reuse(
        "cand_on", CAND, "a3b_down_stream_min=65,df2_max_t=40,df2_skip_zero_spare=1",
        decong_prompts, reused_prompt, 96, 64
    )
    cmp_can_surv = compare_ids(survivor_ref, [can_surv_ids])
    cmp_can_reuse = compare_ids(reused_ref, [can_reuse_ids])

    summary["decongestion"] = {
        "natural_completion": {
            "cand_off_vs_ref": cmp_nat_off,
            "cand_on_vs_ref": cmp_nat_on,
            "cand_on_vs_cand_off": cmp_nat_on_vs_off,
            "cand_off_meta": nat_off_meta,
            "cand_on_meta": nat_on_meta,
        },
        "cancel_and_reuse": {
            "survivor_vs_ref": cmp_can_surv,
            "reused_slot1_vs_ref": cmp_can_reuse,
            "meta": can_meta,
        },
    }
    all_decong_ok = (
        cmp_nat_off["all_match"]
        and cmp_nat_on["all_match"]
        and cmp_nat_on_vs_off["all_match"]
        and nat_on_meta["saturated_64_captured"]
        and nat_on_meta["post_decong_resumed_drafts"]
        and cmp_can_surv["all_match"]
        and cmp_can_reuse["all_match"]
        and can_meta["saturated_64_captured"]
        and can_meta["post_cancel_resumed_drafts"]
        and can_meta["reused_resumed_drafts"]
    )
    summary["all_passed"] = all_decong_ok
    write_json(OUT / "summary.json", summary)
    print(f"[DECONG NATURAL] on_vs_ref={cmp_nat_on['equal']}/{cmp_nat_on['total']} "
          f"sat64={nat_on_meta['saturated_64_captured']} "
          f"resumed_drafts={nat_on_meta['post_decong_resumed_drafts']} "
          f"first_post_bt={nat_on_meta['first_post_decong_bt_toks']} "
          f"multi_tok_wins={nat_on_meta['post_decong_multi_tok_windows']}", flush=True)
    print(f"[DECONG CANCEL+REUSE] surv={cmp_can_surv['equal']}/{cmp_can_surv['total']} "
          f"reused={cmp_can_reuse['equal']}/{cmp_can_reuse['total']} "
          f"surv_resumed={can_meta['post_cancel_resumed_drafts']} "
          f"reused_resumed={can_meta['reused_resumed_drafts']}", flush=True)
    if not all_decong_ok:
        print("FAIL in decongestion!", flush=True)
        raise SystemExit(1)
    print("ALL PARITY & DECONGESTION CHECKS PASSED 100%!", flush=True)

if __name__ == "__main__":
    main()
