#!/usr/bin/env python3
"""Check all retained arm receipts and emit the study index."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
from run_abba import ARMS, MATRIX, OUT
from parity import BASE, ROOT, gpu_idle, write_json

def main():
    gpu_idle()
    candidate = (ROOT / "candidate-bin").read_text().strip()
    matrix = json.loads((OUT / "summary.json").read_text())["cells"]
    assert set(matrix) == {f"{mode}-c{c}" for mode, counts in MATRIX.items() for c in counts}
    counts = dict(cells=len(matrix), arms=0, panels=0, prompt_tokens=0, completion_tokens=0)
    hashes = {}
    rows = []
    peak_vram = []
    for mode, concs in MATRIX.items():
        for c in concs:
            key = f"{mode}-c{c}"
            for arm in ARMS:
                folder = OUT / mode / f"c{c}" / arm
                cmd = json.loads((folder / "command.json").read_text())
                assert cmd[0] == (BASE if arm.startswith("A") else candidate), cmd[0]
                arm_data = (folder / "result.json").read_bytes()
                evidence = json.loads(arm_data)
                hashes[str((folder / "result.json").relative_to(ROOT))] = hashlib.sha256(arm_data).hexdigest()
                engine = (folder / "engine.log").read_text()
                cache_changes = re.findall(r"expert cache (\d+) -> (\d+) slots", engine)
                assert all(start == end == "10240" for start, end in cache_changes), (mode, c, arm, cache_changes)
                assert not re.search(r"CUDA error:|verify: (?:error|failed)", engine, re.IGNORECASE), (mode, c, arm)
                samples = evidence["samples"]
                assert len(samples) == 6 and len({(x["rep"], x["workload"]) for x in samples}) == 6
                observed = statistics.median(x["aggregate_tokens_per_s"] for x in samples)
                assert observed == matrix[key]["arm_median_tokens_per_s"][arm]
                counts["arms"] += 1
                peak_vram.append(evidence["peak_vram_mib"])
                for x in samples:
                    assert x["prompt_tokens"] == [8192] * c and x["completion_tokens"] == 256 * c, (key, arm, x)
                    assert x["overlapping_tokens"] / x["decode_tokens"] >= 0.75
                    p, t = sum(x["prompt_tokens"]), x["completion_tokens"]
                    rows.append(dict(mode=mode, concurrency=c, arm=arm, sample=x,
                                     usage=dict(prompt_tokens=p, completion_tokens=t),
                                     latency=t / x["e2e_tokens_per_s"], finish_reason="fixed_length"))
                    counts["panels"] += 1
                    counts["prompt_tokens"] += p
                    counts["completion_tokens"] += t
    index = dict(verified_at=datetime.now(timezone.utc).isoformat(), **counts, peak_gpu_vram_mib=max(peak_vram),
                 result_sha256=hashes)
    study = ROOT / "study"
    study.mkdir(exist_ok=True)
    (study / "panels.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(study / "gpu_watch.summary.json", dict(peak_gpu_mem_mib=max(peak_vram),
                                                     method="RTX PRO 6000 box nvidia-smi sampled every 250 ms per ABBA arm"))
    write_json(OUT / "verification.json", index)
    print(json.dumps({k: v for k, v in index.items() if k != "result_sha256"}, indent=2))

if __name__ == "__main__":
    main()
