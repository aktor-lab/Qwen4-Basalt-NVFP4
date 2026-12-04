#!/usr/bin/env python3
"""Compare Nsight kernel nodes per replay for the most common c=64 decode graph."""
import importlib.util
import sqlite3
import statistics
import sys
from pathlib import Path
from parity import BASE, ROOT, write_json

ORIGINAL = Path("/scratch/work/item102-pro6000-high-conc-profile/run_profile.py")
spec = importlib.util.spec_from_file_location("item102_profile", ORIGINAL)
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
profile.OUT = ROOT / "nsys"
profile.OUT.mkdir(exist_ok=True)
profile.PROFILE = str(ROOT / "src/data/profiles/qwen4exp-40x256.prof")

def summarize_trace(path, kernel, nodes):
    with sqlite3.connect(path) as con:
        rows = con.execute(
            """
            SELECT graphId, correlationId, COUNT(*), SUM(k.end - k.start), MAX(k.end) - MIN(k.start),
                   SUM(CASE WHEN name.value LIKE ? THEN 1 ELSE 0 END) AS hc_nodes,
                   SUM(CASE WHEN name.value LIKE ? THEN k.end - k.start ELSE 0 END) AS hc_ns
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds name ON name.id = k.demangledName
            WHERE graphId IS NOT NULL AND graphId <> 0
            GROUP BY graphId, correlationId
            HAVING hc_nodes = ?
            """, (f"%{kernel}%", f"%{kernel}%", nodes),
        ).fetchall()
    ids = {gid: [row for row in rows if row[0] == gid] for gid in {row[0] for row in rows}}
    if not ids:
        raise RuntimeError(f"No {nodes}-node HC graph found in {path}")
    dominant = max(ids.values(), key=len)
    if len(dominant) < 10:
        raise RuntimeError(f"Too few c=64 replays in {path}")
    return dict(graph_id=dominant[0][0], replays=len(dominant), hc_nodes=nodes,
                gpu_nodes=statistics.median(r[2] for r in dominant),
                summed_kernel_ms=statistics.median(r[3] for r in dominant) / 1e6,
                hc_kernel_ms=statistics.median(r[6] for r in dominant) / 1e6,
                graph_gpu_span_ms=statistics.median(r[4] for r in dominant) / 1e6)

def main():
    profile.BIN_RC1 = BASE
    profile.profile_cell("base-plain-c64", 64, "plain", 48)
    profile.BIN_RC1 = sys.argv[1]
    profile.profile_cell("candidate-plain-c64", 64, "plain", 48)
    baseline = summarize_trace(profile.OUT / "base-plain-c64" / "trace.sqlite", "hc_fused_kernel", 648)
    candidate = summarize_trace(profile.OUT / "candidate-plain-c64" / "trace.sqlite", "hc_fused_wide_kernel", 81)
    write_json(profile.OUT / "summary.json", dict(
        baseline=baseline, candidate=candidate,
        hc_kernel_ms_delta_pct=100 * (candidate["hc_kernel_ms"] / baseline["hc_kernel_ms"] - 1),
        summed_kernel_ms_delta_pct=100 * (candidate["summed_kernel_ms"] / baseline["summed_kernel_ms"] - 1)))
    print((profile.OUT / "summary.json").read_text())

if __name__ == "__main__":
    main()
