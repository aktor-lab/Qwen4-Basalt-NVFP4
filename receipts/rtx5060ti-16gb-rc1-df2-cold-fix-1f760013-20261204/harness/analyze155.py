"""Internal run Receipt Analyzer: Tier-1 parity + Two-Order Cold+Warm ABBA (c=4, c=8) + 7e145fe3 baseline check.
Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
"""
from __future__ import annotations

import csv
import json
import pathlib
import statistics
import sys
from typing import Any


def load_gpu_stats(gp: pathlib.Path) -> dict[str, Any]:
    frees, powers, clocks, plims = [], [], [], []
    if gp.exists():
        for row in csv.reader(gp.read_text().splitlines()):
            if len(row) < 7:
                continue
            try:
                frees.append(int(float(row[1])))
                powers.append(float(row[4]))
                clocks.append(int(float(row[5])))
                plims.append(float(row[6]))
            except ValueError:
                pass
    return dict(
        min_free_mib=min(frees) if frees else None,
        max_power_w=round(max(powers), 2) if powers else None,
        median_sm_mhz=round(statistics.median(clocks), 1) if clocks else None,
        power_limit_w=plims[0] if plims else None,
    )


def load_io_delta(logs_dir: pathlib.Path, tag: str) -> dict[str, Any] | None:
    bp, ap = logs_dir / f"{tag}.io.before", logs_dir / f"{tag}.io.after"
    if not (bp.exists() and ap.exists()):
        return None
    b, a = json.loads(bp.read_text()), json.loads(ap.read_text())
    return dict(
        d_prefetch_misses=a["arc"].get("prefetch_data_misses", 0) - b["arc"].get("prefetch_data_misses", 0),
        d_demand_misses=a["arc"].get("demand_data_misses", 0) - b["arc"].get("demand_data_misses", 0),
        d_prefetch_hits=a["arc"].get("prefetch_data_hits", 0) - b["arc"].get("prefetch_data_hits", 0),
        d_demand_hits=a["arc"].get("demand_data_hits", 0) - b["arc"].get("demand_data_hits", 0),
        d_nvme_reads=a["nvme0n1"].get("reads", 0) - b["nvme0n1"].get("reads", 0),
        d_nvme_read_mb=round((a["nvme0n1"].get("read_sectors", 0) - b["nvme0n1"].get("read_sectors", 0)) * 512 / 1e6, 1),
        d_nvme_read_ms=a["nvme0n1"].get("read_ms", 0) - b["nvme0n1"].get("read_ms", 0),
    )


def load_root_min(logs_dir: pathlib.Path, tag: str) -> int | None:
    rp = logs_dir / f"{tag}.root"
    vals = []
    if rp.exists():
        for line in rp.read_text().splitlines():
            s = line.strip()
            if s.isdigit():
                vals.append(int(s))
    return min(vals) if vals else None


def summarize_run(logs_dir: pathlib.Path, tag: str) -> dict[str, Any]:
    d = json.loads((logs_dir / f"{tag}.json").read_text())
    h0 = d["h0"]
    warm = d["warm"]
    gpu = load_gpu_stats(logs_dir / f"{tag}.gpu")
    io = load_io_delta(logs_dir, tag)
    root_min = load_root_min(logs_dir, tag)
    vault_ok = (
        (logs_dir / f"{tag}.vault.before").read_bytes() == (logs_dir / f"{tag}.vault.after").read_bytes()
        if (logs_dir / f"{tag}.vault.after").exists()
        else None
    )
    # Parse batch window stats (phases 0..3)
    h0_win = d["batch_windows"][0] if len(d.get("batch_windows", [])) >= 1 else None
    warm_wins = d["batch_windows"][1:] if len(d.get("batch_windows", [])) >= 2 else []
    h0_kept = d["batch_kept"][0] if len(d.get("batch_kept", [])) >= 1 else None
    warm_kept = d["batch_kept"][1:] if len(d.get("batch_kept", [])) >= 2 else []
    # Aggregate draft acceptance across all 4 phases (from serve lines)
    tot_acc = sum(s["acc"] for s in d.get("serve", []))
    tot_off = sum(s["off"] for s in d.get("serve", []))
    h0_serve = d.get("serve", [])[:d["streams"]]
    warm_serve = d.get("serve", [])[d["streams"]:]
    h0_pp_tps = round(statistics.mean(s["pp_tps"] for s in h0_serve), 2) if h0_serve else None
    warm_pp_tps = round(statistics.mean(s["pp_tps"] for s in warm_serve), 2) if warm_serve else None
    # Prefill ttft max per phase
    h0_max_ttft = max(h0["ttft_s"])
    warm_max_ttft = statistics.mean(max(x["ttft_s"]) for x in warm)
    return dict(
        tag=tag,
        arm=d["arm"],
        streams=d["streams"],
        plan=d["plan"],
        startup_s=round(d["startup_s"], 3),
        h0_complete_s=round(h0["complete_s"], 3),
        h0_max_ttft_s=round(h0_max_ttft, 3),
        h0_decode_tail_s=round(h0["decode_tail_s"], 3),
        h0_agg_decode_tps=round(h0["agg_decode_tps"], 3),
        h0_e2e_tps=round(h0["e2e_tps"], 3),
        h0_pp_tps=h0_pp_tps,
        h0_max_tail_gap_s=round(h0["max_tail_gap_s"], 3),
        h0_stalls_ge_500ms=h0["stalls_ge_500ms"],
        warm_complete_s=round(statistics.mean(x["complete_s"] for x in warm), 3),
        warm_max_ttft_s=round(warm_max_ttft, 3),
        warm_decode_tail_s=round(statistics.mean(x["decode_tail_s"] for x in warm), 3),
        warm_agg_decode_tps=round(statistics.mean(x["agg_decode_tps"] for x in warm), 3),
        warm_e2e_tps=round(statistics.mean(x["e2e_tps"] for x in warm), 3),
        warm_pp_tps=warm_pp_tps,
        warm_max_tail_gap_s=round(max(x["max_tail_gap_s"] for x in warm), 3),
        warm_stalls_ge_500ms=sum(x["stalls_ge_500ms"] for x in warm),
        total_stalls_ge_500ms=h0["stalls_ge_500ms"] + sum(x["stalls_ge_500ms"] for x in warm),
        accept_pct=round(100.0 * tot_acc / tot_off, 2) if tot_off > 0 else None,
        drafts_accepted=int(tot_acc),
        drafts_offered=int(tot_off),
        decode_lookups=d["decode_lookups"],
        decode_hits=d["decode_hits"],
        decode_misses=d["decode_lookups"] - d["decode_hits"],
        cpu_miss_pct=round(100.0 * (d["decode_lookups"] - d["decode_hits"]) / d["decode_lookups"], 2) if d["decode_lookups"] else None,
        dm_device=d["dm_device"],
        batch_rows=d["batch_rows"],
        token_windows=d["token_windows"],
        fallback_lines=d["fallback_lines"],
        gpu=gpu,
        io=io,
        root_min_bytes=root_min,
        vault_unchanged=vault_ok,
        output_ids=[h0["output_ids"]] + [x["output_ids"] for x in warm],
    )


def pct_delta(cand: float, ref: float) -> float:
    return round(100.0 * (cand - ref) / ref, 2)


def analyze_bracket(logs_dir: pathlib.Path, bracket: str, c: int, arm_ref: str, arm_cand: str, order: list[tuple[str, str]]) -> dict[str, Any]:
    runs = [summarize_run(logs_dir, f"{bracket}-c{c}-{arm}-{plan}{i}") for i, (arm, plan) in enumerate(order)]
    refs = [r for r in runs if r["arm"] == arm_ref]
    cands = [r for r in runs if r["arm"] == arm_cand]
    # Check token-ID identity across all 4 runs x 4 phases
    ref_ids = runs[0]["output_ids"]
    ids_equal_all = all(r["output_ids"] == ref_ids for r in runs[1:])
    ids_mismatches = []
    if not ids_equal_all:
        for r in runs[1:]:
            for p_idx, (pa, pb) in enumerate(zip(ref_ids, r["output_ids"])):
                if pa != pb:
                    ids_mismatches.append((r["tag"], p_idx))

    def mean_of(group: list[dict], key: str) -> float:
        return round(statistics.mean(r[key] for r in group), 3)

    metrics = [
        "h0_decode_tail_s",
        "h0_complete_s",
        "h0_max_ttft_s",
        "h0_agg_decode_tps",
        "h0_e2e_tps",
        "warm_decode_tail_s",
        "warm_complete_s",
        "warm_max_ttft_s",
        "warm_agg_decode_tps",
        "warm_e2e_tps",
        "h0_pp_tps",
        "warm_pp_tps",
    ]
    summary_ref = {k: mean_of(refs, k) for k in metrics}
    summary_cand = {k: mean_of(cands, k) for k in metrics}
    deltas = {k: pct_delta(summary_cand[k], summary_ref[k]) for k in metrics}

    io_summary = {}
    if all(r["io"] is not None for r in runs):
        for k in ("d_prefetch_misses", "d_demand_misses", "d_nvme_reads", "d_nvme_read_mb"):
            r_m = round(statistics.mean(r["io"][k] for r in refs), 1)
            c_m = round(statistics.mean(r["io"][k] for r in cands), 1)
            io_summary[k] = dict(ref=r_m, cand=c_m, ratio=round(r_m / c_m, 2) if c_m > 0 else None)

    return dict(
        bracket=bracket,
        concurrency=c,
        arm_ref=arm_ref,
        arm_cand=arm_cand,
        order=[f"{a}-{p}" for a, p in order],
        ids_equal_all=ids_equal_all,
        ids_mismatches=ids_mismatches,
        ref_means=summary_ref,
        cand_means=summary_cand,
        deltas_pct=deltas,
        ref_total_stalls=sum(r["total_stalls_ge_500ms"] for r in refs),
        cand_total_stalls=sum(r["total_stalls_ge_500ms"] for r in cands),
        ref_h0_stalls=sum(r["h0_stalls_ge_500ms"] for r in refs),
        cand_h0_stalls=sum(r["h0_stalls_ge_500ms"] for r in cands),
        ref_max_gap_s=max(max(r["h0_max_tail_gap_s"], r["warm_max_tail_gap_s"]) for r in refs),
        cand_max_gap_s=max(max(r["h0_max_tail_gap_s"], r["warm_max_tail_gap_s"]) for r in cands),
        io=io_summary,
        min_free_mib=min(r["gpu"]["min_free_mib"] for r in runs),
        min_root_bytes=min(r["root_min_bytes"] for r in runs),
        all_dm_device=all(r["dm_device"] for r in runs),
        all_vault_unchanged=all(r["vault_unchanged"] for r in runs),
        runs=[{k: v for k, v in r.items() if k != "output_ids"} for r in runs],
    )


def pool_two_order(fwd: dict[str, Any], rev: dict[str, Any]) -> dict[str, Any]:
    ref_runs = [r for r in fwd["runs"] + rev["runs"] if r["arm"] == fwd["arm_ref"]]
    cand_runs = [r for r in fwd["runs"] + rev["runs"] if r["arm"] == fwd["arm_cand"]]
    metrics = [
        "h0_decode_tail_s", "h0_complete_s", "h0_max_ttft_s", "h0_agg_decode_tps", "h0_e2e_tps",
        "warm_decode_tail_s", "warm_complete_s", "warm_max_ttft_s", "warm_agg_decode_tps", "warm_e2e_tps",
        "h0_pp_tps", "warm_pp_tps",
    ]
    out: dict[str, Any] = dict(
        concurrency=fwd["concurrency"],
        n_ref=len(ref_runs),
        n_cand=len(cand_runs),
        ref_means={},
        cand_means={},
        ref_medians={},
        cand_medians={},
        deltas_mean_pct={},
        deltas_median_pct={},
        ref_stalls=sum(r["total_stalls_ge_500ms"] for r in ref_runs),
        cand_stalls=sum(r["total_stalls_ge_500ms"] for r in cand_runs),
        ref_h0_stalls=sum(r["h0_stalls_ge_500ms"] for r in ref_runs),
        cand_h0_stalls=sum(r["h0_stalls_ge_500ms"] for r in cand_runs),
        ref_max_gap_s=max(max(r["h0_max_tail_gap_s"], r["warm_max_tail_gap_s"]) for r in ref_runs),
        cand_max_gap_s=max(max(r["h0_max_tail_gap_s"], r["warm_max_tail_gap_s"]) for r in cand_runs),
    )
    for k in metrics:
        rm = round(statistics.mean(r[k] for r in ref_runs), 3)
        cm = round(statistics.mean(r[k] for r in cand_runs), 3)
        rmed = round(statistics.median(r[k] for r in ref_runs), 3)
        cmed = round(statistics.median(r[k] for r in cand_runs), 3)
        out["ref_means"][k] = rm
        out["cand_means"][k] = cm
        out["ref_medians"][k] = rmed
        out["cand_medians"][k] = cmed
        out["deltas_mean_pct"][k] = pct_delta(cm, rm)
        out["deltas_median_pct"][k] = pct_delta(cmed, rmed)
    out["io"] = {}
    for k in ("d_prefetch_misses", "d_demand_misses", "d_nvme_reads", "d_nvme_read_mb"):
        rm = round(statistics.mean(r["io"][k] for r in ref_runs), 1)
        cm = round(statistics.mean(r["io"][k] for r in cand_runs), 1)
        out["io"][k] = dict(ref=rm, cand=cm, ratio=round(rm / cm, 2) if cm > 0 else None)
    return out


def main() -> None:
    logs_dir = pathlib.Path(sys.argv[1])
    out_path = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else None

    brackets = {
        "cmp-c4": analyze_bracket(logs_dir, "cmp", 4, "rc", "fix", [("rc", "D"), ("fix", "D"), ("fix", "D"), ("rc", "D")]),
        "cmprev-c4": analyze_bracket(logs_dir, "cmprev", 4, "rc", "fix", [("fix", "D"), ("rc", "D"), ("rc", "D"), ("fix", "D")]),
        "cmp-c8": analyze_bracket(logs_dir, "cmp", 8, "rc", "fix", [("rc", "D"), ("fix", "D"), ("fix", "D"), ("rc", "D")]),
        "cmprev-c8": analyze_bracket(logs_dir, "cmprev", 8, "rc", "fix", [("fix", "D"), ("rc", "D"), ("rc", "D"), ("fix", "D")]),
    }
    if (logs_dir / "cmpbase-c4-base-D0.json").exists():
        brackets["cmpbase-c4"] = analyze_bracket(logs_dir, "cmpbase", 4, "base", "fix", [("base", "D"), ("fix", "D"), ("fix", "D"), ("base", "D")])

    pooled = {
        "c4": pool_two_order(brackets["cmp-c4"], brackets["cmprev-c4"]),
        "c8": pool_two_order(brackets["cmp-c8"], brackets["cmprev-c8"]),
    }

    report = dict(
        authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"],
        item=155,
        candidate="1f76001369a8286433ddb134be93c0a9c12991f4",
        candidate_sha256="7fa04e21851494c74280feb1d2c9d3b1030fdef40c055a0c158c831cbc91fddf",
        rc_parent="4e74c440c1feafe52050b5a7c81c3d1e988e2bcc",
        rc_parent_sha256="72cc333106b321b033640ef2b374ae24c30524cd51b8c43453c5b80ab8870c4a",
        base_s128="7e145fe3aa5707d58eb8101a3e5d321945d6995c",
        base_s128_sha256="2e96af17a7af1efdc5549f0eb91113dbdc2f22e9ae50f526ab0f91fa9d2d4b59",
        brackets=brackets,
        pooled_rc_vs_fix=pooled,
    )
    txt = json.dumps(report, indent=2) + "\n"
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
