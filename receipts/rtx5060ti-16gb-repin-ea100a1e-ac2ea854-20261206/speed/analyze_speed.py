"""Internal run follow-up: speed table from the speedq arms (old = stock 6278d542 5ff94f81 + profile 2a49b086,
new = 8ee1a06a (6278d542+a9a12277+ea100a1e) + profile ac2ea854), both on the shipped tools/start.sh --tier 16gb command.
Two metrics per (mode, c, workload):
  http  = bench/speed_receipt.py --profile iterate median_agg_decode_tok_s (client side over HTTP, chat template and the
          server's default thinking budget included; c=1: per stream, c>1: aggregate)
  eng   = the server's own per-request 'tg=N R t/s' lines for the measured 160-token requests: c=1 median per request,
          c>1 sum over the c concurrent streams of one round, median over the 2 rounds.
Arm value = mean over the two arms of a side (A1/A2, B1/B2).
argv: LOGDIR [OUT.json]. Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json, pathlib, re, statistics, sys

L = pathlib.Path(sys.argv[1])
WL = ["prose", "code", "conv", "structured"]
DONE = re.compile(r"\bs(\d+) done\s+pp=(\d+)/\S+.*?tg=(\d+) ([\d.]+)t/s(?: acc=(\d+)%)?.*?hit=([\d.]+)%")


def engine(arm_dir, c):
    rows = []
    for ln in (arm_dir / "server.log").read_text(errors="replace").splitlines():
        m = DONE.search(ln)
        if m and int(m.group(3)) >= 100:
            rows.append((int(m.group(3)), float(m.group(4)), m.group(5), float(m.group(6))))
    per = 2 * c  # 2 reps x c streams per workload, workloads in WL order
    if len(rows) != per * len(WL):
        return None, len(rows)
    out = {}
    for i, w in enumerate(WL):
        chunk = rows[i * per:(i + 1) * per]
        if c == 1:
            out[w] = statistics.median(r[1] for r in chunk)
        else:
            out[w] = statistics.median(sum(r[1] for r in chunk[k * c:(k + 1) * c]) for k in range(2))
    return out, len(rows)


res, problems = {}, []
for mode in ("dflash2", "plain"):
    for c in (1, 4, 8):
        for arm in ("A1", "B1", "B2", "A2"):
            d = L / f"sp-{mode}-c{c}-{arm}"
            rc = d / "receipt.json"
            if not rc.exists():
                problems.append(f"{d.name}: no receipt"); continue
            r = json.loads(rc.read_text())
            cells = {x["workload"]: x for x in r["cells"] if x["concurrency"] == c}
            eng, n = engine(d, c)
            if eng is None:
                problems.append(f"{d.name}: engine rows {n} != {2 * c * 4}")
            invalid = [w for w, x in cells.items() if not x.get("valid")]
            res[(mode, c, arm)] = dict(
                http={w: cells[w]["median_agg_decode_tok_s"] for w in WL if w in cells},
                ttft={w: cells[w]["median_ttft_s"] for w in WL if w in cells},
                eng=eng or {}, invalid=invalid, peak_vram_mib=r.get("peak_vram_mib"),
                binary=(d / "binary.sha256").read_text().split()[0][:8],
                clock=(d / "clock_state.csv").read_text().strip().splitlines()[-1],
                command=(d / "command.txt").read_text().strip())


def side(mode, c, s, key, w):
    v = [res[(mode, c, a)][key].get(w) for a in (s + "1", s + "2") if (mode, c, a) in res]
    v = [x for x in v if x is not None]
    return round(statistics.mean(v), 2) if v else None


table = []
print(f"{'mode':8} {'c':>2} {'workload':10} | {'http old':>8} {'http new':>8} {'Δ%':>6} | {'eng old':>8} {'eng new':>8} {'Δ%':>6}")
for mode in ("dflash2", "plain"):
    for c in (1, 4, 8):
        for w in WL:
            row = dict(mode=mode, c=c, workload=w)
            for key in ("http", "eng"):
                o, n = side(mode, c, "A", key, w), side(mode, c, "B", key, w)
                row[f"{key}_old"], row[f"{key}_new"] = o, n
                row[f"{key}_delta_pct"] = round(100 * (n / o - 1), 2) if o and n else None
            table.append(row)
            f = lambda x: f"{x:8.2f}" if x is not None else f"{'-':>8}"
            g = lambda x: f"{x:+6.2f}" if x is not None else f"{'-':>6}"
            print(f"{mode:8} {c:>2} {w:10} | {f(row['http_old'])} {f(row['http_new'])} {g(row['http_delta_pct'])} | "
                  f"{f(row['eng_old'])} {f(row['eng_new'])} {g(row['eng_delta_pct'])}")
arms = {f"{m}-c{c}-{a}": dict(binary=v["binary"], invalid=v["invalid"], peak_vram_mib=v["peak_vram_mib"], clock=v["clock"])
        for (m, c, a), v in res.items()}
print("binaries:", sorted({(k[-2], v["binary"]) for k, v in arms.items()}))
print("clock rows:", sorted({v["clock"] for v in arms.values()}))
print("invalid cells:", {k: v["invalid"] for k, v in arms.items() if v["invalid"]})
print("peak VRAM MiB:", {k: v["peak_vram_mib"] for k, v in arms.items()})
print("problems:", problems)
if len(sys.argv) > 2:
    pathlib.Path(sys.argv[2]).write_text(json.dumps(dict(
        authors=["Lasse (Maxrio9)", "Niklas Lenz (Nipale-ai, @niklaslenz_ai)"], table=table, arms=arms,
        commands={f"{m}-c{c}-{a}": v["command"] for (m, c, a), v in res.items()}, problems=problems), indent=1))
