"""Internal run matched-build parity over the internal run BGEN fixtures."""
import json
from pathlib import Path
import sys

import parity

mode = sys.argv[1]
mode_flags, widths = parity.MODES[mode]
base = parity.run_session(f"base-a-{mode}", parity.BINS["base"], mode_flags, widths)
candidate = parity.run_session(f"cand-a-{mode}", parity.BINS["cand"], mode_flags, widths)
base_rows, candidate_rows = parity.data(base), parity.data(candidate)
expected = [(f"w{width}_s{slot}", slot) for width in widths for slot in range(width)]
for rows in (base_rows, candidate_rows):
    if [(row["key"], row["fixture"]) for row in rows] != expected:
        raise ValueError(f"{mode}: incomplete or misaligned stream panel")
    if any(len(row["ids"]) != parity.N_TOK for row in rows):
        raise ValueError(f"{mode}: incomplete token stream")

summary = {
    "mode": mode,
    "prompt_tokens_per_stream": parity.CTX,
    "greedy_tokens_per_stream": parity.N_TOK,
    "overlap": {"baseline": parity.metas(base), "candidate": parity.metas(candidate)},
    "drafts": {"baseline": parity.drafts(base), "candidate": parity.drafts(candidate)},
    "residency": {tag: parity.residency(tag) for tag in (f"base-a-{mode}", f"cand-a-{mode}")},
    "rows": [
        {
            "width": a["width"],
            "slot": a["slot"],
            "fixture": a["fixture"],
            "baseline_sha256": a["sha256"],
            "candidate_sha256": b["sha256"],
            "matched_tokens": sum(x == y for x, y in zip(a["ids"], b["ids"])),
            "first_difference": parity.first_diff(a["ids"], b["ids"]),
        }
        for a, b in zip(base_rows, candidate_rows)
    ],
}
Path(f"parity/{mode}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
if mode == "df2" and any(offered == 0 for _, offered in summary["drafts"].values()):
    raise ValueError("DFlash2 offered no drafts")
print(json.dumps({
    "token_ids": [token for row in candidate_rows for token in row["ids"]],
    "reference_token_ids": [token for row in base_rows for token in row["ids"]],
}))
