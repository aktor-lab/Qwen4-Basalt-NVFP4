#!/usr/bin/env python3
"""Internal run: emit fast_gate parity JSON (token_ids + reference_token_ids) for candidate B vs parent A,
concatenating one or more cached modes (rows.json under <root>/<A|B>_<mode>/). No GPU work.
Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from parity281 import ROW_ORDER, flatten  # noqa: E402

root, modes = Path(sys.argv[1]), sys.argv[2].split(",")
b, a, per = [], [], {}
for m in modes:
    rb = json.loads((root / f"B_{m}" / "rows.json").read_text())
    ra = json.loads((root / f"A_{m}" / "rows.json").read_text())
    fb, fa = flatten(rb), flatten(ra)
    b += fb; a += fa
    per[m] = {"tokens": len(fb), "matched_tokens": sum(x == y for x, y in zip(fb, fa)) if len(fb) == len(fa) else None,
              "matched_rows": sum(rb[k]["ids"] == ra[k]["ids"] for k in ROW_ORDER), "rows": len(ROW_ORDER),
              "first_divergence": next(({"row": k, "pos": next((i for i, (x, y) in enumerate(zip(rb[k]["ids"], ra[k]["ids"])) if x != y), min(len(rb[k]["ids"]), len(ra[k]["ids"])))}
                                        for k in ROW_ORDER if rb[k]["ids"] != ra[k]["ids"]), None)}
print(json.dumps({"token_ids": b, "reference_token_ids": a, "modes": modes, "per_mode": per,
                  "token_count": len(b), "exact": b == a}))
