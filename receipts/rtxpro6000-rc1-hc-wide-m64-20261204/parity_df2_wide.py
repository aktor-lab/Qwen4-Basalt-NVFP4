#!/usr/bin/env python3
"""Exercise active DFlash2 in a genuinely wide target verify window."""
import sys
from parity import BASE, GEN, OUT, run, write_json

concurrency = 16
control, a = run("base", BASE, "df2-wide", concurrency)
changed, b = run("candidate", sys.argv[1], "df2-wide", concurrency)
total = concurrency * GEN
first_diff = [next((i for i, (x, y) in enumerate(zip(ref, cand)) if x != y), None)
              for ref, cand in zip(control, changed)]
equal = sum(x == y for ref, cand in zip(control, changed) for x, y in zip(ref, cand))
drafted_wide = all(x["drafts_proposed"] > 0 and max(x["captured_widths"], default=0) > concurrency for x in (a, b))
write_json(OUT / "df2-wide-c16.json", dict(equal=equal, total=total, first_diff=first_diff,
                                       baseline=a, candidate=b, drafted_wide=drafted_wide))
print(f"df2-wide-c16: {equal}/{total} equal, active drafting in wide verify={drafted_wide}", flush=True)
sys.exit(0 if equal == total and drafted_wide else 1)
