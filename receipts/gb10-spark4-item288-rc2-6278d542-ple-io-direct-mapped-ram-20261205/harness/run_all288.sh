#!/usr/bin/env bash
# Item #288 top-level: exact parity gate (parity-first) then cold palindromic ABBA, then analysis.
set -u
I="$HOME/item288"
PY="$HOME/item153/venv/bin/python"
cd "$I"
echo "$(date -Is) item288 start host=$(hostname) bin=$(readlink -f $I/bin/base/basalt)"
bash "$I/h/run_parity_gate288.sh" || { echo "PARITY GATE FAILED"; exit 10; }
bash "$I/h/abba288.sh" all || { rc=$?; echo "ABBA FAILED rc=$rc"; exit $rc; }
"$PY" "$I/h/analyze288.py" > "$I/analyze.stdout" 2>&1 || { tail -50 "$I/analyze.stdout"; exit 11; }
"$PY" -c "import json;d=json.load(open('$I/abba_summary.json'));print(json.dumps({m:d[m]['primary_prose_code_conv'] for m in d if m in ('df2','plain')}))"
echo "$(date -Is) ITEM288_DONE"
