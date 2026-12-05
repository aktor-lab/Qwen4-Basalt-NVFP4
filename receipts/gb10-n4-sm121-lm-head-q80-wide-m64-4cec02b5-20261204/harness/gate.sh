#!/usr/bin/env bash
# Item #153 Tier-1 exact parity gate (spec=0 and DFlash2) via fast_gate.py --parity-first.
I=$HOME/item153; cd $I
P="bash $I/h/guarded.sh"
python3 tools/fast_gate.py --candidate 4cec02b51f78600f31088c925dfa4a4ed8fbbda9 --track basalt --arch sm_121 --tier 1 \
  --parity-first --quality-mode exact --timeout 5400 \
  --parity-cmd-spec0 "$P parity-spec0 $I/venv/bin/python $I/h/parity153.py spec0" \
  --parity-cmd-spec8 "$P parity-df2 $I/venv/bin/python $I/h/parity153.py df2" \
  --out $I/fast_gate.json > $I/fast_gate.stdout 2>&1
rc=$?
python3 -c "import json;d=json.load(open('$I/fast_gate.json'));print('GATE', d['status'], d.get('failed_stage')); [print(k, v) for k, v in d['stage2_parity']['checks'].items()]"
for m in spec0 df2; do echo "== $m"; cat $I/parity/$m/summary.json 2>/dev/null | python3 -c "import json,sys;d=json.load(sys.stdin);d.pop('tok_s',None);print(json.dumps(d))"; tail -n 6 $I/parity/$m/*/stdout.txt; done
exit $rc
