cd <work>/qwen4-work/runs/rebase-1263-tier3; python3 analyze.py $1 $2 "${@:3}" | python3 -c "
import json,sys
for a in json.load(sys.stdin):
    print({k:v for k,v in a.items() if k!='by'})
    for k,e in a['by'].items(): print(' ',k,{x:y for x,y in e.items() if x!='per_wl'})
"
