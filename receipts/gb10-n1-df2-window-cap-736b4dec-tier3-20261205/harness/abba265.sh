#!/usr/bin/env bash
# Internal run cold A1->B1->B2->A2 ABBA on DGX Spark #1 (GB10 sm_121a), DFlash2 only (--spec 8 --dflash2, --max-running 8):
#   sweep 1: --profile qualify (8K calibrated, code/prose/structured, 400 tok, 3 reps) c=1,4,8
#   sweep 2: DecodeBench-matched short (ctx 128, code/prose, 400 tok, 3 reps) c=4
# A = RC2 6278d542 (CAS f9ed871f), B = 736b4dec (CAS 1e374e56). Each arm: fresh server under guard.py -> memguard.sh 2.5/4s/1.0.
set -u
I="<work>/qwen4-work/run"; PY="$HOME/.venvs/sgbench/bin/python"; GUARD="<work>/qwen4-work/sm121-39/guard.py"
mkdir -p "$I/abba" "$I/sysstate"
mode=df2
for leg in a1 b1 b2 a2; do
  name="${mode}_${leg}"; d="$I/abba/$name"
  if [[ -f $d/leg_summary.json ]] && grep -q '"rc": 0' $d/leg_summary.json; then echo "skip $name"; continue; fi
  builds=$(pgrep -a -f 'nvcc|cc1plus|ninja|cmake|ptxas|cicc' | grep -v pgrep || true)
  [[ -n $builds ]] && { echo "ABORT: competing CPU build before $name: $builds" >&2; exit 3; }
  side=base; [[ $leg == b* ]] && side=cand
  rm -rf "$d"; mkdir -p "$d"; cd "$d" || exit 2
  echo "$(date -Is) START $name side=$side loadavg=$(cut -d' ' -f1-3 /proc/loadavg)" | tee -a "$I/sysstate/legs.log"
  "$PY" "$GUARD" "$name" "$PY" "$I/h/run_arm265.py" --out-dir "$d" --side $side --mode $mode --leg-name $name \
    --concurrency 1,4,8 --max-running 8 --short-concurrency 4
  rc=$?
  echo "$(date -Is) END $name rc=$rc min_kib=$(cat $d/$name.min_kib 2>/dev/null)" | tee -a "$I/sysstate/legs.log"
  [[ $rc -ne 0 ]] && exit $rc
  sleep 5
done
echo "ABBA ALLDONE"
