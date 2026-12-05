#!/usr/bin/env bash
# Internal run DGX Spark #6 (GB10 sm_121a): full builds of A = public cea5baa9 and B = RC3 GB10 stack 829a9755
# (cea5baa9 + 23f161be delta [CallitaCrushes MIT q80p_center_seed + batch_vhead_screen] + 736b4dec cap=16 delta),
# CAS staging, Tier-0 per-kernel ptxas delta (0 new spills), standalone CPU test of df2_round_rows (no GPU tests).
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -uo pipefail
I=$HOME/qwen4-work/run; Q=$I/q/tools; CAS=$HOME/qwen4-cas; OUT=$I/out
mkdir -p $OUT
git -C $I/src log --format='%H %an %s' -3 > $OUT/git_log.txt
git -C $I/src diff --stat cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72 HEAD > $OUT/diff_stat_vs_cea5baa9.txt
for side in A B; do
  src=$I/src; parent=cea5baa9b1fa5a67bdb62815c7d23471f8fbaa72; [ $side = A ] && { src=$I/srcA; parent=6278d54247f615a6103b7b917b87d6d173cfa13d; }
  c=$(git -C $src rev-parse --short=8 HEAD)
  echo "=== build $side $c ($(date -u +%T)) ==="
  taskset -c 4-19 bash $Q/basalt_build.sh --src $src --build $I/build_$side --arch sm_121 --parent-commit $parent \
     --cas-root $CAS --force --jobs 14 > $I/build_$side.log 2>&1; echo "basalt_build $side rc=$? (abs gate expected FAIL on pre-existing spills)"
  bin=$(python3 $Q/compile_stage.py find-binary --build-dir $I/build_$side --target basalt --src-dir $src) || { echo BUILD_FAIL_$side; exit 3; }
  python3 $Q/compile_stage.py stage --artifact $bin --cas-root $CAS --commit $(git -C $src rev-parse HEAD) --parent-commit $parent \
     --sm-arch sm_121 --ptxas-log $I/build_$side/ptxas-$c-sm_121.log --build-dir $I/build_$side > $OUT/stage_$side.json 2> $OUT/stage_$side.err
  python3 -c 'import json,sys,os;d=json.load(open(sys.argv[1]));print(os.path.join(os.path.dirname(d["manifest_path"]),"basalt"))' $OUT/stage_$side.json > $I/bin$side.txt
  echo "$side $c -> $(cat $I/bin$side.txt)"
done
python3 $I/h/tier0_delta324.py $Q/compile_stage.py $I/build_A/ptxas-cea5baa9-sm_121.log $I/build_B/ptxas-829a9755-sm_121.log $OUT/tier0_delta_829a9755_vs_cea5baa9_sm121.json
g++ -std=c++20 -O1 -I$I/src/src -I$I/src/include -I$I/src $I/src/tests/models/qwen4exp/df2_round_rows_test.cpp -o $I/out/df2_round_rows_test > $OUT/unit_test_build.log 2>&1 \
  && $I/out/df2_round_rows_test > $OUT/unit_test_df2_round_rows.log 2>&1; echo "df2_round_rows_test rc=$?" | tee -a $OUT/unit_test_df2_round_rows.log
g++ -std=c++20 -O1 -I$I/src/src -I$I/src/include -I$I/src $I/src/tests/models/qwen4exp/cli/drafter_default_test.cpp -o $I/out/drafter_default_test >> $OUT/unit_test_build.log 2>&1 \
  && $I/out/drafter_default_test > $OUT/unit_test_drafter_default.log 2>&1; echo "drafter_default_test rc=$?" | tee -a $OUT/unit_test_drafter_default.log
sha256sum $(cat $I/binA.txt) $(cat $I/binB.txt) | tee $OUT/cas_sha256.txt
echo BUILD_COMPLETE
