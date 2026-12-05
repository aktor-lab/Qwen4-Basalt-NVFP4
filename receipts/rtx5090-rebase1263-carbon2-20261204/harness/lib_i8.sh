# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run driver helpers. C = candidate 60b5cf6c73, P = same-session champion 40b560297b.
H=<work>/qwen4-work/screen; cd $H
C=bins/i8/c2wd; P=bins/i4/rebase1263
CSRC=$H/src-c2wd; PSRC=<work>/qwen4-work/screen/src-rebase1263
par() {  # par <tag> <binary> <spec> <width> <extra-exp> <ple>   (cells only; verdict by cmp_i8.py / fast_gate)
  python3 $H/parity_i8.py --tag $1 --binary $2 --spec $3 --width $4 --extra-exp "$5" --ple ${6:-direct} > /dev/null 2> gates/$1.parity.err
  echo "PARITYCELLS $1 rc=$? $(date +%T)"
}
perf() {  # perf <tag> <binary> <src> <exp> <ple>
  SRC=$3 ./perf_i8.sh i8-$1 $2 8 "$4" ${5:-direct} int8 > gates/$1.perf.json 2> gates/$1.perf.err
  echo "PERF $1 rc=$? $(cat gates/$1.perf.json) $(date +%T)"
}
