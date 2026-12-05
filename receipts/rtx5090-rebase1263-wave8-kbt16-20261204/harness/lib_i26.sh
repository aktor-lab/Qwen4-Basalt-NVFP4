# Lasse (Maxrio9 / @lasse_ai) and Niklas Lenz (Nipale-ai / @niklaslenz_ai)
# Internal run driver helpers. C = candidate 6bd4e41480 (hub deb13 build), P = same-session champion 40b560297b (71268e7c).
H=<work>/qwen4-work/screen; cd $H
C=bins/i26/w8hc; P=bins/i4/rebase1263
CSRC=$H/src-w8hc; PSRC=<work>/qwen4-work/screen/src-rebase1263
X="df2_solo_policy=0"
par() {  # par <tag> <binary> <spec> <width> <extra-exp> [ple]   (cells only; verdict by cmp_i26.py)
  python3 $H/parity_i26.py --tag $1 --binary $2 --spec $3 --width $4 --extra-exp "$5" --ple ${6:-direct} > /dev/null 2> gates/$1.parity.err
  echo "PARITYCELLS $1 rc=$? $(date +%T)"
}
perf() {  # perf <tag> <binary> <src> <exp>
  SRC=$3 ./perf_i26.sh i26-$1 $2 8 "$4" direct int8 > gates/$1.perf.json 2> gates/$1.perf.err
  echo "PERF $1 rc=$? $(cat gates/$1.perf.json) $(date +%T)"
}
