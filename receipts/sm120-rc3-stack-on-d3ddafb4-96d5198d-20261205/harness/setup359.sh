#!/bin/bash
# Internal run per-card setup (no GPU, no builds): install trees inst/{P,C,H} = git archive of the commit + bin/basalt byte-copied
# from CAS (so `basalt serve` runs the serve/ Python of the same commit), fixtures, profile 2a49b086, pinned hashes.
# Usage: setup359.sh <ROOT> <CAS_ROOT> <FIXTURE_DIR> <PACK> <digestP> <digestC> <digestH>
# Lasse (Maxrio9) & Niklas Lenz (Nipale-ai), equal collaborators.
set -euo pipefail
D=$1; CAS=$2; FX=$3; PACK=$4; declare -A DG=([P]=$5 [C]=$6 [H]=$7)
cd $D
mkdir -p fixtures parity speed longsoak inst
cp -n $FX/f*.ids fixtures/
cp harness/qwen4exp-40x256.prof .
for a in P C H; do
  rm -rf inst/$a; mkdir -p inst/$a/bin
  tar -xzf src/$a.tar.gz -C inst/$a
  cp $CAS/${DG[$a]}/basalt inst/$a/bin/basalt; chmod +x inst/$a/bin/basalt
done
: > binaries.sha256
for a in P C H; do echo "${DG[$a]}  $D/inst/$a/bin/basalt" >> binaries.sha256; echo "${DG[$a]}  $CAS/${DG[$a]}/basalt" >> binaries.sha256; done
sha256sum -c binaries.sha256
echo "2a49b086aafad652b0087044751eb3c7efb4db2c520fb8ab34b9b58723c5e69a  $D/qwen4exp-40x256.prof" > pack_profile.sha256
echo "40f7b2c0449eef1bc0d4002776a88d307df57a3ed9e11b0bddf198e9a153dee9  $PACK" >> pack_profile.sha256
stat -c '%s %n' $PACK $D/qwen4exp-40x256.prof > pack_profile.size
python3 - "$CAS" "${DG[P]}" "${DG[C]}" "${DG[H]}" > bins.json <<'PY'
import json, sys
print(json.dumps({"cas_root": sys.argv[1], "P": sys.argv[2], "C": sys.argv[3], "H": sys.argv[4]}))
PY
ldd --version | head -1 > glibc.txt
for a in P C H; do echo "== $a"; ldd inst/$a/bin/basalt | grep -c 'not found' || true; objdump -T inst/$a/bin/basalt | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1; done | tee -a glibc.txt
echo SETUP_OK
