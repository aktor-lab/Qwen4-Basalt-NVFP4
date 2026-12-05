set -euo pipefail
# Item #221 (Optbot #203): Enntity GPTQ NVFP4 -> .basalt with converter @8ebdcf00 (Python only, CPU).
# Equal collaborators: Lasse (Maxrio9) & Niklas Lenz (Nipale-ai / @niklaslenz_ai).
W=$HOME/qwen4-work/item221-enntity-8ebdcf00
SRC=$W/src; PY=$HOME/runs/basalt5090/py/bin/python
ENN=$HOME/models/Enntity--Qwen4-35B-A3B-NVFP4
DF2=$HOME/models/RadixArk--Qwen4-35B-A3B-Dflash2
OUT=$W/packs; mkdir -p $OUT
test "$(cat $SRC/COMMIT)" = 8ebdcf00d5b65cd3d94cbce68d035988e439d404
test "$(cat $ENN/REVISION)" = 1b897f6298f069b4c738eed6fb00499cdb82ea90
ls -d $HOME/models/*BF16* $HOME/models/Qwen--Qwen4-35B-A3B 2>/dev/null && echo "BF16 dir present" || echo "no local BF16 Qwen/Qwen4-35B-A3B -> Pack B (--dense-from) skipped"
cd $SRC
A=$OUT/Qwen4-35B-A3B-Enntity-GPTQ-NVFP4-Q6K.basalt
Q=$OUT/Qwen4-35B-A3B-Enntity-GPTQ-NVFP4-Q8D.basalt
SECONDS=0; echo "[$(date -Is)] Pack A (Q6_K dense)"
$PY tools/convert/convert.py --checkpoint $ENN --out $A --workers 16 --force 2>&1 | tail -60
echo "[$(date -Is)] attach DFlash2 into Pack A"
rm -rf $OUT/undo-A
$PY tools/convert/convert.py --drafter $DF2 --into $A --undo-dir $OUT/undo-A 2>&1 | tail -20
echo "[$(date -Is)] Pack A-Q8 (--dense-q8-0)"
$PY tools/convert/convert.py --checkpoint $ENN --out $Q --dense-q8-0 --workers 16 --force 2>&1 | tail -40
echo convert_seconds=$SECONDS; echo "[$(date -Is)] sha256"
sha256sum $A $Q | tee $OUT/packs.sha256
ls -la $OUT
df -h /
