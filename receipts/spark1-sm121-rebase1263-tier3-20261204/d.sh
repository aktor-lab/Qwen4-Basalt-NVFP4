R=$HOME/qwen4-work/runs/rebase-1263-tier3
DF=$HOME/qwen4-work/models/RadixArk--Qwen4-35B-A3B-Dflash2
until grep -q SCALEDONE $R/scale.log; do sleep 10; done; sleep 5
echo "$(date -Is) start D1"; bash $R/arm.sh D1_40b560297b_df2maxt8 B 8192 1,4,8 8848 8 3 --spec 8 --dflash2 $DF --ple-io mapped --exp q80p_2048=1,df2_max_t=8; echo "$(date -Is) done D1 rc=$?"
echo "$(date -Is) DDONE"
