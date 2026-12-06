#!/bin/sh
for t in hB88df2:B:df2:b8b8 hB88s0:B:spec0:b8b8 hB48df2:B:df2:b4b8 hB48s0:B:spec0:b4b8 hA88df2:A:df2:b8b8 hA88s0:A:spec0:b8b8; do
  tag=${t%%:*}; r=${t#*:}; p=${r%%:*}; r=${r#*:}; m=${r%%:*}; plan=${r#*:}
  TMO=2400 ./run349lp.sh $tag $plan $p $m 8 5600 1 1 256 5 > logs/$tag.wrapper 2>&1; echo $tag rc=$?
done
echo LP2_DONE
