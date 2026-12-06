#!/bin/bash
# Internal run follow-up speed queue (launched via the internal benchmark runner --profile iterate on RTX 5060 Ti box): old = public 16 GB row
# (stock 6278d542 CAS 5ff94f81 + profile 2a49b086), new = re-pin (6278d542+a9a12277+ea100a1e, 8ee1a06a + profile ac2ea854).
# plain and dflash2 (the 16gb tier's DF2 mode with the external RadixArk drafter), c=1/4/8, A B B A per cell.
# A smoke arm runs first; the queue stops if it fails.
# Equal collaborators: Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai).
cd <work>/qwen4-bench/run
O=<work>/qwen4-bench/run/cas/base; N=<work>/qwen4-bench/run/bin/fix2
first=1
for mode in dflash2 plain; do for c in 1 4 8; do
  for arm in A1 B1 B2 A2; do
    if [ ${arm:0:1} = A ]; then cas=$O; prof=2a49b086.prof; else cas=$N; prof=ac2ea854.prof; fi
    tag=sp-$mode-c$c-$arm; rm -rf logs/$tag; ./speed1.sh $tag $cas $prof $mode $c; rc=$?; echo $tag rc=$rc
    if [ $first = 1 ] && [ $rc != 0 ]; then echo SPEEDQ_ABORT; exit 1; fi; first=0
  done
done; done
echo SPEEDQ_DONE
