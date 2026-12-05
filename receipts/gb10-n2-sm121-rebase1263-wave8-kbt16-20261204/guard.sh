#!/usr/bin/env bash
# usage: guard.sh <guard-log> <cmd...>   run cmd in its own process group under memguard 2.5 GiB soft / 4 s / 1.0 GiB hard
MG=$HOME/qwen4-work/item19/memguard.sh
log=$1; shift
setsid "$@" &
pid=$!
pf=$(mktemp)
"$MG" start "pid:$pid" 2.5 "$log" "$pf" 4 1.0 || { kill -9 -- "-$pid"; exit 97; }
wait $pid; rc=$?
"$MG" stop "$pf"
exit $rc
