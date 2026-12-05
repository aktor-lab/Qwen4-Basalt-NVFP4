#!/usr/bin/env bash
# guarded216.sh <name> <cmd...>: run cmd in its own process group under memguard 2.5 GiB / 4 s / 1.0 GiB hard.
set -u
I="$HOME/item216"
name="$1"; shift
mkdir -p "$I/guard"
setsid "$@" &
pid=$!
bash "$I/qwen4/fleet/memguard.sh" start "pid:$pid" 2.5 "$I/guard/$name.guard.log" "$I/guard/$name.guard.pid" 4 1.0
wait "$pid"; rc=$?
bash "$I/qwen4/fleet/memguard.sh" stop "$I/guard/$name.guard.pid"
exit $rc
